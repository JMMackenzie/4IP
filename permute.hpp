#pragma once

#include "util.hpp"
#include "atomic_bitvector.hpp"
#include <sdsl/bit_vectors.hpp>
#include <immintrin.h>
#include <atomic>
#include <thread>
#include <algorithm>
#include <bit>
#include <barrier>
#include <vector>
#include <numeric>
#include <iostream>
#include <ranges>
#include <cmath>

// Standard flag used for internal bit-vector/state tracking.
constexpr uint64_t VISITED_FLAG = 1ULL << 63;
constexpr uint64_t INDEX_MASK   = ~VISITED_FLAG;

// Baseline sequential read to measure raw memory bandwidth. 
// Does not invert; simply aggregates to prevent compiler optimization.
void dumb_sum(std::span<const uint64_t> src, std::span<uint64_t> dest) {
    for (uint64_t val : src) {
        dest[0] += val;
    }
}

// Out-of-place direct inversion. 
// Exhibits sequential reads from src but scattered, random writes into dest. 
// Textbook "folklore" baseline.
void direct(std::span<const uint64_t> src, std::span<uint64_t> dest) {
    for (size_t i = 0; i < src.size(); ++i) {
        dest[src[i]] = i;
    }
}

// Out-of-place bucketing algorithm designed to improve cache locality during the scattered write phase.
// Note: Buckets are guaranteed not to overflow because the input strictly consists of a permutation 
// of unique integers from 0 to n-1.
void bucketing(std::span<const uint64_t> src, std::span<uint64_t> dest, size_t log_bsize = 21) {
    const size_t bsize = 1ULL << log_bsize;
    const size_t n = src.size();
    const size_t bcount = (n + bsize - 1) / bsize;
    
    // Phase one: Distribute elements into buckets based on their destination index
    std::vector<std::pair<uint64_t, uint64_t>> buckets(n);
    std::vector<uint64_t> offsets(bcount);
    for (size_t i = 0; i < bcount; ++i) { 
        offsets[i] = i * bsize;
    } 

    // Bucket assignments
    for (size_t i = 0; i < n; ++i) {
        uint64_t idx = src[i];
        size_t bucket = idx >> log_bsize;
        size_t offset = offsets[bucket]++;
        buckets[offset] = {i, idx};
    }

    // Phase two: Write buckets sequentially into dest to minimize TLB/cache misses
    for (size_t i = 0; i < n; ++i) {
        dest[buckets[i].second] = buckets[i].first;
    }
}

// Thread-level parallelization of the direct out-of-place inversion. 
// Partitions the input space uniformly across concurrent worker threads.
void direct_parallel(std::span<const uint64_t> src, std::span<uint64_t> dest, uint32_t num_threads = 1) {
    size_t chunk_size = (src.size() + num_threads - 1) / num_threads;
    std::vector<std::jthread> workers; // Utilizing C++20 jthread for automatic joining
    
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([=, &src, &dest]() {
            size_t start = t * chunk_size;
            size_t end = std::min(start + chunk_size, src.size());
            for (size_t i = start; i < end; ++i) {
                dest[src[i]] = i;
            }
        });
    }
}

// ICS 2016 method with counting histogram
struct RoutedElement {
    uint64_t target_idx;
    uint64_t orig_idx;
};

void direct_parallel_cache_friendly(std::span<const uint64_t> src, std::span<uint64_t> dest, uint32_t num_threads = 1) {
    uint64_t n = src.size();
    if (n == 0) return;

    uint64_t chunk_size = (n + num_threads - 1) / num_threads;
    
    // Intermediate buffer to hold the routed elements
    std::vector<RoutedElement> buffer(n);
    
    // Counting matrix: counts[t][b] = elements from thread 't' going to dest block 'b'
    std::vector<std::vector<uint64_t>> counts(num_threads, std::vector<uint64_t>(num_threads, 0));
    std::vector<std::vector<uint64_t>> offsets(num_threads, std::vector<uint64_t>(num_threads, 0));
    
    std::vector<uint64_t> block_starts(num_threads, 0);
    std::vector<uint64_t> block_ends(num_threads, 0);

    // C++20 barrier to synchronize the 4 phases
    std::barrier sync_point(num_threads);

    std::vector<std::jthread> workers;
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            uint64_t start = t * chunk_size;
            uint64_t end = std::min(start + chunk_size, n);

            // Phase 1: Build the local counting matrix
            for (uint64_t i = start; i < end; ++i) {
                uint32_t dest_block = std::min(static_cast<uint32_t>(src[i] / chunk_size), num_threads - 1);
                counts[t][dest_block]++;
            }

            sync_point.arrive_and_wait();

            // Phase 2: Transpose and prefix sum (Thread 0 handles this quickly)
            if (t == 0) {
                uint64_t current_offset = 0;
                for (uint32_t b = 0; b < num_threads; ++b) {
                    block_starts[b] = current_offset;
                    for (uint32_t thread_id = 0; thread_id < num_threads; ++thread_id) {
                        offsets[thread_id][b] = current_offset;
                        current_offset += counts[thread_id][b];
                    }
                    block_ends[b] = current_offset;
                }
            }

            sync_point.arrive_and_wait();

            // Phase 3: Route elements sequentially into the intermediate buffer
            std::vector<uint64_t> local_offsets = offsets[t];
            for (uint64_t i = start; i < end; ++i) {
                uint64_t target = src[i];
                uint32_t dest_block = std::min(static_cast<uint32_t>(target / chunk_size), num_threads - 1);
                
                uint64_t pos = local_offsets[dest_block]++;
                buffer[pos] = {target, i}; // Sequential write to the buffer
            }

            sync_point.arrive_and_wait();

            // Phase 4: Localized scatter to the final array
            // Thread 't' ONLY writes to destination block 't'. Zero false sharing.
            uint64_t b_start = block_starts[t];
            uint64_t b_end = block_ends[t];
            
            for (uint64_t i = b_start; i < b_end; ++i) {
                RoutedElement e = buffer[i];
                dest[e.target_idx] = e.orig_idx; 
            }
        });
    }
}

// Cache-aware 2-pass out-of-place inversion.
// Unrolled explicitly to limit the working set of random writes to half the destination array per pass.
void unrolled_twopass(std::span<const uint64_t> src, std::span<uint64_t> dest) {
    const uint64_t half = src.size() / 2;
    for (size_t i = 0; i < src.size(); ++i) {
        if (uint64_t idx = src[i]; idx < half) {
            dest[idx] = i;
        }
    }
    for (size_t i = 0; i < src.size(); ++i) {
        if (uint64_t idx = src[i]; idx >= half) {
            dest[idx] = i;
        }
    }
}

// Generalized k-pass out-of-place algorithm.
// Empirically, k=2 is most competitive for large inputs due to the balance of cache limits and read overhead.
void multipass(std::span<const uint64_t> src, std::span<uint64_t> dest, uint64_t pass_count = 4) {
    const uint64_t n = src.size();
    const size_t block_size = (n + pass_count - 1) / pass_count;
    
    for (uint64_t lo = 0; lo < n; lo += block_size) {
        uint64_t hi = std::min(n, lo + block_size);
        for (size_t i = 0; i < n; ++i) {
            if (uint64_t idx = src[i]; idx >= lo && idx < hi) {
                dest[idx] = i;
            }
        }
    }
}

// Minimum leader validation. 
// Traverses the cycle to ensure the current val is the strict minimum element.
bool check_min_leader(std::span<uint64_t> src, uint64_t val) {
    uint64_t next_val = src[val];
    while (next_val > val) {
        next_val = src[next_val];
    }
    return next_val == val;
}

// Executes the in-place cycle inversion starting from the identified leader.
void invert_min_leader(std::span<uint64_t> src, uint64_t id) {
    uint64_t leader = src[id];
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        src[cur] = prev;
        prev = cur;
        cur = next;
    }
    src[leader] = prev;
}

// Pure in-place cycle-chasing algorithm.
void min_leader(std::span<uint64_t> src) {
    uint64_t n = src.size();
    for (uint64_t ext_id = 0; ext_id < n; ++ext_id) {
        if (check_min_leader(src, ext_id)) {
            invert_min_leader(src, ext_id);
        }
    }
}

// Cycle detection applying distance/remaining threshold heuristics.
bool check_min_leader_heuristics(std::span<uint64_t> src, uint64_t val, uint64_t remaining) {
    uint64_t next_val = src[val];
    uint64_t length = 1;
    while (next_val > val && length < remaining) {
        next_val = src[next_val];
        length += 1;
    }
    return next_val == val;
}

// Cycle inversion maintaining a counter of unresolved elements.
void invert_min_leader_heuristics(std::span<uint64_t> src, uint64_t id, uint64_t& remaining) {
    uint64_t leader = src[id];
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        src[cur] = prev;
        prev = cur;
        cur = next;
        remaining -= 1;
    }
    src[leader] = prev;
    remaining -= 1;
}

// The three heuristics for the min_leader algorithm
template <bool H1 = true, bool H2 = true, bool H3 = true>
void min_leader_heuristics(std::span<uint64_t> src) {
    uint64_t n = src.size();
    uint64_t remaining = n;
    uint64_t ext_id = 0;

    if constexpr (H3) {
        ext_id = 1;
        invert_min_leader_heuristics(src, 0, remaining);
    }

    while (ext_id < n && remaining > 0) {
        bool is_leader = false;
        if constexpr (H1) {
            is_leader = check_min_leader_heuristics(src, ext_id, remaining);
        } else {
            is_leader = check_min_leader(src, ext_id);
        }

        if (is_leader) {
            if constexpr (H2) {
                invert_min_leader_heuristics(src, ext_id, remaining);
            } else {
                invert_min_leader(src, ext_id);
            }
        }
        ext_id += 1;
    }
}

// Inverts a cycle while tagging the Most Significant Bit (MSB) as a visited flag.
void invert_lead_bit(std::span<uint64_t> src, uint64_t id) {
    uint64_t leader = id;
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        src[cur] = prev | VISITED_FLAG;
        prev = cur;
        cur = next;
    }
    src[leader] = prev;
}

// In-place permutation inversion using MSB flagging to eliminate redundant cycle traversals.
void lead_bit(std::span<uint64_t> src) {
    uint64_t n = src.size();
    for (uint64_t ext_id = 0; ext_id < n; ++ext_id) {
        if (src[ext_id] & VISITED_FLAG) {
            src[ext_id] &= INDEX_MASK; // Clear the flag bit
        } else {
            invert_lead_bit(src, ext_id);
        }
    }
}

// Checks minimum leader while consulting and updating a sliding-window external bitvector.
bool check_min_leader_external_bitvector_heuristics(std::span<uint64_t> src, uint64_t val, sdsl::bit_vector& bitvec, uint64_t bitvector_index, uint64_t remaining) {
    uint64_t next_val = src[val];
    uint64_t length = 1;
    while (next_val > val && length < remaining && !(next_val - val <= bitvec.size() && bitvec[(next_val - val + bitvector_index) % bitvec.size()] == 1)) {
        if (next_val - val <= bitvec.size()) {
            bitvec[(next_val - val + bitvector_index) % bitvec.size()] = 1;
        }
        next_val = src[next_val];
        length += 1;
    }
    return next_val == val;
}

// Inverts a cycle and simultaneously populates the local external bitvector with visited states.
void invert_min_leader_external_bitvector_heuristics(std::span<uint64_t> src, uint64_t id, sdsl::bit_vector& bitvec, uint64_t bitvector_index, uint64_t& remaining) {
    uint64_t leader = id;
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        src[cur] = prev;
        if (cur - leader <= bitvec.size()) {
            bitvec[(cur - leader + bitvector_index) % bitvec.size()] = 1;
        }
        prev = cur;
        cur = next;
        remaining -= 1;
    }
    src[leader] = prev;
    remaining -= 1;
}

// Implementation aligned with El Zein et al.'s Corollary 2 for cycle detection.
void invert_min_leader_elzein_cor2_heuristics(std::span<uint64_t> A, uint64_t id, sdsl::bit_vector& bitvec, uint64_t bitvector_index, uint64_t& remaining) {
    uint64_t leader = id;
    uint64_t cur = A[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = A[cur];
        A[cur] = prev;
        if (cur - leader <= bitvec.size() - bitvector_index) {
            bitvec[cur - leader + bitvector_index] = 1;
        }
        prev = cur;
        cur = next;
        remaining -= 1;
    }
    A[leader] = prev;
    remaining -= 1;
}

// Driver for El Zein Corollary 2 minimum leader algorithm with fixed local bitvector size.
void min_leader_elzein_cor2_heuristics(std::span<uint64_t> A) {
    uint64_t bitvector_size = 1ULL << 19;
    uint64_t bitvector_index = 0;
    uint64_t n = A.size();
    uint64_t remaining = n;
    sdsl::bit_vector bitvec(bitvector_size, 0);
    uint64_t ext_id = 0;
    
    while (ext_id < n && remaining > 0) {
        if (bitvec[bitvector_index] == 1) {
            bitvec[bitvector_index] = 0;
        } else {
            invert_min_leader_elzein_cor2_heuristics(A, ext_id, bitvec, bitvector_index, remaining);
        }        
        bitvector_index = (bitvector_index + 1) % bitvector_size;
        ext_id += 1;
    }
}

// Configurable external bitvector algorithm mapping state windows to reduce cache footprint.
void min_leader_external_bitvector_heuristics(std::span<uint64_t> src, size_t bitvector_size) {
    uint64_t n = src.size();
    uint64_t bitvector_index = 0;
    uint64_t remaining = n;
    sdsl::bit_vector bitvec(bitvector_size, 0);
    uint64_t ext_id = 0;
    
    while (ext_id < n && remaining > 0) {
        if (bitvec[bitvector_index] == 1) {
            bitvec[bitvector_index] = 0;
        } else if (ext_id < bitvector_size) {
            invert_min_leader_external_bitvector_heuristics(src, ext_id, bitvec, bitvector_index, remaining);
        } else if (check_min_leader_external_bitvector_heuristics(src, ext_id, bitvec, bitvector_index, remaining)) {
            invert_min_leader_external_bitvector_heuristics(src, ext_id, bitvec, bitvector_index, remaining);
        }        
        bitvector_index = (bitvector_index + 1) % bitvector_size;
        ext_id += 1;
    }
}

// Applies an offset encoding trick for elements. If the distance within a cycle is within bounds, 
// the integer is mutated into the (n + offset) range to store structural metadata in-place.
bool check_min_leader_offset_heuristics(std::span<uint64_t> src, uint64_t val, uint64_t max_offset, uint64_t remaining) {
    uint64_t n = src.size();
    if (src[val] >= n) { // Detect if element carries an encoded offset
        if (src[val] - n + 1 <= max_offset / 2) {
            src[val] = n - 1 + val - src[val];
        } else {
            src[val] = src[val] - n + 1 - max_offset / 2 + val;
        }
        return false;
    }
    uint64_t next_val = src[val];
    uint64_t length = 1;
    while (next_val > val && next_val < n && length < remaining) {
        next_val = src[next_val];
        length += 1;
    }
    return next_val == val;
}

// Inverts the cycle and encodes short jump distances to accelerate future minimum-leader checks.
void invert_min_leader_offset_heuristics(std::span<uint64_t> src, uint64_t id, uint64_t max_offset, uint64_t& remaining) {
    uint64_t n = src.size();
    uint64_t leader = id;
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        if (cur > prev && cur - prev <= max_offset / 2) {
            src[cur] = n - 1 + cur - prev;
        } else if (prev > cur && prev - cur <= max_offset / 2) {
            src[cur] = n - 1 + max_offset / 2 + prev - cur;
        } else {
            src[cur] = prev;
        }
        prev = cur;
        cur = next;
        remaining -= 1;
    }
    src[leader] = prev;
    remaining -= 1;
}

// Minimum-leader parameterized by a maximum encoded offset.
void min_leader_offset_heuristics(std::span<uint64_t> src, size_t max_offset = 0) {   
    uint64_t n = src.size();
    if (max_offset == 0) {
        // Defaults to utilizing the unused integer space up to the next power of 2.
        max_offset = std::bit_ceil(n) - n - 1;
        std::cerr << "Offset = " << max_offset << "\n";
    }
    
    uint64_t ext_id = 1;
    uint64_t remaining = n;
    invert_min_leader_offset_heuristics(src, 0, max_offset, remaining);
    
    while (ext_id < n && remaining > 0) {
        if (check_min_leader_offset_heuristics(src, ext_id, max_offset, remaining)) {
            invert_min_leader_offset_heuristics(src, ext_id, max_offset, remaining);
        }
        ext_id += 1;
    }
    
    // Cleanup pass: restore structural metadata offsets back to their true integer values.
    while (ext_id < n) {
        if (src[ext_id] >= n) {
            if (src[ext_id] - n + 1 <= max_offset / 2) {
                src[ext_id] = n - 1 + ext_id - src[ext_id];
            } else {
                src[ext_id] = src[ext_id] - n + 1 - max_offset / 2 + ext_id;
            }
        }
        ext_id += 1;
    }
}

// Boothroyd's classical in-place permutation inversion algorithm.
void boothroyd(std::span<uint64_t> src) {
    uint64_t n = src.size();
    for (uint64_t k = 0; k < n; ++k) {
        src[k] |= VISITED_FLAG;
    }
    uint64_t m = 0;
    while (m < n) {
        uint64_t j = m;
        uint64_t i = src[j];
        while (!(i & VISITED_FLAG)) {
            j = i;
            i = src[j];
        }
        src[j] = src[i & INDEX_MASK];
        src[i & INDEX_MASK] = m;
        m += 1;
    }
}

// -----------------------------------------------------------------------------
// Guspiel's In-Place O(N^1.5) Cycle Resolution Framework
// -----------------------------------------------------------------------------

// Floyd's Tortoise and Hare algorithm for cycle length and structural distance resolution.
void gus_tortoise_and_hare(std::span<uint64_t> src, uint64_t start, uint64_t& cycle_length, uint64_t& dist_to_cycle) {
    uint64_t tortoise = start;
    uint64_t hare = start;
    cycle_length = 0;
    dist_to_cycle = 0;

    do {
        tortoise = src[tortoise];
        hare = src[src[hare]];
    } while (tortoise != hare);

    hare = start;
    while (tortoise != hare) {
        tortoise = src[tortoise];
        hare = src[hare];
        dist_to_cycle += 1;
    }

    do {
        tortoise = src[tortoise];
        cycle_length += 1;
    } while (tortoise != hare);
}

// Time-bounded Tortoise and Hare to truncate traversal on exceptionally long cycles.
void gus_limited_tortoise_and_hare(std::span<uint64_t> src, uint64_t start, uint64_t max, uint64_t& cycle_length, uint64_t& dist_to_cycle) {
    uint64_t tortoise = start;
    uint64_t hare = start;
    cycle_length = 0;
    dist_to_cycle = 0;

    do {
        if (max == 0) return;
        tortoise = src[tortoise];
        hare = src[src[hare]];
        max -= 1;
    } while (tortoise != hare);

    hare = start;
    while (tortoise != hare) {
        tortoise = src[tortoise];
        hare = src[hare];
        dist_to_cycle += 1;
    }

    do {
        tortoise = src[tortoise];
        cycle_length += 1;
    } while (tortoise != hare);
}

uint64_t permute_power(std::span<uint64_t> src, uint64_t id, uint64_t power) {
    while (power > 0) {
        id = src[id];
        power -= 1;
    }
    return id;
}

void gus_encode(uint64_t id, uint64_t k, uint64_t& s, uint64_t& cycle_length) {
    s = id / k + k + 1;
    cycle_length = id % k + 1;
}

uint64_t gus_decode(uint64_t k, uint64_t& s, uint64_t& cycle_length) {
    return (s - (k + 1)) * k + cycle_length - 1;
}

void gus_restore_long_cycle(std::span<uint64_t> src, uint64_t leader, uint64_t k, uint64_t& S) {
    uint64_t cycle_length, dist_to_cycle;

    // Decode the head segment utilizing parameter S
    gus_tortoise_and_hare(src, leader, cycle_length, dist_to_cycle);
    uint64_t segment_size = dist_to_cycle + cycle_length;
    uint64_t last = permute_power(src, leader, segment_size - 1);
    uint64_t bg = gus_decode(k, S, cycle_length);
    src[last] = bg;
    
    // Progressively unroll and decode internal segment linkage
    while (true) {
        gus_tortoise_and_hare(src, bg, cycle_length, dist_to_cycle);
        segment_size = dist_to_cycle + cycle_length;
        last = permute_power(src, bg, segment_size - 1);
        
        if (segment_size == 2 * k + 1) {  
            src[last] = leader;
            S = cycle_length;
            return;
        } else {
            bg = gus_decode(k, segment_size, cycle_length);
            src[last] = bg;
        }
    }
}

void gus_make_segments(std::span<uint64_t> src, uint64_t leader, uint64_t k, uint64_t& S, uint64_t& bg_of_sg_created_first) {
    uint64_t to_encode = leader;
    uint64_t v1 = src[leader];
    uint64_t s, cycle_length, next_v1, v, prev, cur, next;
    
    while (true) {
        bool last_segment = false;
        v = v1;
        
        for (uint64_t i = 0; i <= 2 * k; ++i) {
            if (v == leader) {
                last_segment = true;
                break;
            }
            v = src[v];
        }
        
        if (last_segment) break;
        
        if (to_encode == leader) {
            s = 2 * k + 1;
            cycle_length = 1;
        } else {
            gus_encode(to_encode, k, s, cycle_length);
        }
        
        prev = v1;
        cur = src[prev];
        next = src[cur];
        
        for (uint64_t i = 1; i <= s - 1; ++i) {
            if (i + 1 == s) {
                next_v1 = src[cur];
                if (to_encode == leader) {
                    bg_of_sg_created_first = cur;
                }
                to_encode = cur;
            }
            if (i == cycle_length) {
                src[v1] = prev;
            }
            src[cur] = prev;
            prev = cur;
            cur = next;
            next = src[cur];
        }
        v1 = next_v1;
    }
    
    S = s;
    prev = v1;
    cur = src[prev];
    next = src[cur];
    
    // Reverse the terminal segment
    while (prev != leader) {
        src[cur] = prev;
        prev = cur;
        cur = next;
        next = src[cur];
    }
    src[v1] = to_encode;
}

// Master execution of Guspiel's O(N^1.5) permutation inversion algorithm.
void gus_invert_permutation(std::span<uint64_t> src) {
    uint64_t n = src.size();
    uint64_t cycle_length, dist_to_cycle, S, bg_of_sg_created_first, first_S = 0;
    uint64_t k = std::ceil(std::sqrt(n)); // Chunk parameterization targeting N^0.5 structures
    uint64_t storage = n;
    
    for (uint64_t i = 0; i <= n - 1; ++i) {
        gus_limited_tortoise_and_hare(src, i, 4 * k + 2, cycle_length, dist_to_cycle);
        if (cycle_length == 0 && dist_to_cycle == 0) { // Identifies inclusion in a long cycle structure
            gus_make_segments(src, i, k, S, bg_of_sg_created_first);
            if (storage == n) {
                first_S = S;
            } else {
                // Encode and stash parameter S utilizing the infrastructure of a preceding long cycle
                uint64_t segment_size = 1;
                uint64_t cur = storage;
                uint64_t next = src[cur];
                while  (cur != next) {
                    segment_size += 1;
                    cur = next;
                    next = src[cur];
                }
                
                uint64_t count = 0;
                cur = storage;
                while (segment_size - count != S) {
                    cur = src[cur];
                    count += 1;
                }
                src[next] = cur;

                // Validate minimum element within the inverted segment sequence
                cur = next;
                uint64_t min = cur;
                do {
                    next = src[next];
                    if (next < min) {
                        min = next;
                    }
                } while (next != cur);
                
                if (min < i) {
                    invert_min_leader(src, min);
                }
            }
            storage = bg_of_sg_created_first;
        } else if (dist_to_cycle >= 1) { // Node is embedded in the tail of a segment
            continue;
        } else { 
            // Local standard cycle identified
            if (check_min_leader(src, i)) {
                invert_min_leader(src, i);
            }
        }
    }
    
    // Second-pass traversal to execute double-inverted segments
    for (uint64_t i = 0; i <= n - 1; ++i) {
        gus_limited_tortoise_and_hare(src, i, 4 * k + 2, cycle_length, dist_to_cycle);
        if (dist_to_cycle == 1) {
            invert_min_leader(src, src[i]);
        }
    }
    
    // Systematically restore long structural cycles
    S = first_S;
    for (uint64_t i = 0; i <= n - 1; ++i) {
        gus_limited_tortoise_and_hare(src, i, 4 * k + 1, cycle_length, dist_to_cycle);
        if (dist_to_cycle >= 1) {
            gus_restore_long_cycle(src, i, k, S);
        }
    }
}


// -----------------------------------------------------------------------------
// Parallel Chunked Inversion Mechanics
// -----------------------------------------------------------------------------

// Defines a sub-cycle mapping chunk for distributed worker inversion.
struct Cycle_Chunk {
    uint64_t first_id;
    uint64_t second_id;
    uint64_t last_id;
};

// Thread-safe chunk execution loop.
void invert_chunk(std::span<uint64_t> A, const Cycle_Chunk& chunk) {
    uint64_t cur = chunk.second_id;
    uint64_t prev = chunk.first_id;
    while (cur != chunk.last_id) {
        uint64_t next = A[cur];
        A[cur] = prev;
        prev = cur;
        cur = next;
    }
    A[cur] = prev;
}

bool check_sorted(const std::vector<uint64_t>& list) {
    return std::ranges::is_sorted(list);
}

void move_el_to_back(uint64_t el_id, std::vector<uint64_t>& list) {
    uint64_t el = list[el_id];
    for (uint64_t i = el_id; i < list.size() - 1; i++) {
        list[i] = list[i + 1];
    }
    list.back() = el;
} 

// Computes round-robin staggered sequence orderings for lock-free parallel thread spacing.
void create_pointer_sequence_and_orderings(uint64_t num_pointers, std::vector<uint64_t>& pointer_sequence, std::vector<std::vector<uint64_t>>& pointer_orderings) {
    std::vector<uint64_t> current_positions(num_pointers);
    std::iota(current_positions.begin(), current_positions.end(), 0ULL);
    
    pointer_orderings.push_back(current_positions);
    std::rotate(current_positions.begin(), current_positions.begin() + 1, current_positions.end());
    pointer_orderings.push_back(current_positions);
    
    uint64_t count = 1;
    const uint64_t count_reset_threshold = num_pointers / 2;
    if (count + 1 > count_reset_threshold) {
        count = 0;
    }
    
    while (!check_sorted(current_positions)) {
        pointer_sequence.push_back(current_positions[count]);
        std::rotate(current_positions.begin() + count, current_positions.begin() + count + 1, current_positions.end());
        pointer_orderings.push_back(current_positions);
        count += 1;
        if (count + 1 > count_reset_threshold) {
            count = 0;
        }
    }
    pointer_orderings.pop_back();
}

// Identifies the minimum leader concurrently and fragments large cycles into Cycle_Chunks.
void check_min_leader_parallel_w_chunks(std::span<uint64_t> A, uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& chunks, 
    uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, const std::vector<std::vector<uint64_t>>& pointer_orderings, std::vector<uint64_t>& pointers) {
    
    uint64_t next_val = A[val];
    uint64_t length = 1;
    uint64_t dist_from_last_pointer = 1;
    uint64_t sequence_counter = 0;
    uint64_t cur_pointer_distance = min_distance;
    uint64_t pointers_placed = 0;
    uint64_t num_pointers = pointer_orderings[0].size();
    
    while (next_val > val && length < remaining.load(std::memory_order_relaxed)) {
        length += 1;
        next_val = A[next_val];
        dist_from_last_pointer += 1;
        
        if (dist_from_last_pointer == cur_pointer_distance && next_val != val) {
            dist_from_last_pointer = 0;
            if (pointers_placed < pointers.size()) {
                pointers[pointers_placed] = next_val;
                pointers_placed += 1;
            } else {
                pointers[pointer_sequence[sequence_counter]] = next_val;
                sequence_counter += 1;
            }
            if (pointers_placed == pointers.size() && (sequence_counter % (pointers.size() / 2) == 0)) {
                cur_pointer_distance *= 2;
            }
            if (sequence_counter == pointer_sequence.size()) {
                sequence_counter = 0;
            }
        }
    }
    
    if (next_val == val) {
        remaining.fetch_sub(length, std::memory_order_relaxed);
        Cycle_Chunk new_chunk;
        
        if (pointers_placed == 0) {
            if (length > 2) {
                chunks.push_back({val, A[val], val});
            }
            return;
        }
        
        if (pointers_placed == num_pointers) {
            const auto& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<uint64_t> pointers_sorted(num_pointers);
            for (uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = std::move(pointers_sorted);
        }
        
        for (uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id];
            new_chunk.last_id = (i == pointers_placed - 1) ? pointers[0] : pointers[i + 1];
            chunks.push_back(new_chunk);
        }
    }
}

// Master coordinator for parallel min leader using work-stealing/chunking queues.
void min_leader_parallel(std::span<uint64_t> A, uint32_t num_threads = 1) {
    constexpr uint64_t MIN_DISTANCE = 2048;
    uint64_t n = A.size();

    std::vector<std::vector<uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    size_t ptr_order_size = 0;
    for (const auto& ord : pointer_orderings) {
        ptr_order_size += ord.size();
    }
    std::cerr << "Our pointer orderings use " << ptr_order_size << " words...\n";
    std::cerr << "Pointer sequence uses " << pointer_sequence.size() << " words...\n";

    std::vector<std::vector<Cycle_Chunk>> chunk_lists(num_threads);
    std::atomic<size_t> remaining{n};
    
    // Phase 1: Distributed scanning and chunk generation
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([=, &A, &chunk_lists, &remaining, &pointer_orderings, &pointer_sequence]() {
                auto& local = chunk_lists[t];
                std::vector<uint64_t> local_pointers(num_threads);
                for (uint64_t i = t; i < n; i += num_threads) {
                    if (remaining.load(std::memory_order_relaxed) == 0) break;
                    check_min_leader_parallel_w_chunks(A, i, remaining, local, MIN_DISTANCE, pointer_sequence, pointer_orderings, local_pointers);
                }
            });
        }
    }

    // Merge localized worker chunks into a global execution queue
    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    size_t total_size = 0;
    for (const auto& v : chunk_lists) total_size += v.size();
    chunks.reserve(total_size);

    std::cerr << "We need to use " << total_size * 3 << " words to store indexes for parallel inversion...\n";
    for (auto& v : chunk_lists) {
        chunks.insert(chunks.end(), v.begin(), v.end());
    }

    // Phase 2: Parallelized lock-free cycle inversion via index fetching
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t i = index.fetch_add(1, std::memory_order_relaxed);
                    if (i >= chunks.size()) break;
                    invert_chunk(A, chunks[i]);
                }
            });
        }
    }
}

// Equivalent logic modified to ensure strict O(1) external space constraints dynamically.
bool check_min_leader_parallel_in_place(std::span<uint64_t> A, uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& chunks, 
    uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, const std::vector<std::vector<uint64_t>>& pointer_orderings, std::vector<uint64_t>& pointers) {
    
    uint64_t next_val = A[val];
    uint64_t length = 1;
    uint64_t dist_from_last_pointer = 1;
    uint64_t sequence_counter = 0;
    uint64_t cur_pointer_distance = min_distance;
    uint64_t pointers_placed = 0;
    uint64_t num_pointers = pointer_orderings[0].size();
    
    while (next_val > val && length < remaining.load(std::memory_order_relaxed)) {
        length += 1;
        next_val = A[next_val];
        dist_from_last_pointer += 1;
        
        if (dist_from_last_pointer == cur_pointer_distance && next_val != val) {
            dist_from_last_pointer = 0;
            if (pointers_placed < pointers.size()) {
                pointers[pointers_placed] = next_val;
                pointers_placed += 1;
            } else {
                pointers[pointer_sequence[sequence_counter]] = next_val;
                sequence_counter += 1;
            }
            if (pointers_placed == pointers.size() && (sequence_counter % (pointers.size() / 2) == 0)) {
                cur_pointer_distance *= 2;
            }
            if (sequence_counter == pointer_sequence.size()) {
                sequence_counter = 0;
            }
        }
    }
    
    if (next_val == val) {
        remaining.fetch_sub(length, std::memory_order_relaxed);
        Cycle_Chunk new_chunk;
        
        if (pointers_placed == 0) {
            if (length > 2) {
                chunks.push_back({val, A[val], val});
            }
            return true;
        }
        
        if (pointers_placed == num_pointers) {
            const auto& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<uint64_t> pointers_sorted(num_pointers);
            for (uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = std::move(pointers_sorted);
        }
        
        for (uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id];
            new_chunk.last_id = (i == pointers_placed - 1) ? pointers[0] : pointers[i + 1];
            chunks.push_back(new_chunk);
        }
    }
    return next_val == val;
}

// Strictly in-place parallel min leader utilizing C++20 standard thread barriers for staged synchronization.
void min_leader_inplace_parallel(std::span<uint64_t> A, uint32_t num_threads = 1) {
    constexpr uint64_t MIN_DISTANCE = 2048;
    uint64_t n = A.size();

    std::vector<std::vector<uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    std::vector<std::vector<Cycle_Chunk>> thread_chunks(num_threads);
    std::atomic<bool> found = false;
    std::atomic<size_t> num_threads_finished = 0;
    std::barrier sync_point(num_threads); // C++20 explicit thread coordination
    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    std::atomic<size_t> remaining{n};
    
    std::vector<std::jthread> workers;
    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([=, &A, &thread_chunks, &remaining, &pointer_orderings, &found, &sync_point, &chunks, &index, &num_threads_finished]() {
            auto& local = thread_chunks[t];
            std::vector<uint64_t> local_pointers(num_threads);
            uint64_t i = t;
            bool finished = false;

            while (true) {
                // Phase 1: Segment discovery via cooperative leader verification
                while (i < n) {
                    if (found.load(std::memory_order_acquire)) break;
                    if (remaining.load(std::memory_order_relaxed) == 0) break;

                    bool is_leader = check_min_leader_parallel_in_place(
                        A, i, remaining, local, MIN_DISTANCE, pointer_sequence, pointer_orderings, local_pointers);

                    if (is_leader) {
                        found.store(true, std::memory_order_release);
                        i += num_threads;
                        break;
                    }
                    i += num_threads;
                }
                
                sync_point.arrive_and_wait();

                // Interstitial cleanup assigned to thread zero
                if (t == 0) {
                    for (auto& v : thread_chunks) {
                        chunks.insert(chunks.end(), v.begin(), v.end());
                        v.clear(); 
                    }
                    index.store(0, std::memory_order_relaxed);
                }

                sync_point.arrive_and_wait();

                // Phase 2: Concurrent atomic inversion across shared queue bounds
                while (true) {
                    size_t j = index.fetch_add(1, std::memory_order_relaxed);
                    if (j >= chunks.size()) break;
                    invert_chunk(A, chunks[j]);
                }

                sync_point.arrive_and_wait();

                if (t == 0) {
                    found.store(false, std::memory_order_relaxed);
                    chunks.clear();
                }

                // Completion status validation
                if ((remaining.load() == 0 || i >= n) && !finished) {
                    finished = true;
                    num_threads_finished.fetch_add(1, std::memory_order_relaxed);
                }
                
                sync_point.arrive_and_wait();
                if (num_threads_finished.load() == num_threads) break;
            }
        });
    }
}

// Safe multi-threaded inspection validating presence of the designated sign flag payload.
bool check_min_leader_internal_bitvector_parallel(std::span<uint64_t> src, uint64_t val) {
    std::atomic_ref<uint64_t> safe_src_val(src[val]);
    uint64_t next_val = safe_src_val.load(std::memory_order_relaxed);
    
    while (next_val > val && !(next_val & VISITED_FLAG)) {
        std::atomic_ref<uint64_t> safe_next(src[next_val]);
        next_val = safe_next.load(std::memory_order_relaxed);
    }
    
    return next_val == val;
}

// Parallel thread chunking applied explicitly to the MSB tagging framework.
void check_min_leader_parallel_leadbit(std::span<uint64_t> A, uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& chunks, 
    uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, const std::vector<std::vector<uint64_t>>& pointer_orderings) {
    
    uint64_t next_val = A[val] & INDEX_MASK;
    uint64_t length = 1;
    uint64_t dist_from_last_pointer = 1;
    uint64_t sequence_counter = 0;
    uint64_t cur_pointer_distance = min_distance;
    uint64_t pointers_placed = 0;
    uint64_t num_pointers = pointer_orderings[0].size();
    std::vector<uint64_t> pointers(num_pointers);
    
    while (next_val > val && length < remaining) {
        length += 1;
        dist_from_last_pointer += 1;
        
        if (dist_from_last_pointer == cur_pointer_distance && next_val != val) {
            dist_from_last_pointer = 0;
            if (pointers_placed < pointers.size()) {
                pointers[pointers_placed] = next_val;
                pointers_placed += 1;
            } else {
                pointers[pointer_sequence[sequence_counter]] = next_val;
                sequence_counter += 1;
            }
            if (pointers_placed == pointers.size() && (sequence_counter % (pointers.size() / 2) == 0)) {
                cur_pointer_distance *= 2;
            }
            if (sequence_counter == pointer_sequence.size()) {
                sequence_counter = 0;
            }
        }
        A[next_val] |= VISITED_FLAG;
        next_val = A[next_val] & INDEX_MASK;
    }
    
    if (next_val == val) {
        remaining.fetch_sub(length);
        Cycle_Chunk new_chunk;
        if (pointers_placed == 0) {
            if (length > 2) {
                chunks.push_back({val, A[val] & INDEX_MASK, val});
            }
            return;
        }
        
        if (pointers_placed == num_pointers) {
            const std::vector<uint64_t>& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<uint64_t> pointers_sorted(num_pointers);
            for (uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = std::move(pointers_sorted);
        }
        
        for (uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id] & INDEX_MASK;
            new_chunk.last_id = (i == pointers_placed - 1) ? pointers[0] : pointers[i + 1];
            chunks.push_back(new_chunk);
        }
    }
}

// Master coordinator for parallel leadbit execution mapping threaded queues against MSB state tags.
void lead_bit_parallel(std::span<uint64_t> A, uint32_t num_threads = 1) {
    constexpr uint64_t MIN_DISTANCE = 2048;
    uint64_t n = A.size();

    std::vector<std::vector<uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    std::vector<std::vector<Cycle_Chunk>> chunk_lists(num_threads);
    std::atomic<size_t> remaining{n};

    // Phase 1: Parallel cyclic leader tag mapping
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([=, &A, &chunk_lists, &remaining, &pointer_orderings, &pointer_sequence]() {
                auto& local = chunk_lists[t];
                for (uint64_t i = t; i < n; i += num_threads) {
                    if (remaining == 0) break;
                    if (!(A[i] & VISITED_FLAG)) {
                        check_min_leader_parallel_leadbit(A, i, remaining, local, MIN_DISTANCE, pointer_sequence, pointer_orderings);
                    }                  
                }
            });
        }
    }

    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    size_t total_size = 0;
    for (const auto& v : chunk_lists) total_size += v.size();
    chunks.reserve(total_size);

    for (auto& v : chunk_lists) {
        chunks.insert(chunks.end(), v.begin(), v.end());
    }

    // Interstitial MSB clearing pass
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (uint64_t i = t; i < n; i += num_threads) {
                    A[i] &= INDEX_MASK;
                }
            });
        }
    }

    // Phase 2: Parallelized chunk execution
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t i = index.fetch_add(1);
                    if (i >= chunks.size()) break;
                    invert_chunk(A, chunks[i]);
                }
            });
        }
    }
}

// Extends the parallel chunk generation structure to leverage a designated external BitVector for states.
void check_min_leader_parallel_bitvec(std::span<uint64_t> A, uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& local_chunks, 
    uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, const std::vector<std::vector<uint64_t>>& pointer_orderings, sdsl::bit_vector& bitvec, uint64_t bitvector_index, uint64_t num_threads) {
    
    uint64_t next_val = A[val];
    uint64_t length = 1;
    uint64_t dist_from_last_pointer = 1;
    uint64_t sequence_counter = 0;
    uint64_t cur_pointer_distance = min_distance;
    uint64_t pointers_placed = 0;
    uint64_t num_pointers = pointer_orderings[0].size();
    std::vector<uint64_t> pointers(num_pointers);
    
    while (next_val > val && length < remaining) {
        if (((next_val % num_threads) == (val % num_threads)) && ((next_val - val) / num_threads <= bitvec.size() && bitvec[((next_val - val) / num_threads + bitvector_index) % bitvec.size()] == 1)) {
            break;
        }
        if (((next_val % num_threads) == (val % num_threads)) && (next_val - val) / num_threads <= bitvec.size()) {
            bitvec[((next_val - val) / num_threads + bitvector_index) % bitvec.size()] = 1;
        }

        length += 1;
        next_val = A[next_val];
        dist_from_last_pointer += 1;
        
        if (dist_from_last_pointer == cur_pointer_distance && next_val != val) {
            dist_from_last_pointer = 0;
            if (pointers_placed < pointers.size()) {
                pointers[pointers_placed] = next_val;
                pointers_placed += 1;
            } else {
                pointers[pointer_sequence[sequence_counter]] = next_val;
                sequence_counter += 1;
            }
            if (pointers_placed == pointers.size() && (sequence_counter % (pointers.size() / 2) == 0)) {
                cur_pointer_distance *= 2;
            }
            if (sequence_counter == pointer_sequence.size()) {
                sequence_counter = 0;
            }
        }
    }
    
    if (next_val == val) {
        remaining.fetch_sub(length);
        Cycle_Chunk new_chunk;
        
        if (pointers_placed == 0) {
            if (length > 2) {
                local_chunks.push_back({val, A[val], val});
            }
            return;
        }
        
        if (pointers_placed == num_pointers) {
            const std::vector<uint64_t>& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<uint64_t> pointers_sorted(num_pointers);
            for (uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = std::move(pointers_sorted);
        }
        
        for (uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id];
            new_chunk.last_id = (i == pointers_placed - 1) ? pointers[0] : pointers[i + 1];
            local_chunks.push_back(new_chunk);
        }
    }
}

// Base functions translating element index metadata out-of-band utilizing empty upper integer bounds.
uint64_t offset_f(uint64_t n, uint64_t next, uint64_t cur, uint64_t max_offset) {
    if (next >= n) return next;
    
    if (next > cur && next - cur <= max_offset / 2) {
        return n - 1 + max_offset / 2 + next - cur;
    } else if (cur > next && cur - next <= max_offset / 2) {
        return n - 1 + cur - next;
    }
    return next;
}

uint64_t offset_f_inverse(uint64_t n, uint64_t next, uint64_t cur, uint64_t max_offset) {
    if (next >= n) {
        if (next - n + 1 <= max_offset / 2) {
            return n - 1 + cur - next;
        } else {
            return next - n + 1 - max_offset / 2 + cur;
        }
    }
    return next;
}

// Extends the parallel min leader structural checks by decoding element metadata locally.
void check_min_leader_offset_parallel(
    std::span<uint64_t> A, size_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& local_chunks, 
    uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, 
    const std::vector<std::vector<uint64_t>>& pointer_orderings, uint64_t max_offset) 
{
    size_t n = A.size();
    size_t next_val = offset_f_inverse(n, A[val], val, max_offset);
    
    size_t length = 1;
    uint64_t dist_from_last_pointer = 1;
    size_t sequence_counter = 0;
    uint64_t cur_pointer_distance = min_distance;
    size_t pointers_placed = 0;
    size_t num_pointers = pointer_orderings[0].size();
    std::vector<size_t> pointers(num_pointers);

    while (next_val > val && length < remaining) {
        length += 1;
        dist_from_last_pointer += 1;
        
        if (dist_from_last_pointer == cur_pointer_distance && next_val != val) {
            dist_from_last_pointer = 0;
            if (pointers_placed < pointers.size()) {
                pointers[pointers_placed] = next_val;
                pointers_placed += 1;
            } else {
                pointers[pointer_sequence[sequence_counter]] = next_val;
                sequence_counter += 1;
            }
            if (pointers_placed == pointers.size() && (sequence_counter % (pointers.size() / 2) == 0)) {
                cur_pointer_distance *= 2;
            }
            if (sequence_counter == pointer_sequence.size()) {
                sequence_counter = 0;
            }
        }
        
        A[next_val] = offset_f(n, A[next_val], next_val, max_offset);
        next_val = offset_f_inverse(n, A[next_val], next_val, max_offset);
    }
    
    if (next_val == val) {
        remaining.fetch_sub(length);
        Cycle_Chunk new_chunk;
        
        if (pointers_placed == 0) {
            if (length > 2) {
                local_chunks.push_back({val, offset_f_inverse(n, A[val], val, max_offset), val});
            }
            return;
        }
        
        if (pointers_placed == num_pointers) {
            const std::vector<uint64_t>& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<size_t> pointers_sorted(num_pointers);
            for (size_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = std::move(pointers_sorted);
        }
        
        for (size_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = offset_f_inverse(n, A[new_chunk.first_id], new_chunk.first_id, max_offset);
            new_chunk.last_id = (i == pointers_placed - 1) ? pointers[0] : pointers[i + 1];
            local_chunks.push_back(new_chunk);
        }
    }
}

// Master execution node for coordinating parallel inversion against highly-encoded offset vectors.
void min_leader_offset_parallel(std::span<uint64_t> A, uint32_t num_threads = 1, uint64_t max_offset = 0) {
    constexpr uint64_t MIN_DISTANCE = 2048;
    size_t n = A.size();
    
    // Bounds inference mapping for dynamic max offset boundaries
    if (max_offset == 0) {
        max_offset = std::bit_ceil(n) - n - 1;
        std::cerr << "max_offset = " << max_offset << "\n";
    }

    std::vector<std::vector<uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    std::vector<std::vector<Cycle_Chunk>> chunk_lists(num_threads);
    std::atomic<size_t> remaining{n};
    
    // Phase 1: Thread-striped structural generation utilizing encoded parameters
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&A, &chunk_lists, &remaining, &pointer_orderings, &pointer_sequence, t, n, num_threads, MIN_DISTANCE, max_offset]() {
                std::vector<Cycle_Chunk> local_chunks;
                for (size_t i = t; i < n; i += num_threads) {
                    if (remaining == 0) break;
                    if (A[i] < n) {
                        check_min_leader_offset_parallel(A, i, remaining, local_chunks, MIN_DISTANCE, pointer_sequence, pointer_orderings, max_offset);        
                    }
                }
                chunk_lists[t] = std::move(local_chunks);
            });
        }
    }

    // Queue ingestion mapping
    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    size_t total_size = 0;
    for (const auto& v : chunk_lists) total_size += v.size();
    chunks.reserve(total_size);

    for (auto& v : chunk_lists) {
        chunks.insert(chunks.end(), std::make_move_iterator(v.begin()), std::make_move_iterator(v.end()));
    }

    // Cleanup phase addressing stray offset payloads
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (size_t i = t; i < n; i += num_threads) {
                    if (A[i] >= n) {
                        if (A[i] - n + 1 <= max_offset / 2) {
                            A[i] = n - 1 + i - A[i];
                        } else {
                            A[i] = A[i] - n + 1 - max_offset / 2 + i;
                        }
                    }
                }
            });
        }
    }

    // Final multi-threaded inversion deployment
    {
        std::vector<std::jthread> workers;
        for (uint64_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t i = index.fetch_add(1);
                    if (i >= chunks.size()) break;
                    invert_chunk(A, chunks[i]);
                }
            });
        }
    }
}

// -----------------------------------------------------------------------------
// Landmark Based Parallel Inversions
// -----------------------------------------------------------------------------
// Leverages explicit MSB flagging intertwined with periodic "landmark" cache markers.
void landmark_lead_bit(std::span<uint64_t> A, uint32_t num_threads) {
    uint64_t n = A.size();
    if (n <= 1) return;
    num_threads = std::max(1u, num_threads);

    constexpr uint64_t DELTA = 1024; // Cache-aligned parameterization for spacing pointers
    const uint64_t num_ptrs = (n + DELTA - 1) / DELTA;

    std::vector<uint64_t> ptr_dest(num_ptrs);

    // Phase 1: Local anchor population prior to concurrent mutation
    {
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);
        for (uint32_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                    uint64_t i = idx * DELTA;
                    if (i < n) {
                        ptr_dest[idx] = A[i];
                    }
                }
            });
        }
    }

    // Phase 2: Inverting chains dynamically between resolved block borders
    {
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);
        for (uint32_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                    uint64_t i = idx * DELTA;
                    if (i >= n) continue;

                    uint64_t curr = i;
                    uint64_t next = ptr_dest[idx];

                    while (next % DELTA != 0) {
                        uint64_t nn = A[next];
                        A[next] = curr | VISITED_FLAG;
                        curr = next;
                        next = nn;
                    }
                    A[next] = curr | VISITED_FLAG;
                }
            });
        }
    }

#ifndef SEQUENTIALREPAIR

    // Phase 3 (replaces old Phase 3 + Phase 4):
    // Cache-line striped flag clearing + leader discovery, barrier, then disjoint cycle inversion
    {
        constexpr uint64_t CHUNK = 64; // 512 bytes (8 cache lines of uint64_t)
        const uint64_t stride = static_cast<uint64_t>(num_threads) * CHUNK;

        std::barrier sync_point(static_cast<std::ptrdiff_t>(num_threads));
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);

        for (uint32_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                std::vector<uint64_t> local_leaders;

                // Phase 3a: Strip VISITED_FLAG on Phase 2 nodes and discover residual leaders
                for (uint64_t base = static_cast<uint64_t>(t) * CHUNK; base < n; base += stride) {
                    const uint64_t end = std::min(base + CHUNK, n);
                    for (uint64_t i = base; i < end; ++i) {
                        uint64_t val = A[i];
                        if ((val & VISITED_FLAG) != 0) {
                            A[i] = val & INDEX_MASK;
                            continue;
                        }

                        if (val == i) continue; // 1-cycle is already its own inverse

                        uint64_t curr_check = val;
                        bool is_leader = true;
                        while (curr_check != i) {
                            if (curr_check < i) {
                                is_leader = false;
                                break;
                            }
                            curr_check = A[curr_check];
                        }

                        if (is_leader) {
                            local_leaders.push_back(i);
                        }
                    }
                }

                // Wait until all threads finish Phase 3a reads before mutating residual cycles
                sync_point.arrive_and_wait();

                // Phase 3b: Invert vertex-disjoint residual cycles cleanly (no VISITED_FLAG needed)
                for (uint64_t i : local_leaders) {
                    uint64_t curr = i;
                    uint64_t next = A[i];

                    while (next != i) {
                        uint64_t nn = A[next];
                        A[next] = curr;
                        curr = next;
                        next = nn;
                    }
                    A[i] = curr;
                }
            });
        }
    }

#else

    // Sequential fallback: invert stranded cycles and strip VISITED_FLAG in a single pass
    for (uint64_t i = 0; i < n; ++i) {
        if ((A[i] & VISITED_FLAG) != 0) {
            A[i] &= INDEX_MASK;
            continue;
        }

        uint64_t curr = i;
        uint64_t next = A[i];

        while (next != i) {
            uint64_t nn = A[next];
            A[next] = curr | VISITED_FLAG; // Every other node in this cycle has index greater than i
            curr = next;
            next = nn;
        }
        A[i] = curr;
    }

#endif
}

// Extrapolates the landmark architecture away from in-place MSB flags via a globally thread-safe BitVector.
void landmark_bitvec(std::span<uint64_t> A, uint32_t num_threads) {
    uint64_t n = A.size();
    constexpr uint64_t DELTA = 1024;
    const uint64_t num_ptrs = (n + DELTA - 1) / DELTA;
    
    std::vector<uint64_t> ptr_dest(num_ptrs);

    // Initial anchor injection step
    {
        std::vector<std::jthread> workers;
        for (uint32_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                    uint64_t i = idx * DELTA;
                    if (i < n) { 
                        ptr_dest[idx] = A[i];
                    }
                }
            });
        }
    }
    
    // Centralized concurrent visitation tracker implementation
    atomicbitvector::atomic_bv_t bitvector(n);

    // Primary chain linkage mapping
    {
        std::vector<std::jthread> workers;
        for (uint32_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                    uint64_t i = idx * DELTA;
                    if (i >= n) continue;

                    uint64_t curr = i;
                    uint64_t next = ptr_dest[idx]; 

                    while (next % DELTA != 0) {
                        uint64_t nn = A[next];
                        bitvector.set(next);
                        A[next] = curr;
                        curr = next;
                        next = nn;
                    }

                    bitvector.set(next);
                    A[next] = curr;
                }
            });
        }
    }

#ifndef SEQUENTIALREPAIR

    // Residual chain sweeps: split into read-only leader election and disjoint mutation
    {
        std::barrier sync_point(static_cast<std::ptrdiff_t>(num_threads));
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);

        for (uint32_t t = 0; t < num_threads; ++t) {
            workers.emplace_back([&, t]() {
                std::vector<uint64_t> local_leaders;

                // Phase 3a: Strictly read-only leader discovery
                for (uint64_t i = t; i < n; i += num_threads) {
                    if (bitvector.test(i)) continue;

                    uint64_t curr_check = A[i];
                    if (curr_check == i) continue; // 1-cycle is already its own inverse

                    bool is_leader = true;
                    while (curr_check != i) {
                        if (curr_check < i) {
                            is_leader = false;
                            break;
                        }
                        curr_check = A[curr_check];
                    }

                    if (is_leader) {
                        local_leaders.push_back(i);
                    }
                }

                // Ensure all threads finish reading A before any thread mutates A
                sync_point.arrive_and_wait();

                // Phase 3b: Invert vertex-disjoint residual cycles
                for (uint64_t i : local_leaders) {
                    uint64_t curr = i;
                    uint64_t next = A[i];

                    while (next != i) {
                        uint64_t nn = A[next];
                        A[next] = curr;
                        curr = next;
                        next = nn;
                    }
                    A[i] = curr;
                }
            });
        }
    }

#else
    for (uint64_t i = 0; i < n; ++i) {
        if (!bitvector.set(i)) {
            uint64_t curr = i;
            uint64_t next = A[i];

            while (next != i) {
                uint64_t nn = A[next];
                bitvector.set(next);
                A[next] = curr;
                curr = next;
                next = nn;
            }
            A[i] = curr;
        }
    }
#endif
}

