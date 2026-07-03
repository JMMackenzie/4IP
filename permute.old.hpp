#pragma once

#include "util.hpp"
#include <sdsl/bit_vectors.hpp>
#include <immintrin.h>
#include <execution>
#include <atomic>
#include <thread>
#include <algorithm>
#include <pthread.h>
#include "atomic_bitvector.hpp"
#include <bit>
#include <barrier>

using namespace sdsl;

// Don't invert, just sum into dest[0]
void dumb_sum(std::span<const uint64_t> src, std::span<uint64_t> dest) {
    for (size_t i = 0; i < src.size(); ++i) {
        dest[0] += src[i];
    }
}

// The direct algorithm. Sequential reads across the src, random writes
// into dest. Textbook/folklore.
void direct(std::span<const uint64_t> src, std::span<uint64_t> dest) {
    for (size_t i = 0; i < src.size(); ++i) {
        dest[src[i]] = i;
    }
}

// The bucketing algorithm
void bucketing(std::span<const uint64_t> src, std::span<uint64_t> dest, size_t log_bsize = 21) {
    
    // Set up our buckets
    const size_t bsize = 1 << log_bsize;
    const size_t n = src.size();
    const size_t bcount = (n + bsize - 1) / bsize;
    
    // Set up buckets
    std::vector<std::pair<uint64_t, uint64_t>> buckets(n);

    // Set up offset 'pointers' -- the first index of each block in buckets
    std::vector<uint64_t> offsets(bcount);
    for (size_t i = 0; i < bcount; ++i) { 
        offsets[i] = i * bsize;
    } 

    // Phase one: Bucket elements
    for (size_t i = 0; i < n; ++i) {
        uint64_t idx = src[i];
        size_t bucket = idx >> log_bsize;
        size_t offset = offsets[bucket]++;
        buckets[offset].first = i;
        buckets[offset].second = idx;
    }

    // Phase two: Refine buckets
    for (size_t i = 0; i < n; ++i) {
        dest[buckets[i].second] = buckets[i].first;
    }
}

// The ``simple'' algorithm. Sequential reads across the src, random writes
// into dest. Chunked parallel workers.
void direct_parallel(std::span<const uint64_t> src, std::span<uint64_t> dest, uint32_t num_threads = 1) {

    // Split n across threads, each thread working on its own chunk
    std::vector<std::thread> workers;
    size_t chunk_size = (src.size() + num_threads - 1) / num_threads;
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([=, &src, &dest]() {
                size_t start = t * chunk_size;
                size_t end = std::min(start + chunk_size, src.size());
                for (size_t i = start; i < end; ++i) {
                    dest[src[i]] = i;
                }
        });
    }

    // Wait for our last fellow
    for (auto& worker : workers) worker.join();
}

// k-pass for k=2, unrolled
void unrolled_twopass(std::span<const uint64_t> src, std::span<uint64_t> dest) {
    const uint64_t half = src.size() / 2;
    for (size_t i = 0; i < src.size(); ++i) {
        uint64_t idx = src[i];
        if (idx < half) {
            dest[idx] = i;
        }
    }
    for (size_t i = 0; i < src.size(); ++i) {
        uint64_t idx = src[i];
        if (idx >= half) {
            dest[idx] = i;
        }
    }
}

// A more generic k-pass algorithm. We found that this did not work very well, and
// k=2 was most competitive, especially on larger inputs. Recommend using the
// unrolled_twopass approach if you prefer k=2.
void multipass(std::span<const uint64_t> src, std::span<uint64_t> dest, uint64_t pass_count = 4) {
    const uint64_t n = src.size();
    const size_t block_size = (n + pass_count - 1) / pass_count;
    
    // Iterate through each set of ranges we want to take into the destination
    for (uint64_t lo = 0; lo < n; lo += block_size) {
        uint64_t hi = std::min(n, lo + block_size);

        // Now walk src and pick up any values in the range of interest
        for (size_t i = 0; i < n; ++i) {
            uint64_t idx = src[i];
            if (idx >= lo && idx < hi) {
                dest[idx] = i;
            }
        }
    }
}

// Minimum leader algorithm and helpers
// Implemented from Inverting permutations in place.
bool check_min_leader(std::span<uint64_t> src, uint64_t val) {
    uint64_t next_val = src[val];
    while (next_val > val) {
        next_val = src[next_val];
    }
    return next_val == val;
}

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

void min_leader(std::span<uint64_t> src)
{
    uint64_t n = src.size();
    uint64_t ext_id = 0;
    while (ext_id < n) {
        if (check_min_leader(src, ext_id)) {
            invert_min_leader(src, ext_id);
        }
        ext_id += 1;
    }
}

// Min leader (with heuristics) algorithm and helpers
// Applies heuristic 2
bool check_min_leader_heuristics(std::span<uint64_t> src, uint64_t val, uint64_t remaining) {
    uint64_t next_val = src[val];
    uint64_t length = 1;
    while (next_val > val && length < remaining) {
        next_val = src[next_val];
        length += 1;
    }
    return next_val == val;
}

// Applies heuristic 1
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

#define H1
#define H2
#define H3
void min_leader_heuristics(std::span<uint64_t> src)
{
    uint64_t n = src.size();
    uint64_t remaining = n;
    #ifdef H3
    uint64_t ext_id = 1;
    invert_min_leader_heuristics(src, 0, remaining);
    #else
    uint64_t ext_id = 0;
    #endif
    while (ext_id < n && remaining > 0) {
        #ifdef H1
        if (check_min_leader_heuristics(src, ext_id, remaining)) {
        #else
        if (check_min_leader(src, ext_id)) {
        #endif
            #ifdef H2
            invert_min_leader_heuristics(src, ext_id, remaining);
            #else
            invert_min_leader(src, ext_id);
            #endif
        }
        ext_id += 1;
    }
}

// Internal bit vector algorithm and helper
// Uses a bit vector to determine if an element is a min leader
// Bit vector stored at most significant digit of each integer
void invert_lead_bit(std::span<uint64_t> src, uint64_t id) {
    uint64_t leader = id;
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        src[cur] = prev | (1ULL << 63);
        prev = cur;
        cur = next;
    }
    src[leader] = prev;
}

void lead_bit(std::span<uint64_t> src)
{
    uint64_t n = src.size();
    uint64_t ext_id = 0;
    while (ext_id < n) {
        if (src[ext_id] & (1ULL << 63)) {
            src[ext_id] &= ~(1ULL << 63);
        } else {
            invert_lead_bit(src, ext_id);
        }
        ext_id += 1;
    }
}

// External bitvector algorithm and helper
// Keeps a bitvector of a fixed size (parameter) that stores whether elements are not minleaders (within the context window)
// Applies heuristics as well
bool check_min_leader_external_bitvector_heuristics(std::span<uint64_t> src, uint64_t val, bit_vector& bitvec, uint64_t bitvector_index, uint64_t remaining) {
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

void invert_min_leader_external_bitvector_heuristics(std::span<uint64_t> src, uint64_t id, bit_vector& bitvec, uint64_t bitvector_index, uint64_t& remaining) {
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


// El zein cor 2 algorithm
void invert_min_leader_elzein_cor2_heuristics(std::span<uint64_t> A, std::uint64_t id, bit_vector& bitvec, std::uint64_t bitvector_index, std::uint64_t& remaining) {
    std::uint64_t leader = id;
    std::uint64_t cur = A[leader];
    std::uint64_t prev = leader;
    while (cur != leader) {
        std::uint64_t next = A[cur];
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

void min_leader_elzein_cor2_heuristics(std::span<uint64_t> A)
{
    std::uint64_t bitvector_size = 0b1 << 19;
    std::uint64_t bitvector_index = 0;
    std::uint64_t n = A.size();
    std::uint64_t remaining = n;
    bit_vector bitvec = bit_vector(bitvector_size, 0);
    std::uint64_t ext_id = 0;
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


// Parameter: How many bits to allocate to the BV
void min_leader_external_bitvector_heuristics(std::span<uint64_t> src, size_t bitvector_size)
{
    uint64_t n = src.size();
    uint64_t bitvector_index = 0;
    uint64_t remaining = n;
    bit_vector bitvec = bit_vector(bitvector_size, 0);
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


// Min leader offset heuristics algorithm and helper
// Use offsets from -max_offset/2 to max_offset/2
// After inverting cycle, if distance between two consecutive (in cycle) elements is an offset, change element to n + offset
// Check min leader as before, but if element >= n, then fix element to point to correct location and return false
// Uses the three heuristics as well
bool check_min_leader_offset_heuristics(std::span<uint64_t> src, uint64_t val, uint64_t max_offset, uint64_t remaining) {
    uint64_t n = src.size();
    if (src[val] >= n) {
        if (src[val] - n + 1 <= max_offset/2) {
            src[val] = n - 1 + val - src[val];
        } else {
            src[val] = src[val] - n + 1 - max_offset/2 + val;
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

void invert_min_leader_offset_heuristics(std::span<uint64_t> src, uint64_t id, uint64_t max_offset, uint64_t& remaining) {
    uint64_t n = src.size();
    uint64_t leader = id;
    uint64_t cur = src[leader];
    uint64_t prev = leader;
    while (cur != leader) {
        uint64_t next = src[cur];
        if (cur > prev && cur - prev <= max_offset/2) {
            src[cur] = n - 1 + cur - prev;
        } else if (prev > cur &&  prev - cur <= max_offset/2) {
            src[cur] = n - 1 + max_offset/2 + prev - cur;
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


// max_offset is hyperparameter
void min_leader_offset_heuristics(std::span<uint64_t> src, size_t max_offset = 0)
{   uint64_t n = src.size();
    // Use the difference to the next power of two
    if (max_offset == 0) {
        uint64_t next_power = std::bit_ceil(n);
        uint64_t diff = next_power - n - 1;
        max_offset = diff;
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
    while (ext_id < n) {
        if (src[ext_id] >= n) {
            if (src[ext_id] - n + 1 <= max_offset/2) {
                src[ext_id] = n - 1 + ext_id - src[ext_id];
            } else {
                src[ext_id] = src[ext_id] - n + 1 - max_offset/2 + ext_id;
            }
        }
        ext_id += 1;
    }
}

// Boothroyd implementation
void boothroyd(std::span<uint64_t> src)
{
    uint64_t n = src.size();
    for (uint64_t k = 0; k < n; ++k) {
        src[k] = src[k] | (1ULL << 63);
    }
    uint64_t m = 0;
    uint64_t j;
    uint64_t i;
    while (m < n) {
        j = m;
        i = src[j];
        while (!(i & (1ULL << 63))) {
            j = i;
            i = src[j];
        }
        src[j] = src[i & ~(1ULL << 63)];
        src[i & ~(1ULL << 63)] = m;
        m += 1;
    }
}


// Guspiel's cycle algorithm (O(n^1.5) time and in-place)

// Tortoise and hare algorithm for cycle detection (detects cycle length and distance to cycle)
void gus_tortoise_and_hare(std::span<uint64_t> src,  std::uint64_t start, std::uint64_t& cycle_length, std::uint64_t& dist_to_cycle) {
    std::uint64_t tortoise = start;
    std::uint64_t hare = start;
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

// Tortoise and hare algorithm for cycle detection (detects cycle length and distance to cycle)
// Terminates early after max steps
void gus_limited_tortoise_and_hare(std::span<uint64_t> src,  std::uint64_t start, std::uint64_t max, std::uint64_t& cycle_length, std::uint64_t& dist_to_cycle) {
    std::uint64_t tortoise = start;
    std::uint64_t hare = start;
    cycle_length = 0;
    dist_to_cycle = 0;

    do {
        if (max == 0) {
            return;
        }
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


std::uint64_t permute_power(std::span<uint64_t> src, std::uint64_t id, std::uint64_t power) {
    while (power > 0) {
        id = src[id];
        power -= 1;
    }
    return id;
}

void gus_encode(std::uint64_t id, std::uint64_t k, std::uint64_t& s, std::uint64_t& cycle_length) {
    s = id/k + k + 1;
    cycle_length = id % k + 1;
}

std::uint64_t gus_decode(std::uint64_t k, std::uint64_t& s, std::uint64_t& cycle_length) {
    return (s - (k+1)) * k + cycle_length - 1;
}

void gus_restore_long_cycle(std::span<uint64_t> src, std::uint64_t leader, std::uint64_t k, std::uint64_t& S) {
    std::uint64_t cycle_length, dist_to_cycle;

    // Decode first segment using S and cycle length
    gus_tortoise_and_hare(src, leader, cycle_length, dist_to_cycle);
    std::uint64_t segment_size = dist_to_cycle + cycle_length;
    std::uint64_t last = permute_power(src, leader, segment_size - 1);
    std::uint64_t bg = gus_decode(k, S, cycle_length);
    src[last] = bg;
    // Decode using segment size and cycle length
    while (true) {
        gus_tortoise_and_hare(src, bg, cycle_length, dist_to_cycle);
        segment_size = dist_to_cycle + cycle_length;
        last = permute_power(src, bg, segment_size - 1);
        if (segment_size == 2*k+1) {  // Last segment
            src[last] = leader;
            S = cycle_length;
            return;
        } else {
            bg = gus_decode(k, segment_size, cycle_length);
            src[last] = bg;
        }
    }
}


void gus_make_segments(std::span<uint64_t> src, std::uint64_t leader, std::uint64_t k, std::uint64_t& S, std::uint64_t& bg_of_sg_created_first) {
    std::uint64_t to_encode = leader;
    std::uint64_t v1 = src[leader];
    std::uint64_t s, cycle_length, next_v1, v, prev, cur, next;
    bool last_segment;
    while (true) {
        last_segment = false;
        v = v1;
        // Checks if in last segment
        for (std::uint64_t i = 0; i <= 2*k; ++i) {
            if (v == leader) {
                last_segment = true;
                break;
            }
            v = src[v];
        }
        if (last_segment) {
            break;
        }
        // Sets s and cycle length
        if (to_encode == leader) {
            s = 2*k+1;
            cycle_length = 1;
        } else {
            gus_encode(to_encode, k, s, cycle_length);
        }
        prev = v1;
        cur = src[prev];
        next = src[cur];
        // Inverses and sets segment size / cycle length based on computed values
        for (std::uint64_t i = 1; i <= s-1; ++i) {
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
    // Inverts last segment
    S = s;
    prev = v1;
    cur = src[prev];
    next = src[cur];
    while (prev != leader) {
        src[cur] = prev;
        prev = cur;
        cur = next;
        next = src[cur];
    }
    src[v1] = to_encode;
}

void gus_invert_permutation(std::span<uint64_t> src) {
    std::uint64_t n = src.size();
    std::uint64_t cycle_length, dist_to_cycle, S, bg_of_sg_created_first, first_S;
    std::uint64_t k = ceil(std::sqrt(n));
    std::uint64_t storage = n;
    for (std::uint64_t i = 0; i <= n-1; ++i) {
        gus_limited_tortoise_and_hare(src, i, 4*k+2, cycle_length, dist_to_cycle);
        if (cycle_length == 0 && dist_to_cycle == 0) { // In long cycle
            gus_make_segments(src, i, k, S, bg_of_sg_created_first);
            if (storage == n) {
                first_S = S;
            } else {
                // Stores S using previous long cycle
                std::uint64_t segment_size = 1;
                std::uint64_t cur = storage;
                std::uint64_t next = src[cur];
                while  (cur != next) {
                    segment_size += 1;
                    cur = next;
                    next = src[cur];
                }
                std::uint64_t count = 0;
                cur = storage;
                while (segment_size - count != S) {
                    cur = src[cur];
                    count += 1;
                }
                src[next] = cur;

                // Ensures cycle within segment inverted correctly
                cur = next;
                std::uint64_t min = cur;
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
        } else if (dist_to_cycle >= 1) { // In tail of segment
            continue;
        } else { // In cycle
            if (check_min_leader(src, i)) {
                invert_min_leader(src, i);
            }
        }
    }
    // Inverts all cycles of segments (which were inverted twice in last for loop)
    for (std::uint64_t i = 0; i <= n-1; ++i) {
        gus_limited_tortoise_and_hare(src, i, 4*k+2, cycle_length, dist_to_cycle);
        if (dist_to_cycle == 1) {
            invert_min_leader(src, src[i]);
        }
    }
    // Fixes all long cycles
    S = first_S;
    for (std::uint64_t i = 0; i <= n-1; ++i) {
        gus_limited_tortoise_and_hare(src, i, 4*k+1, cycle_length, dist_to_cycle);
        if (dist_to_cycle >= 1) {
            gus_restore_long_cycle(src, i, k, S);
        }
    }
}




/* Parallel code below XXX */

// used for inverting cycles in parallel
struct Cycle_Chunk {
    std::uint64_t first_id;
    std::uint64_t second_id;
    std::uint64_t last_id;
};

void invert_chunk(std::span<uint64_t> A, Cycle_Chunk chunk) {
    std::uint64_t cur = chunk.second_id;
    std::uint64_t prev = chunk.first_id;
    while (cur != chunk.last_id) {
        std::uint64_t next = A[cur];
        A[cur] = prev;
        prev = cur;
        cur = next;
    }
    A[cur] = prev;
}

bool check_sorted(const std::vector<uint64_t>& list) {
    return std::is_sorted(list.begin(), list.end());
}

// Note: We assume max_pointers -- thread count T -- is even
void move_el_to_back(std::uint64_t el_id, std::vector<uint64_t>& list) {
    std::uint64_t el = list[el_id];
    for (std::uint64_t i = el_id; i < list.size() - 1; i++) {
        list[i] = list[i+1];
    }
    list[list.size()-1] = el;
} 

// Assume num_pointers is even
void create_pointer_sequence_and_orderings(std::uint64_t num_pointers, std::vector<uint64_t>& pointer_sequence, std::vector<std::vector<std::uint64_t>>& pointer_orderings) {
    std::vector<uint64_t> current_positions(num_pointers);
    std::iota(current_positions.begin(), current_positions.end(), uint64_t{0});
    
    pointer_orderings.push_back(current_positions);
    std::rotate(current_positions.begin(), current_positions.begin() + 1, current_positions.end());
    pointer_orderings.push_back(current_positions);
    std::uint64_t count = 1;
    const std::uint64_t count_reset_threshold = num_pointers / 2;
    if (count + 1 > count_reset_threshold) {
        count = 0;
    }
    while (!(check_sorted(current_positions))) {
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


// Min leader parallel final version
void check_min_leader_parallel_w_chunks(std::span<uint64_t> A, std::uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& chunks, 
    std::uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, const std::vector<std::vector<std::uint64_t>>& pointer_orderings, std::vector<uint64_t>& pointers) {
    std::uint64_t next_val = A[val];
    std::uint64_t length = 1;
    std::uint64_t dist_from_last_pointer = 1;
    std::uint64_t sequence_counter = 0;
    std::uint64_t cur_pointer_distance = min_distance;
    std::uint64_t pointers_placed = 0;
    std::uint64_t num_pointers = pointer_orderings[0].size();
    //std::vector<std::uint64_t> pointers(num_pointers);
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
                chunks.push_back(Cycle_Chunk{val, A[val], val});
            }
            return;
        }
        if (pointers_placed == num_pointers) {
            const auto& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<std::uint64_t> pointers_sorted(num_pointers);
            for (std::uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = pointers_sorted;
        }
        for (std::uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id];
            if (i == pointers_placed - 1) {
                new_chunk.last_id = pointers[0];
            } else {
                new_chunk.last_id = pointers[i+1];
            }
            chunks.push_back(new_chunk);
        }
    }
}


void min_leader_parallel(std::span<uint64_t> A, uint32_t num_threads = 1){
    
    // PARAM XXX
    std::uint64_t min_distance = 2048;

    std::uint64_t n = A.size();

    std::vector<std::vector<std::uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    size_t ptr_order_size = 0;
    for (size_t i = 0; i < pointer_orderings.size(); ++i) {
        ptr_order_size += pointer_orderings[i].size();
    }
    std::cerr << "Our pointer orderings use " << ptr_order_size << " words...\n";
    std::cerr << "Pointer sequence uses " << pointer_sequence.size() << " words...\n";
    std::vector<std::thread> workers;
    std::vector<std::vector<Cycle_Chunk>> chunk_lists(num_threads);
    std::atomic<size_t> remaining{n};
    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([=, &A, &chunk_lists, &remaining, &pointer_orderings, &pointer_sequence]() {
            auto& local = chunk_lists[t];
            std::vector<uint64_t> local_pointers(num_threads);
            for (std::uint64_t i = t; i < n; i += num_threads) {
                if (remaining.load(std::memory_order_relaxed) == 0) {
                    break;
                }
                check_min_leader_parallel_w_chunks(A, i, remaining, local, min_distance, pointer_sequence, pointer_orderings, local_pointers);
            }
        });
    }
    for (auto& worker : workers) worker.join();
    workers.clear();

    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    size_t total_size = 0;
    for (const auto& v : chunk_lists) total_size += v.size();
    chunks.reserve(total_size);

    std::cerr << "We need to use " << total_size << " x3 words to store indexes for parallel inversion...\n";
    for (auto& v : chunk_lists) {
        chunks.insert(chunks.end(), v.begin(), v.end());
    }

    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t i = index.fetch_add(1, std::memory_order_relaxed);
                if (i >= chunks.size()) break;
                invert_chunk(A, chunks[i]);
            }
        });
    }

    for (auto& worker : workers) worker.join();
}


// Min leader parallel final version, actually in place
bool check_min_leader_parallel_in_place(std::span<uint64_t> A, std::uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& chunks, 
    std::uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, const std::vector<std::vector<std::uint64_t>>& pointer_orderings, std::vector<uint64_t>& pointers) {
    std::uint64_t next_val = A[val];
    std::uint64_t length = 1;
    std::uint64_t dist_from_last_pointer = 1;
    std::uint64_t sequence_counter = 0;
    std::uint64_t cur_pointer_distance = min_distance;
    std::uint64_t pointers_placed = 0;
    std::uint64_t num_pointers = pointer_orderings[0].size();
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
                chunks.push_back(Cycle_Chunk{val, A[val], val});
            }
            return true;
        }
        if (pointers_placed == num_pointers) {
            const auto& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<std::uint64_t> pointers_sorted(num_pointers);
            for (std::uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = pointers_sorted;
        }
        for (std::uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id];
            if (i == pointers_placed - 1) {
                new_chunk.last_id = pointers[0];
            } else {
                new_chunk.last_id = pointers[i+1];
            }
            chunks.push_back(new_chunk);
        }
    }
    return next_val == val;
}

void min_leader_inplace_parallel(std::span<uint64_t> A, uint32_t num_threads = 1){
    
    std::uint64_t min_distance = 2048;
    std::uint64_t n = A.size();

    std::vector<std::vector<std::uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    std::vector<std::vector<Cycle_Chunk>> thread_chunks(num_threads);
    std::atomic<bool> found = false;
    std::atomic<size_t> num_threads_finished = 0;
    std::barrier sync_point(num_threads, [&]() {
    });
    std::atomic<size_t> index{0};
    
    std::vector<Cycle_Chunk> chunks;
    std::vector<std::thread> workers;
    std::atomic<size_t> remaining{n};
    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([=, &A, &thread_chunks, &remaining,
                        &pointer_orderings, &found, &sync_point, &chunks, &index, &num_threads_finished]() {
            auto& local = thread_chunks[t];
            std::vector<uint64_t> local_pointers(num_threads);
            std::uint64_t i = t;
            bool finished = false;

            while (true) {
                // --- Phase 1: checking ---
                while (i < n) {

                    if (found.load(std::memory_order_acquire)) break;
                    if (remaining.load(std::memory_order_relaxed) == 0) break;

                    bool is_leader =
                        check_min_leader_parallel_in_place(
                            A, i, remaining, local,
                            min_distance, pointer_sequence, pointer_orderings, local_pointers);

                    if (is_leader) {
                        found.store(true, std::memory_order_release);
                        i += num_threads;
                        break;
                    }
                    i += num_threads;
                }
                
                // --- wait for all threads to stop ---
                sync_point.arrive_and_wait();

                // --- Phase 2 setup (single thread merges results) ---
                if (t == 0) {
                    for (auto& v : thread_chunks) {
                        chunks.insert(chunks.end(), v.begin(), v.end());
                        v.clear();  // reset for next round
                    }
                    index.store(0, std::memory_order_relaxed);
                }

                // --- ensure all threads see chunks ---
                sync_point.arrive_and_wait();

                // --- Phase 2: parallel inversion ---
                while (true) {
                    size_t j = index.fetch_add(1, std::memory_order_relaxed);
                    if (j >= chunks.size()) break;

                    invert_chunk(A, chunks[j]);
                }

                // --- wait for all to finish ---
                sync_point.arrive_and_wait();

                // --- reset flag for next round ---
                if (t == 0) {
                    found.store(false, std::memory_order_relaxed);
                    chunks.clear();
                }

                if ((remaining.load() == 0 || i >= n) && finished == false) {
                    finished = true;
                    num_threads_finished.fetch_add(1, std::memory_order_relaxed);
                }
                sync_point.arrive_and_wait();
                if (num_threads_finished.load() == num_threads) break;
            }
        });
    }
    for (auto& worker : workers) worker.join();
}

// Internal bitvector parallel
const uint64_t VISITED_FLAG = 1ULL << 63;
const uint64_t INDEX_MASK   = ~VISITED_FLAG;

bool check_min_leader_internal_bitvector_parallel(std::span<uint64_t> src, uint64_t val) {
    // Use atomic_ref to safely read memory that other threads might be mutating
    std::atomic_ref<uint64_t> safe_src_val(src[val]);
    uint64_t next_val = safe_src_val.load(std::memory_order_relaxed);
    
    while (next_val > val && !(next_val & VISITED_FLAG)) {
        std::atomic_ref<uint64_t> safe_next(src[next_val]);
        next_val = safe_next.load(std::memory_order_relaxed);
    }
    
    return next_val == val;
}

// Internal bitvector parallel (final version)
// A subroutine used for leadbit parallel
void check_min_leader_parallel_leadbit(std::span<uint64_t> A, std::uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& chunks, 
    std::uint64_t min_distance, std::vector<uint64_t> pointer_sequence, std::vector<std::vector<std::uint64_t>>& pointer_orderings) {
    std::uint64_t next_val = A[val] & ~(1ULL << 63);
    std::uint64_t length = 1;
    std::uint64_t dist_from_last_pointer = 1;
    std::uint64_t sequence_counter = 0;
    std::uint64_t cur_pointer_distance = min_distance;
    std::uint64_t pointers_placed = 0;
    std::uint64_t num_pointers = pointer_orderings[0].size();
    std::vector<std::uint64_t> pointers(num_pointers);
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
        A[next_val] |= (1ULL << 63);
        next_val = A[next_val] & ~(1ULL << 63);
    }
    if (next_val == val) {
        remaining.fetch_sub(length);
        Cycle_Chunk new_chunk;
        if (pointers_placed == 0) {
            if (length > 2) {
                chunks.push_back(Cycle_Chunk{val , A[val] & ~(1ULL << 63), val});
            }
            return;
        }
        if (pointers_placed == num_pointers) {
            std::vector<std::uint64_t> pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<std::uint64_t> pointers_sorted(num_pointers);
            for (std::uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = pointers_sorted;
        }
        for (std::uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id]  & ~(1ULL << 63);
            if (i == pointers_placed - 1) {
                new_chunk.last_id = pointers[0];
            } else {
                new_chunk.last_id = pointers[i+1];
            }
            chunks.push_back(new_chunk);
        }
    }
}

// The parallel lead-bit algorithm
void lead_bit_parallel(std::span<uint64_t> A, uint32_t num_threads = 1){
    std::uint64_t min_distance = 2048;

    std::uint64_t n = A.size();

    std::vector<uint64_t> pointers(num_threads);
    std::vector<std::vector<std::uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    std::vector<std::thread> workers;
    std::vector<std::vector<Cycle_Chunk>> chunk_lists(num_threads);
    std::atomic<size_t> remaining{n};
    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([=, &A, &chunk_lists, &remaining, &pointer_orderings]() {
            auto& local = chunk_lists[t];
            std::vector<uint64_t> pointers(num_threads);
            for (std::uint64_t i = t; i < n; i += num_threads) {
                if (remaining == 0) {
                    break;
                }
                if (!(A[i] & (1ULL << 63))) {
                    check_min_leader_parallel_leadbit(A, i, remaining, local, min_distance, pointer_sequence, pointer_orderings);
                }                  
            }
        });
    }
    for (auto& worker : workers) worker.join();
    workers.clear();

    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    size_t total_size = 0;
    for (const auto& v : chunk_lists) total_size += v.size();
    chunks.reserve(total_size);

    for (auto& v : chunk_lists) {
        chunks.insert(chunks.end(), v.begin(), v.end());
    }

    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (std::uint64_t i = t; i < n; i += num_threads) {
                A[i] &= ~(1ULL << 63);
            }
        });
    }

    for (auto& worker : workers) worker.join();
    workers.clear();

    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t i = index.fetch_add(1);
                if (i >= chunks.size()) break;
                invert_chunk(A, chunks[i]);
            }
        });
    }

    for (auto& worker : workers) worker.join();
}


// External bitvector parallel
void check_min_leader_parallel_bitvec(std::span<uint64_t> A, std::uint64_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& local_chunks, 
    std::uint64_t min_distance, std::vector<uint64_t> pointer_sequence, std::vector<std::vector<std::uint64_t>>& pointer_orderings, bit_vector& bitvec, std::uint64_t bitvector_index, std::uint64_t num_threads) {
    std::uint64_t next_val = A[val];
    std::uint64_t length = 1;
    std::uint64_t dist_from_last_pointer = 1;
    std::uint64_t sequence_counter = 0;
    std::uint64_t cur_pointer_distance = min_distance;
    std::uint64_t pointers_placed = 0;
    std::uint64_t num_pointers = pointer_orderings[0].size();
    std::vector<std::uint64_t> pointers(num_pointers);
    while (next_val > val && length < remaining) {
        if (((next_val % num_threads) == (val % num_threads)) && ((next_val - val)/num_threads <= bitvec.size() && bitvec[((next_val - val)/num_threads + bitvector_index) % bitvec.size()] == 1)) {
            break;
        }
        if (((next_val % num_threads) == (val % num_threads)) && (next_val - val)/num_threads <= bitvec.size()) {
            bitvec[((next_val - val)/num_threads + bitvector_index) % bitvec.size()] = 1;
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
                local_chunks.push_back(Cycle_Chunk{val, A[val], val});
            }
            return;
        }
        if (pointers_placed == num_pointers) {
            std::vector<std::uint64_t> pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<std::uint64_t> pointers_sorted(num_pointers);
            for (std::uint64_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = pointers_sorted;
        }
        for (std::uint64_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = A[new_chunk.first_id];
            if (i == pointers_placed - 1) {
                new_chunk.last_id = pointers[0];
            } else {
                new_chunk.last_id = pointers[i+1];
            }
            local_chunks.push_back(new_chunk);
        }
    }
}

// Min leader offset parallel

std::uint64_t offset_f(std::uint64_t n, std::uint64_t next, std::uint64_t cur, std::uint64_t max_offset) {
    if (next >= n) {
        return next;
    }
    if (next > cur && next - cur <= max_offset/2) {
        return n - 1 + max_offset/2 + next - cur;
    } else if (cur > next &&  cur - next <= max_offset/2) {
        return n - 1 + cur - next;
    }
    return next;
}

std::uint64_t offset_f_inverse(std::uint64_t n, std::uint64_t next, std::uint64_t cur, std::uint64_t max_offset) {
    if (next >= n) {
        if (next - n + 1 <= max_offset/2) {
            return n - 1 + cur - next;
        } else {
            return next - n + 1 - max_offset/2 + cur;
        }
    }
    return next;
}

void check_min_leader_offset_parallel(
    std::span<uint64_t> A, size_t val, std::atomic<size_t>& remaining, std::vector<Cycle_Chunk>& local_chunks, 
    std::uint64_t min_distance, const std::vector<uint64_t>& pointer_sequence, 
    const std::vector<std::vector<std::uint64_t>>& pointer_orderings, std::uint64_t max_offset) 
{
    size_t n = A.size();
    size_t next_val = offset_f_inverse(n, A[val], val, max_offset);
    
    size_t length = 1;
    std::uint64_t dist_from_last_pointer = 1;
    size_t sequence_counter = 0;
    std::uint64_t cur_pointer_distance = min_distance;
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
                local_chunks.push_back(Cycle_Chunk{val, offset_f_inverse(n, A[val], val, max_offset), val});
            }
            return;
        }
        
        if (pointers_placed == num_pointers) {
            const std::vector<std::uint64_t>& pointer_ordering = pointer_orderings[sequence_counter];
            std::vector<size_t> pointers_sorted(num_pointers);
            for (size_t i = 0; i < num_pointers; i++) {
                pointers_sorted[i] = pointers[pointer_ordering[i]];
            }
            pointers = pointers_sorted;
        }
        
        for (size_t i = 0; i < pointers_placed; i++) {
            new_chunk.first_id = pointers[i];
            new_chunk.second_id = offset_f_inverse(n, A[new_chunk.first_id], new_chunk.first_id, max_offset);
            if (i == pointers_placed - 1) {
                new_chunk.last_id = pointers[0];
            } else {
                new_chunk.last_id = pointers[i+1];
            }
            local_chunks.push_back(new_chunk);
        }
    }
}

void min_leader_offset_parallel(std::span<uint64_t> A, uint32_t num_threads = 1, uint64_t max_offset = 0) {
    
    // XXX 
    std::uint64_t min_distance = 2048;

    size_t n = A.size();
    
    // Use the difference to the next power of two
    if (max_offset == 0) {
        uint64_t next_power = std::bit_ceil(n);
        uint64_t diff = next_power - n - 1;
        max_offset = diff;
        std::cerr << "max_offset = " << max_offset << "\n";
    }
 

    std::vector<std::vector<std::uint64_t>> pointer_orderings;
    std::vector<uint64_t> pointer_sequence = {0};
    create_pointer_sequence_and_orderings(num_threads, pointer_sequence, pointer_orderings);

    std::vector<std::thread> workers;
    std::vector<std::vector<Cycle_Chunk>> chunk_lists(num_threads);
    std::atomic<size_t> remaining{n};
    
    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&A, &chunk_lists, &remaining, &pointer_orderings, &pointer_sequence, t, n, num_threads, min_distance, max_offset]() {
            std::vector<Cycle_Chunk> local_chunks;
            
            for (size_t i = t; i < n; i += num_threads) {
                if (remaining == 0) {
                    break;
                }
                if (A[i] < n) {
                    check_min_leader_offset_parallel(A, i, remaining, local_chunks, min_distance, pointer_sequence, pointer_orderings, max_offset);        
                }
            }
            chunk_lists[t] = std::move(local_chunks);
        });
    }
    
    for (auto& worker : workers) worker.join();
    workers.clear();

    std::atomic<size_t> index{0};
    std::vector<Cycle_Chunk> chunks;
    size_t total_size = 0;
    for (const auto& v : chunk_lists) total_size += v.size();
    chunks.reserve(total_size);

    for (auto& v : chunk_lists) {
        chunks.insert(chunks.end(), std::make_move_iterator(v.begin()), std::make_move_iterator(v.end()));
    }

    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (size_t i = t; i < n; i += num_threads) {
                if (A[i] >= n) {
                    if (A[i] - n + 1 <= max_offset/2) {
                        A[i] = n - 1 + i - A[i];
                    } else {
                        A[i] = A[i] - n + 1 - max_offset/2 + i;
                    }
                }
            }
        });
    }

    for (auto& worker : workers) worker.join();
    workers.clear();

    for (uint64_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                size_t i = index.fetch_add(1);
                if (i >= chunks.size()) break;
                invert_chunk(A, chunks[i]);
            }
        });
    }

    for (auto& worker : workers) worker.join();
}



// A new pointer every k-th position
// multi-stage inversion, threaded between pointers
// Clean up after
// Currently uses internal BV - should try external too
void landmark_lead_bit(std::span<uint64_t> A, uint32_t num_threads) {
    uint64_t n = A.size();
    
    // Space ptrs every K positions. 
    const uint64_t DELTA = 1024;  // XXX param
    const uint64_t num_ptrs = (n + DELTA - 1) / DELTA;
   
    // ptr_dest holds A[i] where i is i*k for all DELTA in [0, n-1]
    std::vector<uint64_t> ptr_dest(num_ptrs);
    std::vector<std::thread> workers;

    // 1 - get the anchors loaded
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                uint64_t i = idx * DELTA;
                if (i < n) { // corner case for overflow
                    ptr_dest[idx] = A[i];
                }
            }
        });
    }
    // Sync up
    for (auto& w : workers) w.join();
    workers.clear();
    
    // Now we do the actual work, but we stop once we hit an index j (in terms of A)
    // such that j mod k == 0 -- this is where another thread is operating
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            // Stripe across threads
            for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                uint64_t i = idx * DELTA;
                if (i >= n) continue;

                uint64_t curr = i;
                uint64_t next = ptr_dest[idx]; 

                // Keep tracing and inverting until we hit ANY othe ptr
                while (next % DELTA != 0) {
                    uint64_t nn = A[next];
                    A[next] = curr | VISITED_FLAG;
                    curr = next;
                    next = nn;
                }

                // We can safely overwrite the target pointer here
                // because we know it's been cached for the other thread during
                // phase one (and is inside ptr_dest
                A[next] = curr | VISITED_FLAG; 
            }
        });
    }

    // Sync up
    for (auto& w : workers) w.join();
    workers.clear();

    // Now find anything we missed and fix it
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (uint64_t i = t; i < n; i += num_threads) {
                // If it doesn't have the flag, it was completely missed in stage 2
                if ((A[i] & VISITED_FLAG) == 0) {
                    uint64_t curr = i;
                    uint64_t next = A[i];
                    
                    while (next != i) {
                        uint64_t nn = A[next];
                        A[next] = curr | VISITED_FLAG;
                        curr = next;
                        next = nn;
                    }
                    A[i] = curr | VISITED_FLAG;
                }
            }
        });
    }

    // Sync up again
    for (auto& w : workers) w.join();
    workers.clear();

    // Now fix the sign bits...
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (uint64_t i = t; i < n; i += num_threads) {
                A[i] &= INDEX_MASK;
            }
        });
    }
    for (auto& w : workers) w.join();

}

void landmark_bitvec(std::span<uint64_t> A, uint32_t num_threads) {
    uint64_t n = A.size();
    
    // Space ptrs every DELTA positions. 
    const uint64_t DELTA = 1024;  // XXX param
    const uint64_t num_ptrs = (n + DELTA - 1) / DELTA;
   
    // ptr_dest holds A[i] where i is i*k for all DELTA in [0, n-1]
    std::vector<uint64_t> ptr_dest(num_ptrs);
    std::vector<std::thread> workers;

    // 1 - get the anchors loaded
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                uint64_t i = idx * DELTA;
                if (i < n) { // corner case for overflow
                    ptr_dest[idx] = A[i];
                }
            }
        });
    }
    // Sync up
    for (auto& w : workers) w.join();
    workers.clear();
   
    // Shared global BV
    atomicbitvector::atomic_bv_t bitvector(n);

    // Now we do the actual work, but we stop once we hit an index j (in terms of A)
    // such that j mod k == 0 -- this is where another thread is operating
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            // Stripe across threads
            for (uint64_t idx = t; idx < num_ptrs; idx += num_threads) {
                uint64_t i = idx * DELTA;
                if (i >= n) continue;

                uint64_t curr = i;
                uint64_t next = ptr_dest[idx]; 

                // Keep tracing and inverting until we hit ANY othe ptr
                while (next % DELTA != 0) {
                    uint64_t nn = A[next];
                    bitvector.set(next);
                    A[next] = curr;
                    curr = next;
                    next = nn;
                }

                // We can safely overwrite the target pointer here
                // because we know it's been cached for the other thread during
                // phase one (and is inside ptr_dest
                bitvector.set(next);
                A[next] = curr;
            }
        });
    }

    // Sync up
    for (auto& w : workers) w.join();
    workers.clear();

    // Now find anything we missed and fix it
    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&, t]() {
            for (uint64_t i = t; i < n; i += num_threads) {
                // If it doesn't have the flag, it was completely missed in stage 2;
                // we claimed the flag, so we can fix it here
                if (bitvector.set(i) == false) {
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
        });
    }

    // Sync up again
    for (auto& w : workers) w.join();
    workers.clear();

}


