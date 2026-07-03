#pragma once

#include <iostream>
#include <fstream>
#include <istream>
#include <vector>
#include <random>
#include <numeric>
#include <chrono>
#include <cmath>
#include <string>
#include <cassert>
#include <span>
#include <sdsl/bit_vectors.hpp>

using namespace sdsl;

// Get current clock time with microsecond resolution
inline double get_time_usecs() {
    auto now = std::chrono::system_clock::now();
    auto duration = now.time_since_epoch();
    return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
}

// Get the elapsed time, in microsecs, between two timestamps
double elapsed_usecs(double tick, double tock) {
    return std::abs(tock - tick);
}

// Reads a complete file of unsigned integers into an array, returns array.
// Assumes 64-bit integers unless source_32s is set to true.
std::vector<uint64_t> read_permutation(std::ifstream &is, bool source_32s = false) {
    // 1. Determine file size to pre-allocate memory
    is.seekg(0, std::ios::end);
    std::streamsize byte_size = is.tellg();
    is.seekg(0, std::ios::beg);

    std::vector<uint64_t> permutation;
    size_t sum = 0;
    size_t expect = 0;

    if (!source_32s) {
        size_t num_elements = byte_size / sizeof(uint64_t);
        permutation.resize(num_elements);
        is.read(reinterpret_cast<char*>(permutation.data()), byte_size);
        for (size_t i = 0; i < num_elements; ++i) {
            sum += permutation[i];
            expect += i;
        }
    } else {
        std::cerr << "Warn: Interpreting the source file as u32s...\n";
        size_t num_elements = byte_size / sizeof(uint32_t);
        
        std::vector<uint32_t> temp_buffer(num_elements);
        is.read(reinterpret_cast<char*>(temp_buffer.data()), byte_size);
        permutation.reserve(num_elements);
        for (size_t i = 0; i < num_elements; ++i) {
            permutation.push_back(temp_buffer[i]);
            sum += temp_buffer[i];
            expect += i;
        }
    }
    std::cerr << "Read " << permutation.size() << 
        " values. Sum = " << sum << 
        " with expected sum = " << expect << std::endl;

    return permutation;
}

// Generate vector[0, 1, 2, ..., n-1]
std::vector<uint64_t> generate_identity(size_t n) {
    std::vector<uint64_t> identity(n);
    std::iota(identity.begin(), identity.end(), uint64_t{0});
    return identity;
}

// Note: We did not use this, but it is here for others to try
// Generate vector[k+0, k+1, k+2, ..., n-1] (all modulo n)
std::vector<uint64_t> generate_shifted_identity(size_t n, size_t k) {
    std::vector<uint64_t> sh_identity(n);
    for (size_t i = 0; i < n; ++i) {
        sh_identity[i] = (i + k) % n;
    }
    return sh_identity;
}

// Note: We did not use this, but it is here for others to try
// Generate vector A[i] = (ik) \mod n, i \in 0..n-1
std::vector<uint64_t> generate_strided_identity(size_t n, size_t k) {

    //assert(std::gcd(n, k) == 1 && "Require gcd(n,k)=1 for a valid permutation");
    std::cerr << "Finding next highest valid stride...\n";
    while(std::gcd(n, k) != 1) { 
        k += 1; 
        k = k % n; 
    }
    std::cerr << "Info: Found stride = " << k << "\n";
    std::vector<uint64_t> st_identity(n);
    for (size_t i = 0; i < n; ++i) {
        st_identity[i] = (i * k) % n;
    }
    return st_identity;
}

// Generate a random permutation via the Mersenne twister PRNG
std::vector<uint64_t> generate_uniform_permutation(size_t n, size_t seed = 1337) {
    std::vector<uint64_t> perm = generate_identity(n);
    std::mt19937 rng(seed);
    std::shuffle(perm.begin(), perm.end(), rng);
    return perm;
}

// https://github.com/RobTillaart/bitHelpers/blob/master/bitHelpers.cpp
// Reverses the bits of a given uint64_t
uint64_t bit_reverse(uint64_t value) {
    uint64_t x = value;
    x = (((x & 0xAAAAAAAAAAAAAAAA) >> 1)  | ((x & 0x5555555555555555) << 1));
    x = (((x & 0xCCCCCCCCCCCCCCCC) >> 2)  | ((x & 0x3333333333333333) << 2));
    x = (((x & 0xF0F0F0F0F0F0F0F0) >> 4)  | ((x & 0x0F0F0F0F0F0F0F0F) << 4));
    x = (((x & 0xFF00FF00FF00FF00) >> 8)  | ((x & 0x00FF00FF00FF00FF) << 8));
    x = (((x & 0xFFFF0000FFFF0000) >> 16) | ((x & 0x0000FFFF0000FFFF) << 16));
    x = (x >> 32) | (x << 32);
    return x;
}

// Note: We did not use this, but it is here for others to try
// Generate a bit-reversal permutation
std::vector<uint64_t> generate_bitreversal_identity(size_t n) {
    std::vector<uint64_t> perm = generate_identity(n);

    // How many bits do we need to represent our numbers?
    const int k = std::bit_width(n - 1);

    // Walk and reverse; if the reversal is outside of our window, store the identity
    for (size_t i = 0; i < n; ++i) {

        // Reverse the bits
        uint64_t rev = bit_reverse(i); // Apparently clang only -> ? __builtin_bitreverse64(i);

        // Shift down to our k-bit window
        uint64_t j = rev >> (64 - k);

        // In range - use it; outside? Identity.
        perm[i] = (j < n) ? j : i;
    }
    return perm;
}

// Does what it says on the tin
std::vector<uint64_t> generate_zeros(size_t n) {
    return std::vector<uint64_t>(n, 0);
}

// Helper to dump an integer span to stdout
void print_span(std::span<const uint64_t> span, uint32_t n) {
    std::cerr << "EERRR\n";
    std::cout << "i a[i]\n";
    size_t x = 0;
    for (const auto & elem : span) {
        std::cout << x++ << " " << elem << "\n";
        if (x == n) {
            return;
        }
    }
}

// Verifies that the given array is a valid permutation
bool verify_permutation(std::span<const uint64_t> perm) {
    bit_vector bitvec = bit_vector(perm.size(), 0);
    for (size_t i = 0; i < perm.size(); ++i) {
        bitvec[perm[i]] = 1;
    }
    for (size_t i = 0; i < perm.size(); ++i) {
        if (bitvec[i] != 1) {
            return false;
        }
    }
    return true;
}

// Verify that the permutation inversion is correct via different properties
void verify(std::span<const uint64_t> src, std::span<const uint64_t> dest) {
    const size_t n = src.size();
    // Check 1: Size
    assert(n == dest.size() && "Size is incorrect...");
    // Check 2: Valid permutations
    assert(verify_permutation(src) && "Src is not a valid permutation...");
    assert(verify_permutation(dest) && "Dest is not a valid permutation...");
    // Check 3: identity 
    for (size_t i = 0; i < n; ++i) {
        //if (i < 10) std::cerr << src[i] << " " << dest[i] << "\n";
        assert(dest[src[i]] == i && "Inversion error detected...");
    }
    //print_span(dest, 10);
    std::cerr << "Verified...\n";
}

// Helper: Walks a cycle and times it
// Does this for each position in the array; records the times in a vector
std::vector<double> time_cycle_read(std::span<const uint64_t> src) {
    std::vector<double> read_times;
    volatile std::uint64_t next_val;
    std::uint64_t n = src.size();
    std::uint64_t next;

    bit_vector bitvec = bit_vector(n, 0);
    for (std::uint64_t i = 0; i < n; ++i) {
        if (bitvec[i] == 0) {
            // Measure time
            auto start = std::chrono::high_resolution_clock::now();
            next_val = src[i];
            while (next_val != i) {
                next_val = src[next_val];
            }
            auto end = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            read_times.push_back(elapsed);

            // Update bitvector
            bitvec[i] = 1;
            next = src[i];
            while (next != i) {
                bitvec[next] = 1;
                next = src[next];
            }
        }
    }
    return read_times;   
}

// Helper: Inverts each cycle and times it
// Does this for each position in the array; records the times in a vector
std::vector<double> time_cycle_write(std::span<uint64_t> src) {
    std::vector<double> write_times;
    std::uint64_t leader, cur, prev, next;
    std::uint64_t n = src.size();
    bit_vector bitvec = bit_vector(n, 0);

    for (std::uint64_t i = 0; i < n; ++i) {
        if (bitvec[i] == 0) {
            // Measure time
            auto start = std::chrono::high_resolution_clock::now();
            leader = src[i];
            cur = src[leader];
            prev = leader;
            while (cur != leader) {
                next = src[cur];
                src[cur] = prev;
                prev = cur;
                cur = next;
            }
            src[leader] = prev;
            auto end = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            write_times.push_back(elapsed);

            // Update bitvector
            bitvec[i] = 1;
            next = src[i];
            while (next != i) {
                bitvec[next] = 1;
                next = src[next];
            }
        }
    }
    return write_times;
}

// Helper: Records the length of the cycle at position i
std::vector<std::uint64_t> calculate_cycle_lengths(std::span<const uint64_t> src) {
    std::vector<std::uint64_t> cycle_lengths;
    std::uint64_t n = src.size();
    std::uint64_t count;
    std::uint64_t next_val;
    bit_vector bitvec = bit_vector(n, 0);

    for (std::uint64_t i = 0; i < n; ++i) {
        if (bitvec[i] == 0) {
            // Measure cycle length
            count = 1;
            next_val = src[i];
            while (next_val != i) {
                next_val = src[next_val];
                count += 1;
            }
            cycle_lengths.push_back(count);

            // Update bitvector
            bitvec[i] = 1;
            next_val = src[i];
            while (next_val != i) {
                bitvec[next_val] = 1;
                next_val = src[next_val];
            }
        }
    }
    return cycle_lengths;   
}
