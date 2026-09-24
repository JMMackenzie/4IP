#include "util.hpp"
#include "permute.hpp"
#include <span>
#include <bit>
#include <string>
#include <string_view>
#include <functional>
#include <unordered_map>
#include <vector>
#include <iostream>
#include <cstdlib> // For std::atoi

using AlgoFunc = std::function<void(std::span<uint64_t> /* perm */, std::span<uint64_t> /* output */, uint32_t /* thread_count */)>;

struct Algorithm {
    std::string_view name;
    AlgoFunc func;
};

const std::vector<Algorithm> ALGORITHMS = {
    {"direct",               [](auto p, auto o, auto t) { direct_parallel(p, o, t); }},
    {"direct_histo",               [](auto p, auto o, auto t) { direct_parallel_cache_friendly(p, o, t); }},
    
    // In-place algorithms (ignore 'o' output span)
    
    // Min leader
    {"minleader",               [](auto p, auto o, auto t) { min_leader_parallel(p, t); }},

    // Min leader with offset encoding (and heuristics)
    {"minleader_offset",               [](auto p, auto o, auto t) { min_leader_offset_parallel(p, t); }},

    // Internal bitvector: internal_bitvector_parallel_striped_heuristics_pointers
    {"lead_bit", [](auto p, auto o, auto t) { lead_bit_parallel(p, t); }},

    // Truly in-place minimum leader. Similar to minleader but instead of storing cycles/pointer information it uses more time.
    {"minleader_inplace",               [](auto p, auto o, auto t) { min_leader_inplace_parallel(p, t); }},
   
    // Both landmarks algorithms
    // BV uses n-bits 
    {"landmark_lead_bit",     [](auto p, auto o, auto t) { landmark_lead_bit(p, t); }},
    {"landmark_bv",          [](auto p, auto o, auto t) { landmark_bitvec(p, t); }}

};

// Print the configuration string as well as the elapsed time
void print_stats(double elapsed, const std::string& config) {
    std::cerr << config << "," << elapsed << "," << elapsed * 0.001 << "," << elapsed * 0.000001 << "\n";
}

// Print the program usage
void print_usage(const char* prog_name) {
    std::cerr << "Usage: " << prog_name << " <input> [--32s | --64s] <algorithm> <threadcount>\n";
    std::cerr << "Available algorithms:\n";
    for (const auto& algo : ALGORITHMS) {
        std::cerr << "  - " << algo.name << "\n";
    }
}

int main(int argc, char **argv) {
    if (argc != 5) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    std::string_view filename = argv[1];
    std::string_view bit_flag = argv[2];
    std::string_view algo_name = argv[3];
    uint32_t thread_count = std::atoi(argv[4]);

    // Build a lookup map for constant-time matching
    std::unordered_map<std::string_view, AlgoFunc> algo_map;
    for (const auto& a : ALGORITHMS) {
        algo_map[a.name] = a.func;
    }

    // Try to match the algorithm and bail out if we can't find it
    auto it = algo_map.find(algo_name);
    if (it == algo_map.end()) {
        std::cerr << "Error: Unknown algorithm '" << algo_name << "'\n";
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    // Get the input configured
    bool read_32s = false;
    if (bit_flag == "--32s") {
        std::cerr << "Treating input file as u32s...\n";
        read_32s = true;
    } else if (bit_flag == "--64s") {
        std::cerr << "Treating input file as u64s...\n";
    } else {
        std::cerr << "Error: bit flag must be --32s or --64s\n";
        std::cerr << "https://youtu.be/nYAMDhVT50I\n";
        return EXIT_FAILURE;
    }
  
    // Read the permutation
    std::ifstream permfile(filename.data(), std::ios::binary);
    std::vector<uint64_t> perm = read_permutation(permfile, read_32s); 
    size_t perm_n = perm.size();
    size_t ceil_log2_n = std::bit_width(perm_n);

    std::cerr << "Size of permutation n = " << perm_n << "\n";
    std::cerr << "Ceiling of log2(n) = " << ceil_log2_n << "\n";
    
    std::vector<uint64_t> output = generate_zeros(perm_n);
    
    std::cerr << "Done... Running Algorithms...\n";
    std::cerr << "Running benchmark...\n";

    // Build the output configuration string
    std::string config = std::string(filename) + ","
                       + std::to_string(ceil_log2_n) + ","
                       + std::to_string(perm_n) + ","
                       + std::string(algo_name) + ","
                       + std::to_string(thread_count);

    output = perm;

    // Execute via Dispatch Table
    auto tick = get_time_usecs();
    it->second(perm, output, thread_count);
    auto tock = get_time_usecs();

    std::cerr << "Verifying...\n";
    verify(output, perm);
 
    double took = elapsed_usecs(tick, tock);
    print_stats(took, config);

    std::cerr << "Done!\n";
    
    return EXIT_SUCCESS;
}
