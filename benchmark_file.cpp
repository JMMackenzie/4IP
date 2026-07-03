#include "util.hpp"
#include "permute.hpp"
#include <span>
#include <bit>

using AlgoFunc = std::function<void(std::span<uint64_t> /* perm */, std::span<uint64_t> /* output */)>;

// Name + function pairs
struct Algorithm {
    std::string_view name;
    AlgoFunc func;
};

// The full set of algorithms
const std::vector<Algorithm> ALGORITHMS = {
    
    // in-space algorithms

    // just compute the sum of all elements in p into o[0]
    {"dumbsum",          [](auto p, auto o) { dumb_sum(p, o); }},
    // folklore direct inversion algorithm
    {"direct",           [](auto p, auto o) { direct(p, o); }},
    // two pass algorithm
    {"twopass",          [](auto p, auto o) { unrolled_twopass(p, o); }},
    // bucketing algorithm, bucket size = 2^21
    {"bucketing",        [](auto p, auto o) { bucketing(p, o, 21); }},
  
    // in-place algorithms ignore output
    // the standard minimum leader algorithm with no heuristics activated
    {"minleader",        [](auto p, auto o) { min_leader(p); }},
    // minimum leader with all three heuristics active
    {"minleader_heur",   [](auto p, auto o) { min_leader_heuristics(p); }},
    // adds an external bitvector of size n (bits) to the minleader heuristics algorithm
    {"minleader_bv_n",   [](auto p, auto o) { min_leader_external_bitvector_heuristics(p, p.size()); }},
    // same as above but the bitvector size is just sqrt(n) bits
    {"minleader_bv_sqrt_n",[](auto p, auto o) { 
        min_leader_external_bitvector_heuristics(p, static_cast<size_t>(std::sqrt(p.size()))); 
    }},

    // Offset Heuristics
    // this one uses n-extra bits and corresponds to the Minleader (Offset-Encoding)*
    // entries in the tables for the uniform permutations
    {"minleader_offset_n",   [](auto p, auto o) { min_leader_offset_heuristics(p, p.size()); }},
    // this one only uses the headroom to the next power of 2. That is, if our input size was
    // 60, this version would be allowed to use 61, 62, and 63 (the full width of the representation)
    // Please see the paper for more details
    {"minleader_offset_headroom",   [](auto p, auto o) { min_leader_offset_heuristics(p); }},

    // Boothroyd's delightful algorithm
    {"boothroyd",        [](auto p, auto o) { boothroyd(p); }},
    // This is the same as minimum leader with bitvector, but we just use the MSB of the
    // input integers as our flag. This limits us to 63-bit inputs.
    {"lead_bit",         [](auto p, auto o) { lead_bit(p); }},
    // Guspiel's algorithm; we found it to be slow in practice
    {"guspiel",          [](auto p, auto o) { gus_invert_permutation(p); }}
};

// Print the configuration string as well as the elapsed time
void print_stats(double elapsed, const std::string& config) {
    std::cerr << config << "," << elapsed << "," << elapsed * 0.001 << "," << elapsed * 0.000001 << "\n";
}

// Print the program usage
void print_usage(const char* prog_name) {
    std::cerr << "Usage: " << prog_name << " <input> [--32s | --64s] <algorithm>\n";
    std::cerr << "Available algorithms:\n";
    for (const auto& algo : ALGORITHMS) {
        std::cerr << "  - " << algo.name << "\n";
    }
}

int main(int argc, char **argv) {
    if (argc != 4) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    std::string_view filename = argv[1];
    std::string_view bit_flag = argv[2];
    std::string_view algo_name = argv[3];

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

    // Build the output string
    std::string config = std::string(filename) + ","
                       + std::to_string(ceil_log2_n) + ","
                       + std::to_string(perm_n) + ","
                       + std::string(algo_name);

    auto tick = get_time_usecs();
    it->second(perm, output);
    auto tock = get_time_usecs();
    
    print_stats(elapsed_usecs(tick, tock), config);
    std::cerr << "Done!\n";
    
    return 0;
}

