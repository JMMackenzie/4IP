#include "util.hpp"
#include "permute.hpp"
#include <span>
#include <iostream>
#include <fstream>

std::vector<uint64_t> get_perm(std::string_view permtype, size_t perm_n, size_t seed = 42){
    if (permtype == "identity") {
        return generate_identity(perm_n);
    } else if (permtype == "uniform") {
        return generate_uniform_permutation(perm_n, seed);
    } else if (permtype == "bitrev") {
        return generate_bitreversal_identity(perm_n);
    } else {
        std::cerr << "Unknown type. Sorry... Try one of [identity, uniform, bitrev]\n";
        exit(1);
    }
}

int main(int argc, char **argv){

    if(argc != 6){
        std::cerr << "Usage: " << argv[0] << " <perm min size (power of two)> <perm max size (power of two)> <seed> <permtype> <outfile>\n";
        std::cerr << "Available permutation types: identity, uniform, bitrev\n";
        std::cerr << "For example, running with `10 15 123 uniform myperm` will generate uniform permutations (with a PRNG seed of 123) of size 2^10, 2^11, ..., 2^15 and output them to myperm.123.10.u64 and so on.\n";
        exit(1);
    }

    // Params
    size_t min_pow = static_cast<size_t>(std::stoull(argv[1]));
    size_t max_pow = static_cast<size_t>(std::stoull(argv[2]));
    size_t seed = static_cast<size_t>(std::stoull(argv[3]));
    std::string_view permtype = argv[4];
    std::string_view outfile = argv[5];

    // Sanity check
    if (max_pow < min_pow) {
        std::cerr << "max_pow should be >= min_pow...\n";
        exit(1);
    }

    std::cerr << "Running generator...\n";
    // Run the benchmark for all n from 2^min_pow to 2^max_pow
    size_t cur_pow = min_pow;
    while (cur_pow <= max_pow) {
        size_t current_n = 1UL << cur_pow;
        auto perm = get_perm(permtype, current_n, seed);

        std::string fname(std::string(outfile) + "." + std::to_string(seed) + "." + std::to_string(cur_pow) + ".u64");
        std::ofstream out(fname, std::ios::out | std::ios::binary);
        out.write(reinterpret_cast<char *>(perm.data()), perm.size() * sizeof(uint64_t));
        cur_pow++;
        std::cerr << "2^k with k = " << cur_pow << " done, continuing...\n";
    }
    std::cerr << "Done!\n";

}
