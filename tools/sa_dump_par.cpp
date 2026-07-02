#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <libsais.h>
#include <libsais64.h>

// Given a filename and a pre-computed suffix array, dump the sa to the file.
// size_bytes is the total size of the suffix array in bytes, allowing us to dump
// either an i32 or an i64 SA without worrying about the types
void write_sa_to_disk(const std::string& filename, const void* sa, size_t size_bytes) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Could not open output file.");
    }
    out.write(reinterpret_cast<const char*>(sa), size_bytes);
    std::cout << "Successfully wrote " << size_bytes << " bytes to " << filename << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input_file> <output_sa_file>" << std::endl;
        std::cerr << "Note: Output file will be given a .32.sa or a .64.sa suffix.\n";
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];

    // 1. Read input file into memory and compute the size
    std::ifstream in(input_path, std::ios::binary | std::ios::ate);
    std::streamsize size = in.tellg();
    in.seekg(0, std::ios::beg);

    // Read the data as bytes and then interpret as a block of chars
    std::vector<uint8_t> data(size);
    if (!in.read(reinterpret_cast<char*>(data.data()), size)) {
        std::cerr << "Error reading file." << std::endl;
        return 1;
    }

    std::cout << "Input size: " << size << " bytes. Computing Suffix Array..." << std::endl;

    // 2. Determine bit-width and compute
    if (size >= 2147483647LL) {
        std::cout << "Using 64-bit Suffix Array (int64_t)" << std::endl;
        std::vector<int64_t> SA(size);
        if (libsais64_omp(data.data(), SA.data(), size, 0, NULL, 0) >= 0) {
            write_sa_to_disk(output_path + ".64.sa", SA.data(), SA.size() * sizeof(int64_t));
        } else {
            std::cerr << "Suffix Array construction failed." << std::endl;
            return 1;
        }
    } else {
        std::cout << "Using 32-bit Suffix Array (int32_t)" << std::endl;
        std::vector<int32_t> SA(size);

        if (libsais_omp(data.data(), SA.data(), (int32_t)size, 0, NULL, 0) >= 0) {
            write_sa_to_disk(output_path + ".32.sa", SA.data(), SA.size() * sizeof(int32_t));
        } else {
            std::cerr << "Suffix Array construction failed." << std::endl;
            return 1;
        }
    }

    return 0;
}
