# 4IP: Inverting Permutations - In Place, In Parallel, In Practice

## Requirements
We assume that the succinct data structures library (sdsl) is installed as a system-wide library. Please see:
 - https://github.com/xxsds/sdsl-lite (install this version)
 - https://github.com/simongog/sdsl-lite

## Build
Use the simple Makefiles to build the code. You might like to add or modify the flags.

## Tool: `gen_perms`
This tool generates random permutations and writes them to file.
Since our experimental methodology relies on reading a permutation from disk into main memory and then inverting it,
we generated and wrote all permutations to disk ahead of time. You may wish to just build/write one permutation and
test various algorithms on it.

## Testing the Algorithms: `bench_file` and `bench_file_par`
These tools run the actual alorithms. The descriptions match the paper and are self explanatory.

## Example
(1) Generate the permutation
```
$ ./gen_perms 22 22 123 uniform test
Running generator...
2^k with k = 23 done, continuing...
Done!

$ ls test.*
test.123.22.u64
```

(2) Invert it with a few different algorithms
```
$ ./bench_file test.123.22.u64 --64s direct
Treating input file as u64s...
Read 4194304 values. Sum = 8796090925056 with expected sum = 8796090925056
Size of permutation n = 4194304
Ceiling of log2(n) = 23
Done... Running Algorithms...
test.123.22.u64,23,4194304,direct,10568,10.568,0.010568
Done!

$ ./bench_file test.123.22.u64 --64s minleader
Treating input file as u64s...
Read 4194304 values. Sum = 8796090925056 with expected sum = 8796090925056
Size of permutation n = 4194304
Ceiling of log2(n) = 23
Done... Running Algorithms...
test.123.22.u64,23,4194304,minleader,1.42509e+06,1425.09,1.42509
Done!

$ ./bench_file_par test.123.22.u64 --64s direct 16
Treating input file as u64s...
Read 4194304 values. Sum = 8796090925056 with expected sum = 8796090925056
Size of permutation n = 4194304
Ceiling of log2(n) = 23
Done... Running Algorithms...
Running benchmark...
Verifying...
Verified...
test.123.22.u64,23,4194304,direct,16,3747,3.747,0.003747
Done!
```

## Credits
`atomic_bitvector.hpp` and `iterator_tpl.h` are from the [ekg's atomicbitvector library](https://github.com/ekg/atomicbitvector)
which is in turn based on [facebook folly](https://github.com/facebook/folly).


