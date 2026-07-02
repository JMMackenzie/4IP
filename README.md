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

## Credits
`atomic_bitvector.hpp` and `iterator_tpl.h` are from the [ekg's atomicbitvector library](https://github.com/ekg/atomicbitvector)
which is in turn based on [facebook folly](https://github.com/facebook/folly).
