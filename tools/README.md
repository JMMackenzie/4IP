# (Data) Tools

`sa_dump`
-------
Builds a suffix array from a file.

Requires the `libdivsufsort-dev` library to be installed.

`sa_dump_par`
-------
Builds a suffix array from a file using all the threads possible.
Limit the threads via: `OMP_NUM_THREADS=8 ./sa_dump_par ...`

Requires libsais to be installed. See the [libsais github](https://github.com/IlyaGrebnov/libsais)
for instructions.

## Building
After the libraries are installed, just run `make`

## Usage example
The following example uses the [enwik9 data.](https://mattmahoney.net/dc/textdata.html)
```
$ md5sum /path/to/enwik9 
e206c3450ac99950df65bf70ef61a12d /path/to/enwik9 

$ ./sa_dump_par /path/to/enwik9 enwik9
# outputs enwik9.32.sa

$ od -tu4 enwik9.32.sa | head
0000000   73525844   73525845   73525846   73525847
0000020   30515157  294856344  177245361  177108819
...

$ md5sum enwik9.32.sa
ba4be3629b4c6887a1f5addfd0e34c90 enwik9.32.sa
```

Note that for a larger suffix array (requiring 64-bit integers), the program would automatically
switch and the file would be named with a `.64.sa` extension. All integers are unsigned.
