all: benchfile benchfilepar genperms

benchfile:
	g++ -std=c++20 -march=native -O3 benchmark_file.cpp -o bench_file -I ~/include -L ~/lib -lsdsl -Wno-deprecated-declarations

benchfilepar:
	g++ -std=c++20 -march=native -O3 benchmark_file_parallel.cpp -o bench_file_par -I ~/include -L ~/lib -lsdsl -ltbb -Wno-deprecated-declarations 

genperms:
	g++ -std=c++20 -march=native -O3 gen_perms.cpp -o gen_perms -I ~/include -L ~/lib -lsdsl -Wno-deprecated-declarations

clean:
	rm bench_file bench_file_par gen_perms

