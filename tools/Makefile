all:
	g++ -O3 sa_dump.cpp -o sa_dump -ldivsufsort -ldivsufsort64
	g++ -O3 -fopenmp sa_dump_par.cpp -o sa_dump_par -DLIBSAIS_OPENMP -lsais

clean:
	rm sa_dump sa_dump_par
