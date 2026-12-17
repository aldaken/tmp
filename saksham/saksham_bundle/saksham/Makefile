# Makefile - builds Saksham's benchmarks (rows P15-P20, B11-B12) into bin/
#   make            bin/redist_yz (CPU, M1-M3) and bin/redist_yz_gpu (GPU, M1-M3)
#   make lib        bin/redist_yz_lib (CPU, M1-M4), needs 2DECOMP&FFT installed in DECOMP_DIR
#   make costa      bin/redist_yz_costa (CPU, M1-M3 + COSTA), needs COSTA installed in COSTA_DIR
#   make clean
#
# DECOMP_DIR is where 2decomp-fft was installed (cmake --install), containing lib/ (libdecomp2d.a)
# and include/ (the .mod files). Check both names after installing.

MPICC  ?= mpicc
MPIF90 ?= mpif90
NVCC   ?= nvcc
CFLAGS ?= -O3 -march=native -std=c11
DECOMP_DIR ?= $(HOME)/opt/2decomp-fft
DECOMP_LIB ?= $(DECOMP_DIR)/lib/libdecomp2d.a
DECOMP_INC ?= $(DECOMP_DIR)/include
MPICXX ?= mpicxx
COSTA_DIR ?= $(HOME)/opt/costa

all: bin/redist_yz bin/redist_yz_gpu bin/copy_bw

lib: bin/redist_yz_lib

costa: bin/redist_yz_costa

bin build:
	mkdir -p $@

bin/redist_yz: src/redist_yz.c | bin
	$(MPICC) $(CFLAGS) -o $@ $< -lm

# memory copy rate per rank (hardware reference for the copy-count model)
bin/copy_bw: src/copy_bw.c | bin
	$(MPICC) $(CFLAGS) -o $@ $<

build/decomp_wrap.o: src/decomp_wrap.f90 | build
	$(MPIF90) -O3 -I$(DECOMP_INC) -Jbuild -c -o $@ $<

build/redist_yz_lib.o: src/redist_yz.c | build
	$(MPICC) $(CFLAGS) -DUSE_2DECOMP -c -o $@ $<

# link with the Fortran compiler so the Fortran runtime and MPI Fortran bindings come along
bin/redist_yz_lib: build/redist_yz_lib.o build/decomp_wrap.o | bin
	$(MPIF90) -o $@ $^ $(DECOMP_LIB) -lm

# COSTA is C++ (and uses OpenMP): compile the wrapper with mpicxx and link with it
build/redist_yz_costa.o: src/redist_yz.c | build
	$(MPICC) $(CFLAGS) -DUSE_COSTA -c -o $@ $<

build/costa_wrap.o: src/costa_wrap.cpp | build
	$(MPICXX) -O3 -std=c++17 -fopenmp -I$(COSTA_DIR)/include -c -o $@ $<

bin/redist_yz_costa: build/redist_yz_costa.o build/costa_wrap.o | bin
	$(MPICXX) -fopenmp -o $@ $^ $(COSTA_DIR)/lib/libcosta.a -lm

# nvcc compiles the host code with the include and link flags of the (Open MPI) wrapper
bin/redist_yz_gpu: src/redist_yz_gpu.cu | bin
	$(NVCC) -O3 -o $@ $< $(shell $(MPICC) --showme:compile) $(shell $(MPICC) --showme:link)

clean:
	rm -rf bin build

.PHONY: all lib costa clean
