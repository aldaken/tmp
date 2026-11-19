# Makefile - builds Saksham's benchmarks (rows P15-P20, B11-B12)
#   make redist_yz        M1-M3 on CPU
#   make redist_yz_lib    M1-M4 on CPU, needs 2DECOMP&FFT (set DECOMP_DIR)
#   make redist_yz_gpu    M1-M3 on GPU
#
# DECOMP_DIR is where 2decomp-fft was installed (cmake --install), containing
# lib/ (libdecomp2d.a) and include/ (the .mod files). Check both names after installing.

MPICC  ?= mpicc
MPIF90 ?= mpif90
NVCC   ?= nvcc
CFLAGS ?= -O3 -std=c11
DECOMP_DIR ?= $(HOME)/opt/2decomp-fft
DECOMP_LIB ?= $(DECOMP_DIR)/lib/libdecomp2d.a
DECOMP_INC ?= $(DECOMP_DIR)/include

redist_yz: redist_yz.c
	$(MPICC) $(CFLAGS) -o $@ $< -lm

decomp_wrap.o: decomp_wrap.f90
	$(MPIF90) -O3 -I$(DECOMP_INC) -c $<

redist_yz_lib.o: redist_yz.c
	$(MPICC) $(CFLAGS) -DUSE_2DECOMP -c -o $@ $<

# link with the Fortran compiler so the Fortran runtime and MPI Fortran bindings come along
redist_yz_lib: redist_yz_lib.o decomp_wrap.o
	$(MPIF90) -o $@ $^ $(DECOMP_LIB) -lm

# nvcc compiles host code with the MPI include and link flags taken from the MPI wrapper
redist_yz_gpu: redist_yz_gpu.cu
	$(NVCC) -O3 -o $@ $< $(shell $(MPICC) --showme:compile) $(shell $(MPICC) --showme:link)

clean:
	rm -f redist_yz redist_yz_lib redist_yz_gpu *.o *.mod

.PHONY: clean
