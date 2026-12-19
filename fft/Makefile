# Library FFT drivers (T4), run in T11, and the single-rank oneMKL baseline (T5). Build on the cluster after `source tools/env.sh`:
#   make -C fft            all drivers (the libraries come from tools/install.sh)
include ../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra
CXXFLAGS = $(OPTFLAGS) -std=c++17 -Wall -Wextra -DOMPI_SKIP_MPICXX   # skip Open MPI's old C++ bindings
DEFS = -DDPHP_BUILD_INFO='"$(BUILD_INFO)"'

all: heffte_fft decomp_fft cdft_fft mkl_fft

fft_bench.o: fft_bench.c fft_bench.h ../common.h
	$(MPICC) $(CFLAGS) $(DEFS) -c $< -o $@

heffte_fft: heffte_fft.cpp fft_bench.o fft_bench.h ../common.h
	$(MPICXX) $(CXXFLAGS) $(DEFS) $(HEFFTE_CFLAGS) $< fft_bench.o -o $@ $(HEFFTE_LIBS)

# 2DECOMP: Fortran wrapper with gfortran, linked with icx (see flags.mk)
decomp_fft_wrap.o: decomp_fft_wrap.f90
	$(MPIFC) $(FFLAGS) $(DECOMP_FFLAGS) -c $< -o $@

decomp_fft: decomp_fft.c decomp_fft_wrap.o fft_bench.o fft_bench.h ../common.h
	$(MPICC) $(CFLAGS) $(DEFS) $< decomp_fft_wrap.o fft_bench.o -o $@ $(DECOMP_LIBS)

cdft_fft: cdft_fft.c fft_bench.o fft_bench.h ../common.h
	$(MPICC) $(CFLAGS) $(DEFS) $< fft_bench.o -o $@ $(CDFT_LIBS)

# single-rank baseline (T5): threaded oneMKL
mkl_fft: mkl_fft.c fft_bench.o fft_bench.h ../common.h
	$(MPICC) $(CFLAGS) $(DEFS) $< fft_bench.o -o $@ $(MKL_PAR_LIBS)

clean:
	rm -f *.o *.mod *.smod heffte_fft decomp_fft cdft_fft mkl_fft

.PHONY: all clean
