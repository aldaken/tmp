# T9: our own 3D FFT (fft3d). Compiles the engine's sources (Source/) into the program, with the team's
# flags, sequential oneMKL for the local FFTs, and the M4 stub (T9 uses M1-M3 only).
#   source tools/env.sh && make -C Personal/vatsal/t9_fft
#   (locally without oneAPI: DPHPC_COMPILER=gcc make -C Personal/vatsal/t9_fft)
MPICC ?= mpicc
include ../../../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra
SOURCE = ../../../Source
ENGINE = $(addprefix $(SOURCE)/,redist.c plan.c layout.c exchange.c shm.c m4_stub.c)
HEADERS = boxplan.h $(wildcard $(SOURCE)/*.h) ../../../common.h ../../../flags.mk

.PHONY: all clean test

all: fft3d

fft3d: fft3d.c $(ENGINE) $(HEADERS)
	$(MPICC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' fft3d.c $(ENGINE) \
	    -o $@ $(MKL_LIBS) -lm

# Test build with one deliberately wrong output value: test.sh checks that it is reported as wrong.
fft3d_broken: fft3d.c $(ENGINE) $(HEADERS)
	$(MPICC) $(CFLAGS) -D_POSIX_C_SOURCE=200809L -DT9_BREAK -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' fft3d.c $(ENGINE) \
	    -o $@ $(MKL_LIBS) -lm

# Correctness matrix on small shapes (test.sh): every decomposition, grid, method and I/O mode.
test: fft3d fft3d_broken
	./test.sh

clean:
	rm -f fft3d fft3d_broken
