# Compiler and optimization flags: the team's flags.mk (source tools/env.sh before running make).
include ../../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra

NVCC ?= nvcc
# sm_61 (1080 Ti), sm_75 (2080 Ti), sm_86 PTX (JIT-compiled for newer cards)
GPU_ARCH ?= -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86

redist: redist.c ../../common.h
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' $< -o $@ -lm

# GPU version: the MPI include/link flags come from mpicxx (nvcc does not add them itself)
redist_gpu: redist_gpu.cu ../../common.h
	$(NVCC) -O3 $(GPU_ARCH) $(shell mpicxx --showme:compile) $< -o $@ $(shell mpicxx --showme:link) -lcudart -lm

clean:
	rm -f redist redist_gpu

.PHONY: clean
