# Build flags follow Personal/leo/Makefile.
MPICC  ?= mpicc
CFLAGS ?= -O3 -march=native -std=c11 -Wall -Wextra

NVCC ?= nvcc
# sm_61 (1080 Ti), sm_75 (2080 Ti), sm_86 PTX (JIT-compiled for newer cards)
GPU_ARCH ?= -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 \
            -gencode arch=compute_86,code=sm_86 -gencode arch=compute_86,code=compute_86

all: bin/redist bin/redist_gpu
cpu: bin/redist
gpu: bin/redist_gpu

bin:
	mkdir -p $@

bin/redist: src/redist.c | bin
	$(MPICC) $(CFLAGS) $< -o $@ -lm

# nvcc does not add MPI flags itself: take them from mpicxx
bin/redist_gpu: src/redist_gpu.cu | bin
	$(NVCC) -O3 $(GPU_ARCH) $(shell mpicxx --showme:compile) $< -o $@ $(shell mpicxx --showme:link) -lcudart -lm

clean:
	rm -rf bin

.PHONY: all cpu gpu clean
