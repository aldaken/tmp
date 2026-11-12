CC      ?= mpicc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra
LDFLAGS ?= -lm

NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -std=c++11 -Xcompiler -Wall
MPI_LIBS  ?= -lmpi

TARGETS     = s01_slab_z_to_y s02_slab_z_to_y s03_slab_z_to_y s04_slab_z_to_y transpose_simple
GPU_TARGETS = g01_slab_z_to_y g02_slab_z_to_y g03_slab_z_to_y g04_slab_z_to_y

all: $(TARGETS) $(GPU_TARGETS)

s01_slab_z_to_y: s01_slab_z_to_y.c common.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

s02_slab_z_to_y: s02_slab_z_to_y.c common.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

s03_slab_z_to_y: s03_slab_z_to_y.c common.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

s04_slab_z_to_y: s04_slab_z_to_y.c common.h
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

transpose_simple: transpose_simple.c
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

g01_slab_z_to_y: g01_slab_z_to_y.cu common_gpu.cuh common.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(MPI_LIBS)

g02_slab_z_to_y: g02_slab_z_to_y.cu common_gpu.cuh common.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(MPI_LIBS)

g03_slab_z_to_y: g03_slab_z_to_y.cu common_gpu.cuh common.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(MPI_LIBS)

g04_slab_z_to_y: g04_slab_z_to_y.cu common_gpu.cuh common.h
	$(NVCC) $(NVCCFLAGS) $< -o $@ $(MPI_LIBS)

run_s01: s01_slab_z_to_y
	mpirun -np 16 ./s01_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_s02: s02_slab_z_to_y
	mpirun -np 16 ./s02_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_s03: s03_slab_z_to_y
	mpirun -np 16 ./s03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_s04: s04_slab_z_to_y
	mpirun -np 16 ./s04_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_g01: g01_slab_z_to_y
	mpirun -np 4 ./g01_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_g02: g02_slab_z_to_y
	mpirun -np 4 ./g02_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_g03: g03_slab_z_to_y
	mpirun -np 4 ./g03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_g04: g04_slab_z_to_y
	mpirun -np 4 ./g04_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

clean:
	rm -f $(TARGETS) $(GPU_TARGETS) *.o

.PHONY: all clean run_s01 run_s02 run_s03 run_s04 run_g01 run_g02 run_g03 run_g04
