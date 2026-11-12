CC ?= mpicc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra
LDFLAGS ?= -lm

TARGETS = s01_slab_z_to_y s02_slab_z_to_y s03_slab_z_to_y s04_slab_z_to_y transpose_simple

all: $(TARGETS)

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

run_s01: s01_slab_z_to_y
	mpirun -np 16 ./s01_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_s02: s02_slab_z_to_y
	mpirun -np 16 ./s02_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_s03: s03_slab_z_to_y
	mpirun -np 16 ./s03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

run_s04: s04_slab_z_to_y
	mpirun -np 16 ./s04_slab_z_to_y -N 256 -iter 30 -warmup 10 -check

clean:
	rm -f $(TARGETS) *.o

.PHONY: all clean run_s01 run_s02 run_s03 run_s04
