MPICC  = mpicc
CFLAGS =-O3 -std=c99 -Wall -Wextra
LDLIBS =-lm

TARGETS = p11_pencil_y_to_z_m1 p13_pencil_y_to_z_m2

all: $(TARGETS)

p11_pencil_y_to_z_m1: p11_pencil_y_to_z_m1.c common.h pencil_y_to_z.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

p13_pencil_y_to_z_m2: p13_pencil_y_to_z_m2.c common.h pencil_y_to_z.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

b07_block_to_slab_m1: b07_block_to_slab_m1.c common.h block_to_slab.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

b09_block_to_slab_m2: b09_block_to_slab_m2.c common.h block_to_slab.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

# quick local sanity check: 2×2 grid on N=8, 5 iterations
test: p11_pencil_y_to_z_m1 p13_pencil_y_to_z_m2
	mpirun --oversubscribe -np 4 \
	    ./p11_pencil_y_to_z_m1 -N 8 -iter 5 -warmup 2 -check -v
	mpirun --oversubscribe -np 4 \
	    ./p13_pencil_y_to_z_m2 -N 8 -iter 5 -warmup 2 -check -v

clean:
	rm -f $(TARGETS) b07_block_to_slab_m1 b09_block_to_slab_m2

.PHONY: all test clean