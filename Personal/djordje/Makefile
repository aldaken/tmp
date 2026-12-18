MPICC  = mpicc
CFLAGS =-O3 -std=c99 -Wall -Wextra
LDLIBS =-lm

TARGETS = p11_pencil_y_to_z_m1 p13_pencil_y_to_z_m2 \
          b07_block_to_slab_m1 b09_block_to_slab_m2

all: $(TARGETS)

p11_pencil_y_to_z_m1: p11_pencil_y_to_z_m1.c pencil_y_to_z.h ../../common.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

p13_pencil_y_to_z_m2: p13_pencil_y_to_z_m2.c pencil_y_to_z.h ../../common.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

b07_block_to_slab_m1: b07_block_to_slab_m1.c block_to_slab.h ../../common.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

b09_block_to_slab_m2: b09_block_to_slab_m2.c block_to_slab.h ../../common.h
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

# correctness check only; timing runs go through jobs/submit.sh
test: p11_pencil_y_to_z_m1 p13_pencil_y_to_z_m2
	mpirun --oversubscribe -np 4 \
	    ./p11_pencil_y_to_z_m1 -N 8 --iters 5 --warmup 2 -check -v
	mpirun --oversubscribe -np 4 \
	    ./p13_pencil_y_to_z_m2 -N 8 --iters 5 --warmup 2 -check -v

clean:
	rm -f $(TARGETS)

.PHONY: all test clean