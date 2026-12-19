# T12 replication benchmark. Compiles the engine's sources (Source/) into the program, with the team's
# flags and the M4 stub: T12 measures M1-M3 only, so it does not need the libraries behind M4.
#   source tools/env.sh && make -C Personal/saksham/t12_replication
#   (locally without oneAPI: DPHPC_COMPILER=gcc make -C Personal/saksham/t12_replication)
MPICC ?= mpicc
include ../../../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra
SOURCE = ../../../Source
ENGINE = $(addprefix $(SOURCE)/,redist.c plan.c layout.c exchange.c m4_stub.c)

.PHONY: all clean test

all: replicate

replicate: replicate.c $(ENGINE) $(wildcard $(SOURCE)/*.h) ../../../common.h ../../../flags.mk
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' replicate.c $(ENGINE) -o $@ -lm

# Local correctness check of every case and method at P = 2, 4, 8 (no socket check, few runs).
test: replicate
	@for P in 2 4 8; do for c in slab_zy slab_zx pencil_xy ypencil_zpencil block_xpencil block_zslab slab_xpencil; do \
	  for m in alltoallv p2p alltoallw; do \
	    mpirun -np $$P ./replicate --case $$c --method $$m -N 24 --warmup 1 --iters 2 --rot-k 1 \
	      --no-socket-check > /tmp/t12_test.out 2>&1 \
	      && n=$$(grep -c ',yes,' /tmp/t12_test.out) && [ "$$n" = 6 ] \
	      && echo "ok   P=$$P $$c $$m" || { echo "FAIL P=$$P $$c $$m"; cat /tmp/t12_test.out; exit 1; }; \
	  done; done; done

clean:
	rm -f replicate
