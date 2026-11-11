MPICC ?= mpicc
CFLAGS ?= -O3 -march=native -std=c11 -Wall -Wextra

redist: redist.c
	$(MPICC) $(CFLAGS) $< -o $@ -lm

clean:
	rm -f redist

.PHONY: clean
