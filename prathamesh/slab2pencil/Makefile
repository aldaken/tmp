MPICC ?= mpicc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra
LDLIBS = -lm

slab2pencil: slab2pencil.c
	$(MPICC) $(CFLAGS) -o $@ $< $(LDLIBS)

# Local check: square grids (P=4, 16), a non-square grid (P=8 as 2x4), and the
# grouped rank mapping. Exits non-zero if any method gives wrong data.
test: slab2pencil
	mpirun --oversubscribe -np 4  ./slab2pencil -n 16,64 -s 10 -w 2 > test_P4.csv
	mpirun --oversubscribe -np 16 ./slab2pencil -n 16,64 -s 10 -w 2 > test_P16.csv
	mpirun --oversubscribe -np 8  ./slab2pencil -n 16,64 -p 2 -s 10 -w 2 > test_P8.csv
	mpirun --oversubscribe -np 16 ./slab2pencil -n 64 -r grouped -s 10 -w 2 > test_P16_grouped.csv
	@echo "all methods verified"; cat test_P16.csv

clean:
	rm -f slab2pencil test_*.csv

.PHONY: test clean
