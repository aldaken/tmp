MPICC ?= mpicc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

pingpong: pingpong.c
	$(MPICC) $(CFLAGS) -o $@ $<

test: pingpong
	mpirun --oversubscribe -np 2 ./pingpong -M 4194304 -s 10 -w 2 > test_1pair.csv
	mpirun --oversubscribe -np 4 ./pingpong -M 4194304 -s 10 -w 2 > test_2pairs.csv
	python3 fit.py test_1pair.csv test_2pairs.csv --plot test.png

clean:
	rm -f pingpong test_*.csv test.png

.PHONY: test clean
