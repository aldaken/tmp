MPICC ?= mpicc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra

pingpong: pingpong.c
	$(MPICC) $(CFLAGS) -o $@ $<

test: pingpong
	mkdir -p test_raw
	mpirun --oversubscribe -np 2 ./pingpong -M 4194304 -s 10 -w 2 -r test_raw/test_1pair.csv > test_1pair.csv
	mpirun --oversubscribe -np 4 ./pingpong -M 4194304 -s 10 -w 2 -r test_raw/test_2pairs.csv > test_2pairs.csv
	python3 fit.py test_1pair.csv test_2pairs.csv --raw-dir test_raw --plot test.png

clean:
	rm -rf pingpong test_*.csv test.png test_raw

.PHONY: test clean
