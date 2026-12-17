MPICC ?= mpicc
AR ?= ar
include ../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra

.PHONY: all clean test

all: redist libredist.a

redist: bench.c redist.c redist.h ../common.h
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' bench.c redist.c -o $@ -lm

redist.o: redist.c redist.h
	$(MPICC) $(CFLAGS) -c redist.c -o $@

libredist.a: redist.o
	$(AR) rcs $@ $^

test_redist: test_all.c redist.h libredist.a
	$(MPICC) $(CFLAGS) test_all.c libredist.a -o $@

test: test_redist
	@for ranks in 1 2 4 8 16; do \
		mpirun --oversubscribe -np $$ranks ./test_redist || exit $$?; \
	done

clean:
	rm -f redist redist.o libredist.a test_redist
