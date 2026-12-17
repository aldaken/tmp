MPICC ?= mpicc
AR ?= ar
include ../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra
LIB_SOURCES = redist.c plan.c layout.c exchange.c
LIB_OBJECTS = redist.o plan.o layout.o exchange.o

.PHONY: all clean test

all: redist libredist.a

redist: bench.c $(LIB_SOURCES) redist.h redist_internal.h ../common.h
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' bench.c $(LIB_SOURCES) -o $@ -lm

$(LIB_OBJECTS): %.o: %.c redist.h redist_internal.h
	$(MPICC) $(CFLAGS) -c $< -o $@

libredist.a: $(LIB_OBJECTS)
	$(AR) rcs $@ $^

test_redist: test_all.c redist.h libredist.a
	$(MPICC) $(CFLAGS) test_all.c libredist.a -o $@

test: test_redist
	@for ranks in 1 2 4 8 16; do \
		mpirun --oversubscribe -np $$ranks ./test_redist || exit $$?; \
	done

clean:
	rm -f redist $(LIB_OBJECTS) libredist.a test_redist
