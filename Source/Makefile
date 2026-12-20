MPICC ?= mpicc
AR ?= ar
include ../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra
CXXFLAGS = $(OPTFLAGS) -std=c++17 -Wall -Wextra -DOMPI_SKIP_MPICXX
LIB_SOURCES = redist.c plan.c layout.c exchange.c shm.c
LIB_OBJECTS = redist.o plan.o layout.o exchange.o shm.o

# M4 (m4.h): with heFFTe, COSTA and 2DECOMP&FFT when tools/env.sh found them (tools/install.sh),
# otherwise a stub whose M4 methods fail with a message. Programs using libredist.a link with
# $(LINK) and $(M4_LIBS), as below.
# 2DECOMP without its MKL line (DECOMP_LIBS): M4 uses only its transposes, and heFFTe's MKL (ILP64)
# must be the only MKL interface in the program (see flags.mk).
ifneq ($(and $(DPHPC_HEFFTE),$(DPHPC_COSTA),$(DPHPC_2DECOMP)),)
  M4_OBJECTS = m4.o m4_decomp.o
  M4_LIBS    = $(HEFFTE_LIBS) $(COSTA_LIBS) $(DPHPC_2DECOMP)/lib/libdecomp2d.a \
               $(shell $(MPIFC) --showme:link 2>/dev/null) -L$(GFORTRAN_LIBDIR) -lgfortran
  LINK       = $(MPICXX)
else
  M4_OBJECTS = m4_stub.o
  M4_LIBS    =
  LINK       = $(MPICC)
endif

.PHONY: all clean test

all: redist libredist.a

bench.o: bench.c redist.h ../common.h
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' -c $< -o $@

redist: bench.o $(LIB_OBJECTS) $(M4_OBJECTS)
	$(LINK) $(CFLAGS) $^ -o $@ $(M4_LIBS) -lm

$(LIB_OBJECTS): %.o: %.c redist.h redist_internal.h m4.h
	$(MPICC) $(CFLAGS) -c $< -o $@

m4_stub.o: m4_stub.c m4.h
	$(MPICC) $(CFLAGS) -c $< -o $@

m4.o: m4.cpp m4.h
	$(MPICXX) $(CXXFLAGS) $(HEFFTE_CFLAGS) $(subst -I,-isystem ,$(COSTA_CFLAGS)) -c $< -o $@

m4_decomp.o: m4_decomp.f90
	$(MPIFC) $(FFLAGS) $(DECOMP_FFLAGS) -c $< -o $@

libredist.a: $(LIB_OBJECTS) $(M4_OBJECTS)
	$(AR) rcs $@ $^

test_redist: test_all.c redist.h libredist.a
	$(MPICC) $(CFLAGS) -c test_all.c -o test_all.o
	$(LINK) $(CFLAGS) test_all.o libredist.a -o $@ $(M4_LIBS) -lm

test: test_redist
	@for ranks in 1 2 4 8 16; do \
		mpirun --oversubscribe -np $$ranks ./test_redist || exit $$?; \
	done

clean:
	rm -f redist bench.o test_all.o $(LIB_OBJECTS) m4.o m4_decomp.o m4_stub.o *.mod libredist.a test_redist
