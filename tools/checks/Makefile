# Check programs for the libraries, built and run by `tools/install.sh check`.
# They also test the library variables of flags.mk. OUT is the folder for the binaries.
include ../../flags.mk
OUT ?= .

all: $(OUT)/check_heffte $(OUT)/check_costa $(OUT)/check_2decomp $(OUT)/check_cdft

$(OUT)/check_heffte: check_heffte.cpp
	$(MPICXX) $(OPTFLAGS) $(HEFFTE_CFLAGS) $< -o $@ $(HEFFTE_LIBS)

$(OUT)/check_costa: check_costa.cpp
	$(MPICXX) $(OPTFLAGS) $(COSTA_CFLAGS) $< -o $@ $(COSTA_LIBS)

$(OUT)/check_2decomp: check_2decomp.f90
	$(MPIFC) $(FFLAGS) $(DECOMP_FFLAGS) -J$(OUT) -c $< -o $(OUT)/check_2decomp.o
	$(MPICC) $(OUT)/check_2decomp.o -o $@ $(DECOMP_LIBS)

$(OUT)/check_cdft: check_cdft.c
	$(MPICC) $(OPTFLAGS) $< -o $@ $(CDFT_LIBS)

.PHONY: all
