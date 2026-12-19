# The team's compiler settings (T1). Every Makefile includes this file, so every program is built the
# same way, and the flags never change between experiments. The report lists them exactly as here.
#
#   include ../flags.mk                       (path relative to the Makefile)
#   $(MPICC) $(OPTFLAGS) <own flags> -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' ...
#
# Source tools/env.sh first: it puts the compiler in PATH and makes mpicc call icx.
# DPHPC_COMPILER=gcc (set by tools/env.sh) switches to the gcc fallback.
#
# What it defines:
#   MPICC, MPICXX   the cluster's Open MPI wrappers (they call icx/icpx because of tools/env.sh)
#   OPTFLAGS        the optimization flags, for C and C++. A Makefile adds only flags that do not
#                   change the generated code's speed (-std=..., -Wall, -I..., -D...)
#   MKL_LIBS        link line for sequential oneMKL (one thread per rank)
#   MKL_PAR_LIBS    link line for threaded oneMKL (OpenMP; only the single-rank baseline fft/mkl_fft, T5)
#   BUILD_INFO      compiler, version and OPTFLAGS in one string without commas, for the CSV `build` column
#   Libraries (T4), see the end of this file: HEFFTE_*, DECOMP_*, COSTA_*, CDFT_LIBS

DPHPC_COMPILER ?= intel
MPICC  ?= mpicc
MPICXX ?= mpicxx

# Target CPU: 2 x Xeon E5-2630 v4 (Broadwell) on the 1080 Ti nodes: AVX2 and FMA, no AVX-512.
# -march=broadwell rather than -march=native, so the binary does not depend on the node it was built on.
ifeq ($(DPHPC_COMPILER),intel)
  # icx: -fp-model=precise keeps the results exact (no reassociation, no fast reciprocals); icx's
  # default (-fp-model=fast) may reorder floating-point operations.
  OPTFLAGS = -O3 -march=broadwell -fp-model=precise
  MKL_LIBS = -qmkl=sequential
  MKL_PAR_LIBS = -qmkl=parallel
  OPENMP   = -fiopenmp
  COMPILER_VERSION := icx-$(shell icx --version 2>/dev/null | sed -n '1s/.*Compiler \([0-9.]*\).*/\1/p')
else ifeq ($(DPHPC_COMPILER),gcc)
  # gcc is already precise at -O3 (no -ffast-math); FMA contraction is allowed, as with icx.
  OPTFLAGS = -O3 -march=broadwell
  OPENMP   = -fopenmp
  MKL_LIBS = -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl
  MKL_PAR_LIBS = -fopenmp -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -lpthread -lm -ldl
  COMPILER_VERSION := gcc-$(shell gcc -dumpfullversion 2>/dev/null)
else
  $(error DPHPC_COMPILER=$(DPHPC_COMPILER) is not known: use intel or gcc)
endif

comma := ,
BUILD_INFO := $(subst $(comma),;,$(COMPILER_VERSION) $(OPTFLAGS))

# Stop early with a clear message if the environment is missing: otherwise mpicc silently uses gcc,
# which then fails on -fp-model or builds with the wrong compiler. Not checked for `make clean`.
ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),all)),)
  ifeq ($(DPHPC_COMPILER),intel)
    ifeq ($(findstring Intel,$(shell $(MPICC) --version 2>/dev/null)),)
      $(error $(MPICC) does not call the Intel compiler: run `source tools/env.sh` first)
    endif
  endif
endif

# ---------------------------------------------------------------------------------------------------
# Libraries (T4), installed by tools/install.sh into the folders tools/env.sh exports.
# Use the *_CFLAGS when compiling and the *_LIBS when linking. Do not combine two of them with
# MKL_LIBS in one program: each brings its own MKL interface layer (see below).

# heFFTe (C++, shared library). Its header calls MKL itself, so programs link the same MKL as heFFTe:
# the ILP64 interface, sequential. -Wno-deprecated-declarations: heFFTe 2.4.1 uses old MKL names.
HEFFTE_CFLAGS = -I$(DPHPC_HEFFTE)/include -Wno-deprecated-declarations
HEFFTE_LIBS   = -L$(DPHPC_HEFFTE)/lib -Wl,-rpath,$(DPHPC_HEFFTE)/lib -lheffte \
                -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib -lmkl_intel_ilp64 -lmkl_sequential -lmkl_core

# COSTA (C++, static library, uses OpenMP). Link with $(MPICXX).
COSTA_CFLAGS = -I$(DPHPC_COSTA)/include
COSTA_LIBS   = $(DPHPC_COSTA)/lib/libcosta.a $(OPENMP)

# 2DECOMP&FFT (Fortran, built with gfortran: Open MPI's Fortran module exists only for gfortran).
# Wrappers are compiled with $(MPIFC) $(FFLAGS) $(DECOMP_FFLAGS). Link with $(MPICC) or $(MPICXX), not
# with the Fortran compiler: icx objects need Intel's runtime, which only icx adds; DECOMP_LIBS adds the
# Fortran runtime instead. MKL with the gfortran interface (gf_lp64) is its FFT backend.
# The Fortran runtime's folder comes from gfortran itself: the cluster has gcc 9-14, icx uses gcc 14,
# but gfortran is gcc 13, whose libgfortran.so is only in gcc 13's folder.
MPIFC  ?= mpif90
FFLAGS  = -O3 -march=broadwell
GFORTRAN_LIBDIR = $(dir $(shell $(MPIFC) -print-file-name=libgfortran.so 2>/dev/null))
DECOMP_FFLAGS = -I$(DPHPC_2DECOMP)/include
DECOMP_LIBS   = $(DPHPC_2DECOMP)/lib/libdecomp2d.a \
                -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib -lmkl_gf_lp64 -lmkl_sequential -lmkl_core \
                $(shell $(MPIFC) --showme:link 2>/dev/null) -L$(GFORTRAN_LIBDIR) -lgfortran -lpthread -lm -ldl

# oneMKL Cluster FFT (C, slab decomposition; T11), with MKL's MPI layer for Open MPI.
CDFT_LIBS = -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib -lmkl_cdft_core -lmkl_intel_lp64 -lmkl_sequential \
            -lmkl_core -lmkl_blacs_openmpi_lp64 -lpthread -lm -ldl
