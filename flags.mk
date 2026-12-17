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
#   BUILD_INFO      compiler, version and OPTFLAGS in one string without commas, for the CSV `build` column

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
  COMPILER_VERSION := icx-$(shell icx --version 2>/dev/null | sed -n '1s/.*Compiler \([0-9.]*\).*/\1/p')
else ifeq ($(DPHPC_COMPILER),gcc)
  # gcc is already precise at -O3 (no -ffast-math); FMA contraction is allowed, as with icx.
  OPTFLAGS = -O3 -march=broadwell
  MKL_LIBS = -L$(MKLROOT)/lib -Wl,-rpath,$(MKLROOT)/lib -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpthread -lm -ldl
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
