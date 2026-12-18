# =============================================================================
#  Makefile - tensor redistribution benchmark
#
#   ID    family           step      method          nodes   binary
#   S05   slab  1 x P      z -> y    M3 Alltoallw    1       bin/test_slab_zy
#   S06                                              NODES
#   S11   slab  1 x P      z -> x    M3 Alltoallw    1       bin/test_slab_zx
#   S12                                              NODES
#   P05   pencil Pr x Pc   x -> y    M3 Alltoallw    1       bin/test_pencil_m3
#   P06                                              NODES
#   P07   pencil Pr x Pc   x -> y    M4 heFFTe       1       bin/test_pencil_heffte
#   P08                                              NODES
#
#   make                 build the test binaries (heFFTe ones only with HEFFTE=...)
#   make S05 ... P08     run ONE experiment: SIZES x PROCS. Per run one row in
#                        $(RESULTS)/<ID>.csv and one row per iteration in
#                        $(RESULTS)/<ID>_raw.csv (format of ../../common.h)
#   make bench           all single-node experiments  (S05 S11 P05 [P07])
#   make bench-multi     all multi-node experiments   (S06 S12 P06 [P08])
#   make check           correctness: TEST_P x TEST_SHAPES for every family in EXP
#   make cores           stand-alone core programs bin/exp_* (for profiling)
#   make help            all variables and their current values
# =============================================================================

MPICC    ?= mpicc
MPICXX   ?= mpicxx
MPIRUN   ?= mpirun
CFLAGS   ?= -O2 -g -std=c11 -Wall -Wextra
CXXFLAGS ?= -O2 -g -std=c++17 -Wall -Wextra
CPPFLAGS += -I. -Itest -D_POSIX_C_SOURCE=200809L
LDLIBS   ?= -lm

# heFFTe install prefix (contains include/ and lib/). Empty = no P07/P08.
HEFFTE     ?=
HEFFTE_LIB ?= $(HEFFTE)/lib

# ---- What to run -------------------------------------------------------------
# Cube edge lengths N (tensor N x N x N of complex double, 16 bytes per element).
SIZES    ?= 16 32 64 128 256 512
# Process counts. A P that cannot be split evenly over the sockets of a node,
# or needs more ranks per socket than it has cores, is skipped.
PROCS    ?= 2 4 8 16
# Nodes of the multi-node experiments S06 S12 P06 P08.
NODES    ?= 2
# Timed and untimed exchanges per run (--iters / --warmup of ../../common.h).
ITERS    ?= $(or $(REPS),50)
WARMUP   ?= 10
FLUSH_MB ?= 0
# Pencil grid for P: wide (Pr <= Pc, P=8 -> 2x4), tall (4x2), square (only P = k^2).
PGRID    ?= wide
# Rank -> grid mapping of the pencil experiments: row (a grid row = consecutive
# ranks, stays on one node as long as it fits) or col (a grid row is strided).
GRID_MAP ?= row
# heFFTe collectives for P07/P08 (one CSV row per algorithm and run).
HEFFTE_ALGO ?= alltoallv
RESULTS  ?= results
RUN_ID   ?= $(shell date +%Y%m%d-%H%M%S)
override RUN_ID := $(RUN_ID)

# check: families, process counts, awkward shapes (not divisible, empty ranks)
EXP         ?= zy zx pencil $(if $(HEFFTE),heffte)
TEST_P      ?= 2 4 8 16
TEST_SHAPES ?= 16x12x10 7x5x9 8x8x2 1x13x13 33x17x5

# ---- How processes are started -------------------------------------------------
LAUNCHER       ?= $(if $(SLURM_JOB_ID),srun,mpirun)
HOSTFILE       ?=
# Replaces the automatic mpirun binding flags (MPICH, Intel MPI, ...).
MPI_FLAGS      ?=
# Physical cores per node (all nodes assumed identical); detected on this node.
# Counted as distinct hardware-thread sibling sets: core_id alone is not unique
# on heterogeneous CPUs (GB10 reports CORE 0 twice).
CORES_PER_NODE ?= $(shell cat /sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list 2>/dev/null | sort -u | wc -l)
# Sockets per node; the ranks of a node are split evenly over them.
SOCKETS        ?= $(shell cat /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id 2>/dev/null | sort -u | wc -l)
ALLOW_OVERSUB  ?= 0
MEM_CHECK      ?= 1

export MPIRUN LAUNCHER HOSTFILE MPI_FLAGS CORES_PER_NODE SOCKETS ALLOW_OVERSUB MEM_CHECK
export SIZES PROCS ITERS WARMUP FLUSH_MB RESULTS TEST_P TEST_SHAPES

# ---- Build ---------------------------------------------------------------------
SHELL         := /bin/bash
.SHELLFLAGS   := -ec
.ONESHELL:
.DEFAULT_GOAL := all
.PHONY: all cores check bench bench-multi env clean clean-results help \
        S05 S06 S11 S12 P05 P06 P07 P08

# ../../common.h = the project-wide header (CSV format, median + CI) two levels up
HEADERS   := $(wildcard *.h) $(wildcard test/*.h) ../../common.h
TEST_COMMON := test/driver.c test/test_helpers.c common.c
BIN_C     := bin/test_slab_zy bin/test_slab_zx bin/test_pencil_m3
BIN_H     := bin/test_pencil_heffte

all: $(BIN_C) $(if $(HEFFTE),$(BIN_H))

# test binary = shared driver + one ops file + the core without its main()
define c_test_bin
$(1): $(2) $(3) $(TEST_COMMON) $(HEADERS)
	mkdir -p bin
	$$(MPICC) $$(CPPFLAGS) -DEXP_AS_LIBRARY $$(CFLAGS) $(TEST_COMMON) $(2) $(3) -o $$@ $$(LDFLAGS) $$(LDLIBS)
endef
$(eval $(call c_test_bin,bin/test_slab_zy,test/ops_slab_zy.c,exp_slab_zy_m3.c))
$(eval $(call c_test_bin,bin/test_slab_zx,test/ops_slab_zx.c,exp_slab_zx_m3.c))
$(eval $(call c_test_bin,bin/test_pencil_m3,test/ops_pencil_m3.c,exp_p05_06.c))

# heFFTe: C objects + the C++ core, linked with mpicxx
HOBJ := $(addprefix build/heffte/,driver.o test_helpers.o ops_pencil_heffte.o common.o exp_p07_08.o)
build/heffte/%.o: test/%.c $(HEADERS)
	mkdir -p build/heffte
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
build/heffte/common.o: common.c $(HEADERS)
	mkdir -p build/heffte
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
build/heffte/exp_p07_08.o: exp_p07_08.cpp $(HEADERS)
	$(call need_heffte)
	mkdir -p build/heffte
	$(MPICXX) -I. -I$(HEFFTE)/include -DEXP_AS_LIBRARY $(CXXFLAGS) -c $< -o $@
$(BIN_H): $(HOBJ)
	@$(call need_heffte)
	mkdir -p bin
	$(MPICXX) $(HOBJ) -o $@ -L$(HEFFTE_LIB) -Wl,-rpath,$(HEFFTE_LIB) -lheffte $(LDLIBS)

# stand-alone cores (own main, no check, no timing)
cores: bin/exp_slab_zy_m3 bin/exp_slab_zx_m3 bin/exp_p05_06 $(if $(HEFFTE),bin/exp_p07_08)
bin/exp_%: exp_%.c common.c $(HEADERS)
	mkdir -p bin
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $< common.c -o $@ $(LDFLAGS) $(LDLIBS)
bin/exp_p07_08: exp_p07_08.cpp $(HEADERS)
	$(call need_heffte)
	mkdir -p bin
	$(MPICXX) -I. -I$(HEFFTE)/include $(CXXFLAGS) $< -o $@ -L$(HEFFTE_LIB) -Wl,-rpath,$(HEFFTE_LIB) -lheffte

define need_heffte
if [ -z "$(HEFFTE)" ]; then
  echo "P07/P08 need heFFTe: make ... HEFFTE=/path/to/heffte/install" >&2; exit 1
fi
endef

define need_multi
if [ -z "$(HOSTFILE)" ] && [ "$(LAUNCHER)" != srun ]; then
  echo "$@ runs on $(NODES) nodes: set HOSTFILE=hosts.txt (mpirun) or run inside" >&2
  echo "a SLURM allocation (srun is then used automatically)." >&2
  exit 1
fi
endef

# ---- Experiments -----------------------------------------------------------------
# bench ID BINARY NODES MEM_FACTOR EXTRA_ARGS
bench = bash test/run.sh bench $(2) $(1) $(3) $(4) $(5)
PENCIL_ARGS := --grid $(PGRID) --grid-map $(GRID_MAP)

S05: bin/test_slab_zy env
	@$(call bench,S05,$<,1,2,)
S06: bin/test_slab_zy env
	@$(call need_multi)
	$(call bench,S06,$<,$(NODES),2,)
S11: bin/test_slab_zx env
	@$(call bench,S11,$<,1,2,)
S12: bin/test_slab_zx env
	@$(call need_multi)
	$(call bench,S12,$<,$(NODES),2,)
P05: bin/test_pencil_m3 env
	@$(call bench,P05,$<,1,2,$(PENCIL_ARGS))
P06: bin/test_pencil_m3 env
	@$(call need_multi)
	$(call bench,P06,$<,$(NODES),2,$(PENCIL_ARGS))
P07: $(BIN_H) env
	@$(call need_heffte)
	for a in $(HEFFTE_ALGO); do $(call bench,P07,$<,1,4,$(PENCIL_ARGS) --algorithm $$a); done
P08: $(BIN_H) env
	@$(call need_heffte)
	$(call need_multi)
	for a in $(HEFFTE_ALGO); do $(call bench,P08,$<,$(NODES),4,$(PENCIL_ARGS) --algorithm $$a); done

bench:
	@$(MAKE) --no-print-directory S05 S11 P05 $(if $(HEFFTE),P07) RUN_ID=$(RUN_ID)
bench-multi:
	@$(MAKE) --no-print-directory S06 S12 P06 $(if $(HEFFTE),P08) RUN_ID=$(RUN_ID)

# Machine and MPI of this run, next to the CSV files (once per RUN_ID).
env:
	@mkdir -p $(RESULTS)
	f=$(RESULTS)/env-$(RUN_ID).txt
	[ -e $$f ] && exit 0
	{ echo "run_id $(RUN_ID)"; date; hostname
	  lscpu 2>/dev/null | grep -E 'Model name|Socket|Core|Thread|NUMA node\(s\)|L3' || true
	  echo "cores_per_node $(CORES_PER_NODE)  sockets $(SOCKETS)  launcher $(LAUNCHER)  hostfile $(HOSTFILE)"
	  $(MPIRUN) --version 2>&1 | head -1 || true
	  $(MPICC) -show 2>&1 | head -1 || true
	  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || true
	} > $$f

# ---- Correctness -----------------------------------------------------------------
check: $(foreach e,$(EXP),$(if $(filter zy,$(e)),bin/test_slab_zy)$(if $(filter zx,$(e)),bin/test_slab_zx)$(if $(filter pencil,$(e)),bin/test_pencil_m3)$(if $(filter heffte,$(e)),$(BIN_H)))
	@rc=0
	export NODES=$(if $(filter command line environment,$(origin NODES)),$(NODES),1)
	for e in $(EXP); do
	  case $$e in
	    zy)     bash test/run.sh check bin/test_slab_zy "slab z->y M3" || rc=1 ;;
	    zx)     bash test/run.sh check bin/test_slab_zx "slab z->x M3" || rc=1 ;;
	    pencil) bash test/run.sh check bin/test_pencil_m3 "pencil x->y M3" $(PENCIL_ARGS) || rc=1 ;;
	    heffte) for a in $(HEFFTE_ALGO); do
	              bash test/run.sh check $(BIN_H) "pencil x->y heFFTe $$a" $(PENCIL_ARGS) --algorithm $$a || rc=1
	            done ;;
	    *)      echo "unknown EXP '$$e' (zy zx pencil heffte)" >&2; rc=1 ;;
	  esac
	done
	exit $$rc

# ---- Misc ------------------------------------------------------------------------
clean:
	rm -rf bin build
clean-results:
	rm -rf $(RESULTS)

help:
	@echo "Experiments (per run one row in $(RESULTS)/<ID>.csv, per iteration one in <ID>_raw.csv):"
	@echo "  S05/S06 slab z->y   S11/S12 slab z->x   P05/P06 pencil x->y M3   P07/P08 pencil x->y heFFTe"
	@echo "  odd ID = 1 node, even ID = NODES nodes;  make bench | make bench-multi = all of one kind"
	@echo "  make check [EXP=\"zy zx pencil heffte\"]   correctness"
	@echo ""
	@echo "  SIZES=\"$(SIZES)\"   PROCS=\"$(PROCS)\"   NODES=$(NODES)"
	@echo "  ITERS=$(ITERS) WARMUP=$(WARMUP) FLUSH_MB=$(FLUSH_MB)   PGRID=$(PGRID) GRID_MAP=$(GRID_MAP) HEFFTE_ALGO=\"$(HEFFTE_ALGO)\""
	@echo "  RESULTS=$(RESULTS)   HEFFTE=$(HEFFTE)   TEST_P=\"$(TEST_P)\""
	@echo "  LAUNCHER=$(LAUNCHER) HOSTFILE=$(HOSTFILE) MPI_FLAGS=$(MPI_FLAGS)"
	@echo "  CORES_PER_NODE=$(CORES_PER_NODE) SOCKETS=$(SOCKETS) ALLOW_OVERSUB=$(ALLOW_OVERSUB) MEM_CHECK=$(MEM_CHECK)"
