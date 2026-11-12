# =============================================================================
#  Makefile - Slab redistribution, method M3 (MPI_Alltoallw)
#
#    Exp1  z-slabs -> y-slabs   exp_slab_zy_m3.c   E01 (1 node) / E02 (n nodes)
#    Exp2  z-slabs -> x-slabs   exp_slab_zx_m3.c   E03 (1 node) / E04 (n nodes)
# =============================================================================
#
#    make          build all four binaries
#    make run      E01/E03 (1 node) and, if a multi-node setup exists, E02/E04
#    make test     correctness check + benchmark      (make check | make bench)
#    make help     targets, variables, detected cores
#
#  What to run. Every value may be a single item or a list; the default is
#  everything:
#
#    EXP="zy zx"                    which experiment(s): zy, zx or both
#    SIZES="64 128 256 512 1024"    cubic tensors N x N x N
#    PROCS="1 2 4 8"                process counts
#
#  Examples:
#    make bench                            both experiments, all sizes x all P
#    make bench EXP=zx                     only z->x
#    make check EXP=zx SIZES=256           only z->x, one size
#    make bench SIZES=256                  one size, all P
#    make bench PROCS=4                    all sizes, one P
#    make bench SIZES="256 512" PROCS="2 4"
#    make E03                              z->x on one node, core only
#    make E04 NODES=2 HOSTFILE=hosts.txt   z->x on two nodes
#
#  Combinations that cannot run (local buffer > 2 GiB, not enough memory,
#  more ranks than hardware threads) are skipped with a "[skip]" message.
# =============================================================================

MPICC    ?= mpicc
MPIRUN   ?= mpirun
CFLAGS   ?= -O2 -g -std=c11 -Wall -Wextra
CPPFLAGS += -I. -Itest -D_POSIX_C_SOURCE=200809L
LDLIBS   ?= -lm

# ---- What to run ------------------------------------------------------------
# (Comments sit on their own lines on purpose: a trailing comment would append
#  spaces to the value.)
#
# Experiments covered by test/check/bench and by `run`:
#   zy = z-slabs -> y-slabs (exp_slab_zy_m3.c)
#   zx = z-slabs -> x-slabs (exp_slab_zx_m3.c)
EXP         ?= zy zx
# Edge lengths of the cubic tensors, 64^3 .. 1024^3.
SIZES       ?= 64 128 256 512 1024
# Full shapes NXxNYxNZ (x = fastest axis). Derived from SIZES; set it directly
# only for non-cubic shapes, e.g. SHAPES="1024x128x128 64x512x512".
SHAPES      ?= $(foreach n,$(SIZES),$(n)x$(n)x$(n))

# Process counts. PROCS selects P for E01-E04 and bench. If PROCS is not
# given, the 1-node runs/bench use 1 2 4 8 (4 physical cores / 8 threads) and
# the multi-node runs use PROCS_E02. Counts must be divisible by NODES.
ifeq ($(origin PROCS),undefined)
PROCS       := 1 2 4 8
PROCS_E02   ?= 2 4 8 16 32
else
PROCS_E02   ?= $(PROCS)
endif

# Number of nodes: empty = E02/E04 use 2, check/bench use 1.
NODES       ?=
# Exchanges per program run in E01-E04.
ITERS       ?= 10
# bench: measured repetitions, warm-up runs, cache flush in MiB (0 = warm cache).
REPS        ?= 20
WARMUP      ?= 3
FLUSH_MB    ?= 0
# check: process counts and awkward shapes (not divisible, empty ranks).
TEST_P      ?= 1 2 3 4
TEST_SHAPES ?= 16x12x10 7x5x9 8x8x2 1x13x13 33x17x5

# ---- How processes are started ----------------------------------------------
# srun inside a SLURM job, otherwise mpirun.
LAUNCHER      ?= $(if $(SLURM_JOB_ID),srun,mpirun)
# Hostfile for mpirun across several nodes.
HOSTFILE      ?=
# Replaces the automatic binding flags (use this for MPICH / Intel MPI).
MPI_FLAGS     ?=
# 1 = allow more ranks than hardware threads (timings become unreliable).
ALLOW_OVERSUB ?= 0
# 0 = do not skip runs that need more memory than is available.
MEM_CHECK     ?= 1
NLOG  := $(or $(NLOG),$(shell nproc 2>/dev/null))
NPHYS := $(or $(NPHYS),$(shell lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^\#' | sort -u | wc -l))
ifeq ($(strip $(NPHYS)),0)
NPHYS := $(NLOG)
endif

# ---- Per-experiment settings ------------------------------------------------
# One block per experiment; adding a further one (e.g. a slab->pencil step)
# means adding a core file, a test driver and four lines here.
HEADERS    := $(wildcard *.h) $(wildcard test/*.h)

core_zy    := exp_slab_zy_m3.c
core_zx    := exp_slab_zx_m3.c
driver_zy  := test/test_slab_zy_m3.c
driver_zx  := test/test_slab_zx_m3.c
expbin_zy  := bin/exp_slab_zy_m3
expbin_zx  := bin/exp_slab_zx_m3
testbin_zy := bin/test_slab_zy_m3
testbin_zx := bin/test_slab_zx_m3
# Axis that is cut in the DESTINATION; fits() needs it for the buffer sizes.
axis_zy    := y
axis_zx    := x
label_zy   := z->y
label_zx   := z->x

ALL_EXP   := zy zx
EXP_BINS  := $(foreach e,$(ALL_EXP),$(expbin_$(e)))
TEST_BINS := $(foreach e,$(EXP),$(testbin_$(e)))

# Reject a misspelled EXP early instead of running nothing.
ifeq ($(strip $(TEST_BINS)),)
$(error EXP="$(EXP)" is empty or unknown - use one or more of: $(ALL_EXP))
endif

# One shell per recipe, so loops and the launch() function work.
SHELL       := /bin/bash
.SHELLFLAGS := -ec
.ONESHELL:
.DEFAULT_GOAL := all
.PHONY: all run E01 E02 E03 E04 test check bench clean help

# ---- Shell functions fits() and launch() ------------------------------------
# fits SHAPE P NODES   returns 1 (after printing "[skip] ...") if the run cannot work:
#                      - a local buffer exceeds 2 GiB (MPI_Alltoallw takes byte
#                        offsets as int; the programs refuse such runs)
#                      - source + destination buffers of all ranks on one node
#                        exceed 85 % of the available memory (MEM_CHECK=0 disables)
#                      The destination size depends on the experiment, so fits()
#                      reads DST_AXIS (y = z->y, x = z->x; default y).
#
# launch P NODES CMD...  starts CMD with P ranks on NODES nodes and picks the
#                        process binding:
#                          srun                      : one task per core
#                          1 node,  P <= phys. cores : one rank per core
#                          1 node,  P <= hw threads  : hyper-threads
#                          several nodes             : P/NODES ranks per node
# The automatic flags are for OpenMPI; for other MPIs set MPI_FLAGS.
# Exported, so test/run_tests.sh uses exactly the same logic.
define LAUNCH_FN
fits() {
  local shape=$$1 p=$$2 nodes=$$3 nx ny nz src dst edge need avail_kb
  IFS=x read -r nx ny nz <<< "$$shape"
  src=$$(( (nz + p - 1) / p * ny * nx * 8 ))
  case "$${DST_AXIS:-y}" in
    x)
      # destination [Nz][Ny][nx_loc]; edge = one row, bounds the send offset
      dst=$$(( nz * ny * ((nx + p - 1) / p) * 8 ))
      edge=$$(( nx * 8 ))
      ;;
    *)
      # destination [Nz][ny_loc][Nx]; edge = one z-plane, bounds the send offset
      dst=$$(( nz * ((ny + p - 1) / p) * nx * 8 ))
      edge=$$(( ny * nx * 8 ))
      ;;
  esac
  if [ "$$src" -gt 2147483647 ] || [ "$$dst" -gt 2147483647 ] || [ "$$edge" -gt 2147483647 ]; then
    echo "[skip] $$shape P=$$p: local buffer exceeds 2 GiB (MPI_Alltoallw int offsets); use more processes"
    return 1
  fi
  if [ "$$MEM_CHECK" != 0 ] && [ -r /proc/meminfo ]; then
    avail_kb=$$(awk '/^MemAvailable:/ {print $$2}' /proc/meminfo)
    need=$$(( (p / nodes) * (src + dst) ))
    if [ -n "$$avail_kb" ] && [ $$((need * 100)) -gt $$((avail_kb * 1024 * 85)) ]; then
      awk -v n="$$need" -v a="$$avail_kb" -v s="$$shape" -v p="$$p" 'BEGIN { printf "[skip] %s P=%d: needs ~%.1f GiB per node, %.1f GiB available (MEM_CHECK=0 disables this check)\n", s, p, n/2^30, a/1048576 }'
      return 1
    fi
  fi
  return 0
}
launch() {
  local p=$$1 nodes=$$2 f a prev= shape=
  shift 2
  if [ $$((p % nodes)) -ne 0 ]; then
    echo "[skip] P=$$p is not divisible by NODES=$$nodes"; return 0
  fi
  for a in "$$@"; do
    if [ "$$prev" = --shape ]; then shape=$$a; fi
    prev=$$a
  done
  if [ -n "$$shape" ]; then fits "$$shape" "$$p" "$$nodes" || return 0; fi
  if [ "$$LAUNCHER" = srun ]; then
    srun -N "$$nodes" -n "$$p" --ntasks-per-node=$$((p / nodes)) --cpu-bind=cores "$$@"
    return
  fi
  if [ -n "$$MPI_FLAGS" ]; then
    f="$$MPI_FLAGS"
  elif [ "$$nodes" -gt 1 ]; then
    f="--map-by ppr:$$((p / nodes)):node --bind-to core"
  elif [ "$$p" -le "$$NPHYS" ]; then
    f="--map-by core --bind-to core"
  elif [ "$$p" -le "$$NLOG" ]; then
    f="--use-hwthread-cpus --map-by hwthread --bind-to hwthread"
  elif [ "$$ALLOW_OVERSUB" = 1 ]; then
    f="--oversubscribe --bind-to none"
  else
    echo "[skip] P=$$p exceeds $$NLOG hardware threads (ALLOW_OVERSUB=1 forces the run)"; return 0
  fi
  if [ -n "$$HOSTFILE" ]; then f="$$f --hostfile $$HOSTFILE"; fi
  $$MPIRUN -n "$$p" $$f "$$@"
}
endef
export LAUNCH_FN
export MPIRUN LAUNCHER MPI_FLAGS HOSTFILE ALLOW_OVERSUB MEM_CHECK NLOG NPHYS
export SHAPES PROCS REPS WARMUP FLUSH_MB TEST_P TEST_SHAPES

# =============================================================================
#  Build
# =============================================================================
all: $(EXP_BINS) $(TEST_BINS)

# E01-E04 programs: one core with its own main()
$(expbin_zy): $(core_zy) common.c $(HEADERS)
	mkdir -p bin
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(core_zy) common.c -o $@ $(LDFLAGS) $(LDLIBS)

$(expbin_zx): $(core_zx) common.c $(HEADERS)
	mkdir -p bin
	$(MPICC) $(CPPFLAGS) $(CFLAGS) $(core_zx) common.c -o $@ $(LDFLAGS) $(LDLIBS)

# Test programs: the same core without main() (-DEXP_AS_LIBRARY) + test helpers
$(testbin_zy): $(driver_zy) test/test_helpers.c $(core_zy) common.c $(HEADERS)
	mkdir -p bin
	$(MPICC) $(CPPFLAGS) -DEXP_AS_LIBRARY $(CFLAGS) \
	    $(driver_zy) test/test_helpers.c $(core_zy) common.c \
	    -o $@ $(LDFLAGS) $(LDLIBS)

$(testbin_zx): $(driver_zx) test/test_helpers.c $(core_zx) common.c $(HEADERS)
	mkdir -p bin
	$(MPICC) $(CPPFLAGS) -DEXP_AS_LIBRARY $(CFLAGS) \
	    $(driver_zx) test/test_helpers.c $(core_zx) common.c \
	    -o $@ $(LDFLAGS) $(LDLIBS)

# =============================================================================
#  E01-E04: run only the core, no check, no timing
# =============================================================================
# E01 / E03: all ranks on ONE node
E01: $(expbin_zy)
	@eval "$$LAUNCH_FN"
	export DST_AXIS=$(axis_zy)
	echo "=== E01: Slab $(label_zy), M3 Alltoallw, 1 node, grid 1xP ==="
	for shape in $(SHAPES); do
	  for p in $(PROCS); do
	    launch $$p 1 $(expbin_zy) --shape $$shape --iters $(ITERS)
	  done
	done

E03: $(expbin_zx)
	@eval "$$LAUNCH_FN"
	export DST_AXIS=$(axis_zx)
	echo "=== E03: Slab $(label_zx), M3 Alltoallw, 1 node, grid 1xP ==="
	for shape in $(SHAPES); do
	  for p in $(PROCS); do
	    launch $$p 1 $(expbin_zx) --shape $$shape --iters $(ITERS)
	  done
	done

# E02 / E04: ranks spread over SEVERAL nodes (P/NODES per node)
E02: $(expbin_zy)
	@eval "$$LAUNCH_FN"
	$(call need_multinode)
	export DST_AXIS=$(axis_zy)
	n=$(or $(NODES),2)
	echo "=== E02: Slab $(label_zy), M3 Alltoallw, $$n nodes, grid 1xP ==="
	for shape in $(SHAPES); do
	  for p in $(PROCS_E02); do
	    launch $$p $$n $(expbin_zy) --shape $$shape --iters $(ITERS)
	  done
	done

E04: $(expbin_zx)
	@eval "$$LAUNCH_FN"
	$(call need_multinode)
	export DST_AXIS=$(axis_zx)
	n=$(or $(NODES),2)
	echo "=== E04: Slab $(label_zx), M3 Alltoallw, $$n nodes, grid 1xP ==="
	for shape in $(SHAPES); do
	  for p in $(PROCS_E02); do
	    launch $$p $$n $(expbin_zx) --shape $$shape --iters $(ITERS)
	  done
	done

# Stops E02/E04 early if there is no multi-node setup.
define need_multinode
if [ -z "$(HOSTFILE)" ] && [ "$(LAUNCHER)" != srun ]; then
  echo "This target needs several nodes: set HOSTFILE=hosts.txt (mpirun) or run" >&2
  echo "inside a SLURM allocation (LAUNCHER=srun). See 'make help'." >&2
  exit 1
fi
endef

# 1-node runs of every selected experiment; the multi-node ones only if a
# multi-node setup exists (HOSTFILE or SLURM).
run:
	@for e in $(EXP); do
	  case $$e in
	    zy) $(MAKE) --no-print-directory E01 ;;
	    zx) $(MAKE) --no-print-directory E03 ;;
	  esac
	done
	if [ -n "$(HOSTFILE)" ] || [ "$(LAUNCHER)" = srun ]; then
	  for e in $(EXP); do
	    case $$e in
	      zy) $(MAKE) --no-print-directory E02 ;;
	      zx) $(MAKE) --no-print-directory E04 ;;
	    esac
	  done
	else
	  echo "E02/E04 skipped: no HOSTFILE and no SLURM allocation."
	fi

# =============================================================================
#  Tests: correctness check + benchmark (driven by test/run_tests.sh)
#  Runs once per experiment in EXP. NODES=2 HOSTFILE=... tests several nodes.
# =============================================================================
# run_mode MODE - run test/run_tests.sh for every experiment in EXP. TEST_BIN
# and DST_AXIS are passed per call, so run_tests.sh itself needs no changes.
define run_mode
@rc=0
for e in $(EXP); do
  case $$e in
    zy) bin=$(testbin_zy); axis=$(axis_zy); label="$(label_zy)" ;;
    zx) bin=$(testbin_zx); axis=$(axis_zx); label="$(label_zx)" ;;
  esac
  echo
  echo "##############################  slab $$label  ##############################"
  # A failing experiment does not hide the other one; the exit code survives.
  TEST_BIN=$$bin DST_AXIS=$$axis NODES=$(or $(NODES),1) bash test/run_tests.sh $(1) || rc=1
done
exit $$rc
endef

test: $(TEST_BINS)
	$(call run_mode,all)

check: $(TEST_BINS)
	$(call run_mode,check)

bench: $(TEST_BINS)
	$(call run_mode,bench)

# =============================================================================
clean:
	rm -rf bin

help:
	@echo "Targets"
	@echo "  make                build all four binaries"
	@echo "  make run            E01/E03 (1 node); E02/E04 as well if HOSTFILE is set or inside SLURM"
	@echo "  make E01 | E02      z->y on one node | on several nodes (core only; no timings)"
	@echo "  make E03 | E04      z->x on one node | on several nodes (core only; no timings)"
	@echo "  make test           correctness check + benchmark"
	@echo "  make check | bench  correctness only | benchmark only"
	@echo "  make clean          remove bin/"
	@echo ""
	@echo "Choose what to run (single value or list; default = all)"
	@echo "  EXP=\"zy zx\"         experiments              now: $(EXP)"
	@echo "  SIZES=\"256 512\"     cubic sizes N^3          now: $(SIZES)"
	@echo "  PROCS=\"2 4\"         process counts           now: $(PROCS)"
	@echo "  e.g. make bench EXP=zx               only the z->x experiment"
	@echo "       make bench SIZES=256            one size, all P"
	@echo "       make bench PROCS=4              all sizes, one P"
	@echo ""
	@echo "Other variables"
	@echo "  SHAPES PROCS_E02 NODES ITERS REPS WARMUP FLUSH_MB TEST_P TEST_SHAPES"
	@echo "  HOSTFILE LAUNCHER MPI_FLAGS ALLOW_OVERSUB MEM_CHECK MPICC MPIRUN"
	@echo ""
	@echo "Detected: $(NPHYS) physical cores, $(NLOG) hardware threads, LAUNCHER=$(LAUNCHER)"
