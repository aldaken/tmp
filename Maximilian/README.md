# Slab z→y Redistribution Benchmark (MPI_Alltoallw)

Benchmark for redistributing a 3D tensor from **z-slabs to y-slabs** across P MPI ranks,
using derived datatypes and a single `MPI_Alltoallw` call (method **M3**, no manual
packing, process grid 1 × P).

* **E01** – all ranks on one node
* **E02** – ranks spread over several nodes (traffic goes over the network)

Tensors are cubes from 64³ to 1024³ of `double`, stored row-major with x as the fastest axis.

## Quick start

```bash
# Ubuntu/Debian, once
sudo apt install build-essential openmpi-bin libopenmpi-dev

make          # build
make check    # correctness check
make bench    # timings: all sizes (64^3 ... 1024^3) x all process counts
make run      # E01 (and E02 on a cluster): runs the core program, no timings
```

Choose what to run (single value or list; default is everything):

```bash
make bench SIZES=256                    # one size, all P
make bench PROCS=4                      # all sizes, one P
make bench SIZES="256 512" PROCS="2 4"  # a subset
make bench | tee bench.txt              # save the output
```

Runs that cannot work (buffer too large, not enough memory, more ranks than hardware
threads) are skipped with a `[skip]` message instead of aborting the sweep.
`make help` shows all targets and variables.

## Project layout

```
exp_slab_zy_m3.c / .h   core: exchange plan, MPI_Alltoallw, cache-line aligned buffers
                        (contains its own main() for E01/E02)
common.h                block decomposition and geometry of the z-slab -> y-slab exchange
test/                   reference data, correctness check, benchmark, run_tests.sh
Makefile                build, experiments, tests
```

`bin/exp_slab_zy_m3` is the core program. `bin/test_slab_zy_m3` is the same core compiled
without `main()` (`-DEXP_AS_LIBRARY`) plus the helpers in `test/`.

## Make targets in detail

### `make` / `make all`

Builds `bin/exp_slab_zy_m3` and `bin/test_slab_zy_m3`. Compiler and flags can be changed with
`MPICC` and `CFLAGS` (default `-O2 -g -std=c11 -Wall -Wextra`).

### `make check`

Correctness test. For every process count in `TEST_P` (default `1 2 3 4`) and every shape in
`TEST_SHAPES` (awkward shapes: not divisible by P, empty ranks, degenerate axes) the exchange
runs once and every destination element is compared with its reference value. The driver
`test/run_tests.sh` also verifies that the launcher really started P ranks in one MPI world;
if it started P independent single processes (typically `mpicc` and `mpirun` from different MPI
installations) the test fails with an explanation. The check ignores the hardware-thread limit
(`ALLOW_OVERSUB` is implied) because correctness does not depend on the core count.
`SIZES` and `PROCS` do not apply here.

### `make bench`

Timing sweep: every size in `SIZES` × every process count in `PROCS`, each as a separate
launch of `bin/test_slab_zy_m3 --bench-only`. One result line per run (see
[Reading the output](#reading-the-output)). Controlled by `REPS`, `WARMUP` and `FLUSH_MB`.

```bash
make bench REPS=50 WARMUP=5        # more repetitions
make bench FLUSH_MB=64             # flush caches before every repetition (cold data)
```

### `make test`

`make check` followed by `make bench`.

### `make run`, `make E01`, `make E02`

Run only the core program `bin/exp_slab_zy_m3`: no correctness check and **no timing**. Each
launch prints a start and a finish line. Use these targets when the run itself is what you
want, for example to attach a profiler or tracer. Use `make bench` for numbers.

| Target | What it runs |
|--------|--------------|
| `make E01` | every size in `SIZES` × every P in `PROCS` on **one node** |
| `make E02` | every size in `SIZES` × every P in `PROCS_E02` on `NODES` nodes (default 2). Needs `HOSTFILE=...` (mpirun) or a SLURM allocation, otherwise it stops with a message |
| `make run` | `E01`; also `E02` if `HOSTFILE` is set or `LAUNCHER=srun`, otherwise it prints that E02 was skipped |

`ITERS` (default 10) sets the number of exchanges per program run.

### `make clean`, `make help`

`clean` removes `bin/`. `help` lists targets, variables and the detected core counts.

## Choosing what to run

| Variable | Default | Meaning |
|----------|---------|---------|
| `SIZES` | `64 128 256 512 1024` | edge lengths N of the cubic tensors N×N×N |
| `PROCS` | `1 2 4 8` | process counts for E01, E02 and bench. If set, it also applies to E02 |
| `PROCS_E02` | `2 4 8 16 32` (if `PROCS` is not set) | process counts for E02 only |
| `NODES` | E02: 2, check/bench: 1 | number of nodes; every P must be divisible by it (other values are skipped) |
| `SHAPES` | cubes from `SIZES` | full shapes `NXxNYxNZ`; set it for non-cubic tensors, e.g. `SHAPES="1024x128x128 64x512x512"` |
| `REPS` / `WARMUP` | `20` / `3` | bench: measured repetitions / warm-up runs |
| `FLUSH_MB` | `0` | bench: MiB written before every repetition to evict caches (0 = warm cache) |
| `ITERS` | `10` | E01/E02: exchanges per program run |
| `TEST_P` / `TEST_SHAPES` | `1 2 3 4` / see Makefile | check: process counts and shapes |
| `HOSTFILE` | empty | hostfile for `mpirun` across several nodes |
| `LAUNCHER` | `srun` inside a SLURM job, else `mpirun` | process launcher |
| `MPIRUN` / `MPICC` | `mpirun` / `mpicc` | launcher and compiler commands |
| `MPI_FLAGS` | empty | replaces the automatic binding flags (other MPIs, see below) |
| `ALLOW_OVERSUB` | `0` | `1` allows more ranks than hardware threads (timings unreliable) |
| `MEM_CHECK` | `1` | `0` disables the memory check described below |
| `NPHYS` / `NLOG` | detected | override the detected physical cores / hardware threads |

## Skipped runs

Before each launch the Makefile checks whether the run can work and prints `[skip] ...` if not:

* **2 GiB rule.** `MPI_Alltoallw` takes byte offsets as `int`, so a rank's source or
  destination buffer must stay below 2 GiB. The programs refuse larger runs.
* **Memory.** Source plus destination buffers of all ranks on one node must not exceed 85 % of
  the available memory (`MemAvailable`, Linux only). Disable with `MEM_CHECK=0`.
* **Divisibility.** P must be divisible by `NODES`.
* **Cores.** On one node, P above the number of hardware threads is skipped unless
  `ALLOW_OVERSUB=1`.

| N | tensor | source + destination | smallest P that satisfies the 2 GiB rule |
|---|--------|----------------------|------------------------------------------|
| 64 | 2 MiB | 4 MiB | 1 |
| 128 | 16 MiB | 32 MiB | 1 |
| 256 | 128 MiB | 256 MiB | 1 |
| 512 | 1 GiB | 2 GiB | 1 |
| 1024 | 8 GiB | 16 GiB | 5 (8 for powers of two) |

So 1024³ needs at least 16 GiB of free memory on one node, or several nodes to split it
(`make bench NODES=2 ...`). On a single node with less memory it is skipped for every P.
The memory check looks at the node where `make` runs; with a hostfile, `make` runs on the head
node, so keep the nodes homogeneous or use `MEM_CHECK=0`.

## How processes are launched

Every run goes through one shell function (`launch P NODES CMD...`) that picks the process
binding. The automatic flags are for OpenMPI and srun.

| Situation | Command |
|-----------|---------|
| `LAUNCHER=srun` (automatic in a SLURM job) | `srun -N NODES -n P --ntasks-per-node=P/NODES --cpu-bind=cores` |
| `MPI_FLAGS` set | `mpirun -n P $MPI_FLAGS` |
| several nodes | `mpirun -n P --map-by ppr:P/NODES:node --bind-to core` |
| one node, P ≤ physical cores | `mpirun -n P --map-by core --bind-to core` (one rank per core) |
| one node, P ≤ hardware threads | `mpirun -n P --use-hwthread-cpus --map-by hwthread --bind-to hwthread` |
| one node, P > hardware threads | skipped; with `ALLOW_OVERSUB=1`: `--oversubscribe --bind-to none` |

If `HOSTFILE` is set, `--hostfile $HOSTFILE` is appended to every `mpirun` command.

Example, 4 cores / 8 threads (Intel i7-10510U): P = 1, 2, 4 run with one rank per core, P = 8
uses hyper-threads (interpret it separately), P > 8 is skipped.

**Other MPI implementations** (MPICH, Intel MPI): set the flags yourself, e.g.

```bash
make bench MPIRUN=mpiexec MPI_FLAGS="-bind-to core"
```

This path is untested.

## Several nodes

**mpirun with a hostfile** (OpenMPI format, `slots` = ranks per node):

```
node01 slots=16
node02 slots=16
```

```bash
make bench NODES=2 HOSTFILE=hosts.txt PROCS="2 4 8 16 32"   # timings
make E02   NODES=2 HOSTFILE=hosts.txt                         # core program only
```

Requirements: passwordless SSH, the same project path on all nodes (for example a shared file
system) and the same MPI version.

**SLURM.** Inside a job the Makefile uses `srun` automatically:

```bash
sbatch -N 2 --ntasks-per-node=16 --exclusive -t 00:45:00 \
  --wrap='module load gcc openmpi; make bench NODES=$SLURM_JOB_NUM_NODES PROCS="2 4 8 16 32"'
```

Module names are cluster specific. `make` builds on the compute node, so compiler and MPI match
the runtime. Output goes to `slurm-<jobid>.out`. Multi-node and SLURM runs are untested.

## Reading the output

```
[bench] P=2 Knoten=1 | 128x128x128 = 16.0 MiB | median 1.9759 ms  min 1.6087 ms  stddev 0.4032 ms  imb 0.0007 ms | setup 0.0085 ms | 4.25 GB/s (moved)  8.49 GB/s (tensor) | reps=5 warmup=1 flush=0MiB
```

(one line; `Knoten` is the number of nodes. The values come from a 2-core test container and are
not representative.)

| Field | Meaning |
|-------|---------|
| `median`, `min`, `stddev` | per repetition the time of the **slowest rank**; statistics over the repetitions. The median is the main figure |
| `imb` | median over repetitions of (slowest − fastest rank): a measure of imbalance / waiting |
| `setup` | one-time creation of the derived datatypes (slowest rank); not included in `median` |
| `GB/s (moved)` | bytes that leave their rank, divided by the median time (0 for P = 1) |
| `GB/s (tensor)` | whole tensor size divided by the median time, including the block that stays local |

Every repetition starts after an `MPI_Barrier`. The check prints `[check] ok` or
`[check] FAIL: <N> falsche Elemente` (the number of wrong elements); a failure gives a non-zero
exit code.

## Measurement tips

* Run on mains power, close other programs, and use the same machine state for runs you want to
  compare (laptop CPUs throttle under sustained load).
* Tensors of a few MiB fit in the L3 cache; compare `FLUSH_MB=0` with e.g. `FLUSH_MB=64` for
  cold data.
* Record the environment next to your results:

```bash
{ lscpu | grep -E 'Model name|Thread|Core|L3'
  mpirun --version | head -1
  mpicc -show | head -1
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor    # if present
} > env.txt 2>&1
```

## Limitations

* `make E01/E02` print no timings and do not check the node count; `make bench` does both
  (`--expect-nodes` is set from `NODES`).
* Automatic binding flags exist for OpenMPI and srun only.
* The memory check reads `/proc/meminfo` and is skipped on systems without it.
