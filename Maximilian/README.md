# Tensor redistribution benchmark (MPI)

Redistributes a 3D tensor of `double` (row-major, x fastest) between two block
decompositions and measures how long the exchange takes.

| ID | Family | Step | Method | Nodes |
|----|--------|------|--------|-------|
| S05 / S06 | slab, grid 1×P | z → y | M3: derived datatypes + `MPI_Alltoallw` | 1 / `NODES` |
| S11 / S12 | slab, grid 1×P | z → x | M3 | 1 / `NODES` |
| P05 / P06 | pencil, grid Pr×Pc | x → y | M3 (collective on the grid row) | 1 / `NODES` |
| P07 / P08 | pencil, grid Pr×Pc | x → y | M4: heFFTe reshape, same boxes as P05 | 1 / `NODES` |

## Usage

```bash
make                        # build (add HEFFTE=/path/to/heffte for P07/P08)
make check                  # correctness, awkward shapes, P = 2 4 8
make S05                    # one experiment -> results/S05.csv
make P05 SIZES=256 PROCS="4 8"
make bench                  # all single-node experiments
make S06 NODES=2 HOSTFILE=hosts.txt     # multi-node, mpirun
make bench-multi NODES=4                # multi-node inside a SLURM job (srun)
make help                   # all variables
```

Defaults: `SIZES="64 128 256 512 1024"` (cubes), `PROCS="2 4 8 16 32 64"`,
`REPS=20`, `WARMUP=3`. Runs that cannot work (P not divisible by `NODES`, more
ranks per node than physical cores, not enough memory, a buffer > 2 GiB for the
`int` offsets of `MPI_Alltoallw`) are skipped with a `[skip]` line.

## Layout

```
common.h/.c, exp_slab.h, exp_pencil.h   geometry, plans, exchange
exp_*.c / exp_p07_08.cpp                one core per experiment (own main for profiling: make cores)
test/driver.c                           the one main() all test binaries share
test/ops_*.c                            per experiment: setup, fill, verify, exchange
test/test_helpers.*                     reference data, statistics, pinning check, CSV
test/run.sh                             sweeps and process launch (called by make)
```

## How a run is made comparable

* **One measuring code.** All experiments use the same driver: same aligned
  buffers, first touch before timing, warm-up, `MPI_Barrier` before every
  repetition, time = slowest rank per repetition, setup timed separately.
* **Checked before timed.** Every bench run first verifies the destination
  against reference values; a wrong exchange is never recorded.
* **Fixed placement.** Always `P/NODES` ranks per node, consecutive ranks on the
  same node, one rank bound to each physical core in order
  (`mpirun --map-by ppr:K:node --bind-to core`, or
  `srun --cpu-bind=cores --distribution=block:block`). No hyper-threads, no
  oversubscription. The driver reads the binding back from the OS and writes
  it into the CSV (`pinning` = `core` | `shared` | `none`).
* **Same decomposition for M3 and M4.** P05–P08 take their grid from the same
  function (`PGRID=wide`: Pr ≤ Pc, e.g. P=8 → 2×4) and their boxes from
  `pencilxy_geometry()`.

## Output

`results/<ID>.csv`, one row per run, appended (`run_id` separates `make` calls;
`results/env-<run_id>.txt` records CPU and MPI). Nothing but progress is printed.

| Column | Meaning |
|--------|---------|
| `Nx Ny Nz P nodes ranks_per_node Pr Pc` | what ran |
| `grid_map algorithm` | pencil rank mapping, collective used |
| `pinning cpus_node0` | binding check, logical CPU of each rank on the first node |
| `moved_bytes` | bytes that left their rank, summed over ranks |
| `setup_us` | plan / datatype creation |
| `min_us q1_us median_us q3_us max_us` | over the repetitions; quartiles by linear interpolation |

## Caveats

* heFFTe packs into buffers and calls one collective, so P07/P08 are
  structurally M1 done by a library, not M3.
* Multi-node runs need the same path on all nodes (the CSV is written by rank 0)
  and homogeneous nodes (`CORES_PER_NODE` and the memory check use this node).
* Binding flags are for OpenMPI and SLURM; other MPIs: `MPI_FLAGS="..."`.
