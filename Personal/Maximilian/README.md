# Tensor redistribution benchmark (MPI)

Redistributes a 3D tensor of `complex double` (16 bytes per element, type
`elem_t` in `common.h`; row-major, x fastest) between two block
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
make check                  # correctness, awkward shapes, P = 2 4 8 16
make S05                    # one experiment -> results/S05.csv + results/S05_raw.csv
make P05 SIZES=256 PROCS="4 8"
make bench                  # all single-node experiments
make S06 NODES=2 HOSTFILE=hosts.txt     # multi-node, mpirun
make bench-multi NODES=4                # multi-node inside a SLURM job (srun)
python3 plot_results.py --results results   # box plots from the raw files
make help                   # all variables
```

Defaults: `SIZES="16 32 64 128 256 512"` (cubes N³), `PROCS="2 4 8 16"`,
`ITERS=50`, `WARMUP=10`. Runs that cannot work (P not divisible by `NODES`,
ranks of a node not divisible by its sockets, more ranks per socket than
physical cores, not enough memory) are skipped with a `[skip]` line.

The test code needs the project-wide `../../common.h` (two levels above
`Personal/Maximilian/`): command-line names, median + CI and the CSV format come from
there, so these results have the same columns as every other benchmark of the
project.

## Layout

```
../../common.h                             project-wide: CSV format, median + 95 % CI
common.h/.c, exp_slab.h, exp_pencil.h   geometry, plans, exchange
exp_*.c / exp_p07_08.cpp                one core per experiment (own main for profiling: make cores)
test/driver.c                           the one main() all test binaries share
test/ops_*.c                            per experiment: setup, fill, verify, exchange
test/test_helpers.*                     reference data, pinning check, options
test/run.sh                             sweeps and process launch (called by make)
plot_results.py                         box plot per experiment from <ID>_raw.csv
```

## How a run is made comparable

* **One measuring code.** All experiments use the same driver: same aligned
  buffers, first touch before timing, warm-up, `MPI_Barrier` before every
  iteration, time = slowest rank per iteration, setup not timed.
* **Checked before timed.** Every bench run first verifies the destination
  against reference values; a wrong exchange is never recorded.
* **Equal pinning.** Always `P/NODES` ranks per node, split evenly over the
  node's `SOCKETS` sockets (first half of the node's ranks on socket 0, second
  half on socket 1), one rank bound to each physical core
  (`mpirun --map-by ppr:K:socket --bind-to core`, or
  `srun --ntasks-per-socket=K --cpu-bind=cores --distribution=block:block`).
  No hyper-threads, no oversubscription. The driver reads the binding back from
  the OS; the CSV column `placement` shows the ranks per socket, e.g.
  `1node:4+4`, or `unpinned` / `shared` if the binding is not one core per rank.
* **Same decomposition for M3 and M4.** P05–P08 take their grid from the same
  function (`PGRID=wide`: Pr ≤ Pc, e.g. P=8 → 2×4) and their boxes from
  `pencilxy_geometry()`.

## Output

Per experiment, appended (use a fresh `RESULTS=` directory per campaign;
`results/env-<run_id>.txt` records CPU and MPI). Only progress is printed.

* `<ID>.csv` - one row per run, written by `emit_csv()` of `../../common.h`:
  `id case method N P from_grid to_grid placement nodes iters pack_us
  exchange_us unpack_us total_us total_ci_lo_us total_ci_hi_us
  exchange_ci_lo_us exchange_ci_hi_us max_bytes_per_rank max_msgs_per_rank
  correct backend host job`.
  Times are the median over the iterations (slowest rank per iteration) with
  its 95 % confidence interval. M3 and heFFTe have no separate pack/unpack step
  outside the call, so `pack_us = unpack_us = 0` and `exchange_us = total_us`.
  Grids are `gx x gy x gz` (ranks along x, y, z): z-slab `1x1xP`, y-slab
  `1xPx1`, x-slab `Px1x1`, x-pencil `1xPcxPr`, y-pencil `Pcx1xPr`.
* `<ID>_raw.csv` - one row per timed iteration (no header, `finalize_timing()`):
  `id, case, method, N, P, iteration, pack_us, exchange_us, unpack_us, total_us`.
  Min, max and quartiles come from here (`plot_results.py`).

## Caveats

* heFFTe packs into buffers and calls one collective, so P07/P08 are
  structurally M1 done by a library, not M3.
* Multi-node runs need the same path on all nodes (the CSV is written by rank 0)
  and homogeneous nodes (`CORES_PER_NODE`, `SOCKETS` and the memory check use
  this node).
* Binding flags are for OpenMPI and SLURM; other MPIs: `MPI_FLAGS="..."`.
