# Slab → pencil: rows X01–X03 (Person 5)

Part of [`Personal/prathamesh/`](../README.md).

Moves an N×N×N cube of doubles (8 B) from **z-slabs** (1×P grid, each rank
has a range of z) to **x-pencils** (√P×√P grid, each rank has all of x and a
range of y and z). This is what an app with a slab layout has to do before
handing its data to a pencil FFT library.

| Row | Method | How |
|---|---|---|
| X01 | M1 | pack, then `MPI_Alltoallv` |
| X02 | M2 | pack, then `MPI_Isend`/`MPI_Irecv` to the partners only |
| X03 | M3 | `MPI_Alltoallw` with derived datatypes, no manual pack |

## Who sends what

```
z-slabs, P = 16                     x-pencils, 4 × 4 grid
rank r has z-planes [r·N/16, …)     rank (a, b) has y-part a, z-part b

 slabs 0–3   ──┐                     each z-part b covers 4 slabs:
 slabs 4–7   ──┼─► z-part 0..3       slab r sends one piece to each of the
 slabs 8–11  ──┤                     4 pencils (a = 0..3, b = r/4)
 slabs 12–15 ──┘
```

- **√P partners per rank, all pieces the same size** (N³/P^1.5 elements).
  The sheet calls this an "uneven pattern"; it is actually even and sparse.
  M1 passes zero counts to the other P − √P ranks; M2 only talks to √P.
- **x is never cut**, so pieces are long strips (the sheet says short).
  Packing is √P·N/P contiguous copies of N²/√P elements each.
- **No unpack.** Each incoming piece is already one contiguous block of the
  target array, so all methods receive straight into place (`unpack_us` ≈ 0).

## Rank mapping matters for "several nodes"

Which rank holds pencil (a, b) decides whether the exchange crosses the network:

- `-r cart` (default): rank = a·pc + b, the row-major MPI Cartesian grid that
  2DECOMP&FFT uses. A slab's partners are pc ranks apart, so with block
  placement most of them sit on other nodes.
- `-r grouped`: rank = b·pr + a. A slab's partners are the √P ranks next to
  it, so with block placement and √P ≤ ranks per node **no data leaves the
  node**, even on several nodes.

The output column `cross_node_frac` reports the share of messages that went
between nodes, so you can check the run measured what you meant.

## Quick start

    make test         # local check: P = 4, 8 (2×4), 16, both mappings
    mpirun -np 16 ./slab2pencil -n 64,128,256,512,1024

On the student cluster, from this folder:

    sbatch run_cluster.sh          # P = 4 and 16, N = 64 … 1024, M1/M2/M3, one node

It uses the 16-core account like `../pingpong/run_cluster.sh` and makes
three passes over all sizes: two pinned (rank i on the job's i-th core,
filling one socket before the other) and one unpinned, for comparison
(`RUNS="pinned pinned unpinned"`, about 20 minutes). Results go to
`results/`, which always holds the latest complete run only:

    results/X_P4_pinned1.csv   X_P4_pinned2.csv   X_P4_unpinned1.csv
    results/X_P16_pinned1.csv  X_P16_pinned2.csv  X_P16_unpinned1.csv

The job writes to `results.new/` and replaces `results/` at the end, unless a
run failed. Each CSV starts with a line saying how it was run (job, host,
pinned or not, `mpirun` flags); the log, `slab2pencil.log`, records which core
every rank ran on. `NS=64,128` or `S2P_ARGS="-r grouped"` change the sweep.
The cluster allows one node per job, so these are 1-node numbers, not the
plan's several-nodes setup. (The current `results/` comes from three jobs run
before this layout: pinned1 = job 3961, pinned2 = 3962, unpinned1 = 3963, all
on studgpu-node06.)

Copy `results/` back here, then plot it:

    python3 ../plot.py slab2pencil    # prints the table behind the figures

It writes `../plots/slab2pencil_time_vs_N.png` (total time per method,
mean of the pinned runs), `slab2pencil_breakdown_N256.png` (pack vs
exchange) and `slab2pencil_pinning.png` (unpinned run relative to pinned).

## Options

    -n N,N,...    cube sizes (P must divide N)               default 64
    -m 1,2,3      methods to run                              default all
    -p pr         grid rows (pc = P/pr)                       default √P
    -r cart|grouped   rank → pencil mapping                   default cart
    -s, -w        timed and warm-up runs                      default 50, 10

Elements are 8-byte `double`, as in `Personal/vatsal/src/common.h`. Build with
`make CFLAGS="-O2 -std=c11 -DCOMPLEX_ELEM"` for 16-byte complex double
(the plan's Sweep tab and `Source/`). The `elem_bytes` output column
says which one a result used.

## Output (CSV, one row per method and N)

- `msgs_per_rank`, `bytes_per_rank`: messages and bytes to *other* ranks
  (busiest rank), the inputs the α-β model needs.
- `pack_us`, `exchange_us`, `unpack_us`, `total_us`: median over timed runs of
  the slowest rank's time. `*_ci_lo/hi`: 95% confidence interval of the median.
- `exchange_us` at N=256, P=16 is the number for the sheet's result column.

Before timing, each method runs once on a target filled with NaNs and every
element is checked; the program exits non-zero if anything is wrong.

## Not done yet

- Not yet wired into Person 1's shared harness; `plan_init`, `pack` and
  `run_once` are the pieces to move behind its `redistribute()` API.
- Not yet run on more than one node, so `cross_node_frac` is untested there.
