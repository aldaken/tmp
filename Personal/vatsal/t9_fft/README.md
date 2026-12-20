# T9 and T10: our own distributed 3D FFT, and the FFT of data that starts on one rank

A complete 3D FFT, forward and backward, built from oneMKL's local FFTs (sequential, one thread per rank) and
the transposes of the unified engine ([Source/](../../../Source/), methods M1-M3). Complex double, x fastest
in memory, then y, then z; both directions unscaled, as the library drivers in [fft/](../../../fft/).

| File | Contents |
|---|---|
| `fft3d.c` | the FFT: pipelines, checks, timing, CSV |
| `boxplan.h` | transposes the engine has no case for, built from boxes: the reverse transposes and the block output |
| `test.sh` | correctness matrix on small shapes (`make test`) |
| `submit.sh` | the T9 sweep: one or more Slurm jobs through `jobs/run_list.sbatch` |
| `t10_submit.sh` | the T10 sweep (data on rank 0) |
| `analyze.py` | the result tables of T9 and T10, and T10's break-even N |

## The two decompositions

| `--decomp` | forward | backward |
|---|---|---|
| `slab` (1 × P) | xy-FFT on z-slabs → `slab_zy` → z-FFT on y-slabs | z-FFT → y-slabs to z-slabs → xy-FFT |
| `pencil` (pr × pc) | x-FFT on x-pencils → `pencil_xy` → y-FFT → `ypencil_zpencil` → z-FFT on z-pencils | z-FFT → z to y → y-FFT → y to x → x-FFT |

`--io` chooses where the input comes from and where the output goes; the stages it adds use
`--io-method` (default: `--method`):

| `--io` | before the FFT | after it |
|---|---|---|
| `native` | – | – |
| `block` | blocks → first layout | last layout → blocks |
| `root` (T10) | rank 0 → first layout | last layout → rank 0 |
| `root-slab` (T10) | rank 0 → z-slabs [→ x-pencils, `slab_xpencil`] | last layout → z-slabs → rank 0 |

With `--io block`, the input and the output are 3D blocks on the same grid (`--grid gx,gy,gz`, default as
in Source/: 2×2×4 at P = 16). An extra transpose then comes first (`block_zslab` or `block_xpencil` from
Source/) and last (z-pencils or y-slabs to blocks, built from boxes); the backward FFT uses the same steps
in reverse. With `--io native`, the forward FFT starts in z-slabs or x-pencils and ends in y-slabs or
z-pencils, the layouts of the library drivers of T11.

- **Pencil grids:** `--pr a --pc b`, every factorization of P, including 1 × P (the x- and y-pencils are
  then z-slabs and `pencil_xy` is a local copy) and P × 1. Default: as square as possible, pr ≤ pc.
  Both pencil transposes get the same explicit grid (their defaults in Source/ differ).
- **Reverse transposes:** Source/ has none. `reverse_plan_create` (boxplan.h) builds a plan with the
  source and destination boxes of the forward plan swapped, on the same exchange communicator; the
  engine (`redist_build_exchange_plan`) then packs, exchanges and unpacks exactly as for its own cases.
  This works the same way as `shared_plan_create` in `Personal/saksham/t12_replication/replication.h`.
- **Local FFTs:** x and z are each one batched oneMKL call over the whole local box; y on a y-pencil is one
  batched call per z-plane (the y-lines of different planes are not at a constant distance); xy on a
  z-slab is one batched 2D call. The first FFT reads the input and writes to a work buffer, so the input
  is kept; all others work in place.
- **Buffers:** input, output, backward result and two work buffers, each in `--rot-k` sets (buffer
  rotation as in common.h; 1 set for the T9 shapes). A work buffer is as large as the largest box written
  to it, so with `--io root` only rank 0's input, output and backward result hold the whole tensor.
- **Rank 0's layout** (`root`): rank 0's box is the whole tensor, every other rank's box is empty. For the
  engine this is just another pair of box lists, so M1-M3 distribute and collect with the same code as
  every transpose: M1 packs on rank 0 and calls `MPI_Alltoallv` (only rank 0's counts are nonzero), M2
  sends one message per rank, M3 one subarray datatype per rank.
- **T8's shared-memory window** (`--io-method shm`, root modes only): the steps to and from rank 0 use
  Source/'s `shm` method (`shm.c`). Rank 0's whole tensors live in MPI-3 shared-memory windows, and every
  rank copies its own box out of rank 0's input, or into rank 0's output, all at the same time; one node
  only. `shm_plan_create` (boxplan.h) builds such a stage from any layout, like the box plans. Rank 0's
  input, output and backward result are the sets of three windows. The forward output is also the
  backward input, so the backward's first stage uses the window of the forward's last stage. With
  `root-slab`, the slab transposes in between (`slab_in`, `slab_out`) use `--method`. As in T8, the whole
  copy counts as exchange time.

## Checks (before anything is timed)

1. **Boxes**, on every rank: every transpose starts from the box the previous stage ended in. Examples are
   the y-pencils that `pencil_xy` writes and `ypencil_zpencil` reads, the block boxes of the input and the
   output, and the backward FFT ending in the forward FFT's input layout. If any differ, the run stops.
2. **Plane wave**, as in `fft/fft_bench.c`: the forward result must be Nx·Ny·Nz at one point and 0
   elsewhere, and backward(forward(in)) = Nx·Ny·Nz · in; limit 1e-9 · Nx·Ny·Nz. A wrong run is
   written with `correct=NO` and not timed, and the program exits with code 2.
3. **Error against a P = 1 run** (`--ref DIR`): pseudo-random input, forward and backward separately, against
   the result of a P = 1 run of the same decomposition (written by `--write-ref`). Two numbers per
   direction: max |a − ref| / max |ref| and ‖a − ref‖₂ / ‖ref‖₂. Written to the stages CSV.

`make test` runs `test.sh`. It covers two shapes (32×16×48 and 16×32×32), P = 1, 2, 4, 8, 16, every grid,
alltoallv, p2p and alltoallw, and all four `--io` modes; plus the root modes with `--io-method alltoallw`
and `shm` (P = 1, 4, 8; shm also with `--rot-k 3`), and checks that `shm` is refused outside the root
modes: 514 runs plus 9 checks of wrong builds and refused options (523 in all), ranks oversubscribed. Every run
must pass the plane-wave check, give two `correct=yes` rows and stay within 1e-12 of the P = 1 run. A
build with one deliberately wrong output value (`fft3d_broken`) must be reported as wrong (slab and
pencil; native, root, and root with shm).

## Build and run

```bash
source tools/env.sh
make -C Personal/vatsal/t9_fft

# one run by hand (inside a job; the halves placement as in jobs/run_list.sbatch)
mpirun --map-by ppr:8:socket --bind-to core -np 16 Personal/vatsal/t9_fft/fft3d \
    --decomp pencil --pr 2 --pc 8 --method p2p --io native -N 256 -v

# correctness matrix (inside a small job: 4 cores are enough)
sbatch --account=dphpc --ntasks=4 --time=00:40:00 \
    --wrap "bash -c 'source tools/env.sh && Personal/vatsal/t9_fft/test.sh'"

# the sweep: look at the runs and the cost first, then submit
DRY=1 Personal/vatsal/t9_fft/submit.sh
Personal/vatsal/t9_fft/submit.sh             # JOBS=3 for all three jobs at once
```

Options: `--decomp slab|pencil`, `--method alltoallv|p2p|alltoallw`, `--pr`/`--pc`,
`--io native|block|root|root-slab`, `--io-method alltoallv|p2p|alltoallw|shm` (shm: root modes only),
`--grid gx,gy,gz`, `--stages FILE`, `--ref DIR`, `--write-ref` (P = 1 only), `--ref-only` (checks and
reference only, no timing), and common.h's (`-N`, `--Nx/--Ny/--Nz`, `--iters`, `--warmup`,
`--group-size`, `--rot-k`, `--id`, `--csv`, `--raw`, `--placement`, `-v`).

## Sweep

`submit.sh` defaults, per job:
- **Shapes and P:** 512³, 2048×256×256 and 1024×1024×128 at P = 16.
- **Native input/output:** slab and pencil on every grid (1×16, 2×8, 4×4, 8×2, 16×1), with all three
  methods.
- **Block input/output:** the same decompositions with alltoallv only.

That is 24 configurations per shape. Each one does 20 timed runs after 3 warm-ups, in 5 groups of 4.
The first job also writes the P = 1 references (`/scratch/users/$USER/t9_ref`, 2 GiB per file, 12 files).
`DRY=1` prints the runs and the estimated GPU-hours.

The sweep uses fewer runs than common.h's 100 + 20 and T11's 60 + 5, because of the budget: at P = 16
only `dphpc_4gpu` gives a full node, and 1 h of job time costs 4 GPU-hours.

## T10 sweep

`t10_submit.sh` measures N = 16-512 (cubes) at P = 2, 4, 8 and 16:
- **Decompositions:** slab and pencil (default grid).
- **`--io` modes:** `root`, `root-slab`, and `native`, which gives the FFT alone for comparison.
- **Methods:** M3 for the FFT (`METHOD`; the fastest in T9, job 18108); each of `IO_METHODS` (default `alltoallv shm`) for the distribution and
  collection.
- **Runs:** 100 + 20 up to N = 256, 20 + 3 at N = 512 (T5's protocol).

The comparison with the FFT on rank 0 alone comes from T5 (`Results/T5.csv`, 1 and 16 threads). The
break-even N for each P and route is where `total_us` of `root` or `root-slab` drops below T5's time.
`DRY=1` prints the runs and the cost; `NS`, `PS`, `IOS`, `IO_METHODS` narrow the sweep.

## Output

- `Results/T9.csv` (T10: `T10.csv`): common.h's format, two rows per configuration (`fft_slab_fwd/bwd`,
  `fft_pencil_fwd/bwd`, as T11's library rows). `method` is `ours-<method>[-<io>][-io_<io-method>]`, e.g.
  `ours-alltoallv`, `ours-alltoallv-block`, `ours-alltoallv-root-slab-io_p2p`; `from_grid`/`to_grid` are
  `root` for the root modes;
  `pr`/`pc` give the grid. pack, exchange and unpack are summed over all transposes of one direction, and
  `max_bytes_per_rank` counts the data that leaves each rank (the largest value over the ranks).
- `Results/T9_stages.csv`: one row per configuration and direction. It gives the median over the runs of
  the slowest rank's time for each stage: `io_in`, `io_in2` (the input stages), `fft1`, `tr1`, `fft2`,
  `tr2`, `fft3`, then `io_out` and `io_out2`, with `stages` naming them in order (e.g.
  `root_in;slab_in;fft_x;…;slab_out;root_out`). Stage medians need not add up to `total_us`.
  The last columns are the plane-wave error and the two errors against P = 1.
- `Results/raw/T9.csv`: every timed run.

## Analysis

```bash
python3 Personal/vatsal/t9_fft/analyze.py          # T9 and T10, from Results/
python3 Personal/vatsal/t9_fft/analyze.py t10      # only T10 (--results DIR, --no-write)
```

Prints markdown tables (paste them into the results below and into the report) and writes
`Results/T10_breakeven.csv`. It needs only the Python standard library. The statistics are T13's (the
median over the jobs, with errors combined from each job's spread and the spread between jobs). Shapes
are told apart by Nx, Ny and Nz, because all three T9 shapes have N = 512.

- **T9**, per shape and P, forward and backward:
  - the time of slab and of every pencil grid with M1, M2 and M3, and the fastest of them;
  - the cost of block input/output (M1);
  - the best library of T11 (`Results/T11.csv`) for slabs and pencils, against our best;
  - where the time goes for M1 (local FFTs, transposes, block input/output);
  - the largest plane-wave error and error against P = 1.
- **T10**, per P:
  - the time against N for `native`, `root` and `root-slab`, next to T5 (`Results/T5.csv`, every thread
    count found);
  - the break-even N against each T5 thread count: the smallest measured N from which distributing,
    the FFT and collecting together beat T5 at every larger measured N;
  - where the time goes (distribute, FFT, collect).

Figures are made by T13 (`analysis/plot.py`, person F), which draws every figure of the report.

## Results

All runs passed their checks, on 1080 Ti nodes (studgpu-node06 and node10). Full tables:
`python3 Personal/vatsal/t9_fft/analyze.py`. The runs are fewer than the protocol asks for: see
"Reductions for T9 and T10" in [WORKPLAN.md](../../../WORKPLAN.md).

| Job | What | Wall time | GPU-h |
|---|---|---|---|
| 18108 | T9: 3 shapes × slab and every pencil grid × M1–M3, block I/O with M1 | 1.18 h | 4.7 |
| 18130 | T10: `root`, `root-slab` at P = 4, 16, N = 16–512 | 1.23 h | 4.9 |
| 18131 | T10: `root`, `root-slab` at P = 2, 8, N = 16–256 | 0.59 h | 2.3 |
| 18132 | T9: 512³ again, block I/O with M3; T10: `native` at P = 4, 16 | 0.62 h | 2.5 |

### T9 (P = 16)

Fastest per shape, forward / backward, in ms. Ours with M3; the pencil FFT on its best grid. Libraries
from T11, T5 is oneMKL on one rank.

| shape | ours slab | ours pencil | best library slab | best library pencil | T5 16 threads | T5 1 thread |
|---|---|---|---|---|---|---|
| 512³ | 593 / 530 | 625 / 575 (8×2) | 767 / 726 | 892 / 859 | 449 / 430 | 4885 / 5057 |
| 1024×1024×128 | 514 / 532 | 534 / 560 (4×4) | 720 / 727 | 832 / 833 | 505 / 512 | 4302 / 4238 |
| 2048×256×256 | 572 / 563 | 626 / 590 (8×2) | 711 / 697 | 840 / 838 | 439 / 441 | 4047 / 4575 |

- **Method:** M3 is fastest everywhere: 16–19% less time than M1 for slabs, 26–38% for pencils. M2 is
  close to M1. M3 sends the boxes as subarray datatypes, which probably saves the pack/unpack copies.
- **Decomposition:** slab beats the best pencil grid by 4–9%; the grids are within 10% of each other.
- **Where the time goes** (512³, M1): slab 59–64% local FFTs, 36–41% transposes; pencil 41–52% local
  FFTs, 48–59% transposes.
- **Block I/O:** +33–68% with M1, +20–47% with M3.
- **Libraries:** ours is 1.24–1.40× faster than the best library slab FFT and 1.34–1.56× faster than
  the best library pencil FFT.
- **One rank:** 7.1–9.5× faster than one thread, but 1.02–1.32× slower than 16 threads.
- **Errors:** identical to the P = 1 run (error 0); plane-wave error ≤ 2.1e-7.

### T10 (data on rank 0)

Smallest measured N from which distributing + FFT + collecting beats oneMKL on rank 0 with **one
thread** (slab FFT, forward), and the speedup at the largest measured N. Direct = `root`, slab route =
`root-slab`.

| P | largest N | shm, direct | shm, slab route | M1, direct | M1, slab route |
|---|---|---|---|---|---|
| 2 | 256 | 128 (1.3×) | 128 (1.1×) | > 256 (0.6×) | > 256 (0.6×) |
| 4 | 512 | 64 (3.0×) | 64 (2.5×) | 512 (1.4×) | 512 (1.1×) |
| 8 | 256 | 32 (4.4×) | ≤ 16 (3.1×) | 256 (1.2×) | 256 (1.0×) |
| 16 | 512 | 32 (7.6×) | 32 (5.8×) | 128 (1.8×) | 256 (1.5×) |

- **Against 16 threads** distributing never pays off: at best 0.70× (P = 16, N = 512, direct, shm:
  644 ms against 449 ms). Even `native` (data already distributed, 621 ms) is slower.
- **shm vs M1:** at the largest N, distributing and collecting take 20–30% of the time with shm and
  50–80% with M1.
- **Routes:** the direct route is faster from N = 64 on (by 32% at P = 16, N = 512); the slab route wins
  only for N ≤ 32 at P ≥ 4.
- **Pencil** FFTs follow the same pattern, slower in almost every case. The backward FFT gives the same
  break-even N to within one size step.
