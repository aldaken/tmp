# T9: our own distributed 3D FFT

A complete 3D FFT, forward and backward, built from oneMKL's local FFTs (sequential, one thread per rank) and
the transposes of the unified engine ([Source/](../../../Source/), methods M1-M3). Complex double, x fastest
in memory, then y, then z; both directions unscaled, as the library drivers in [fft/](../../../fft/).

| File | Contents |
|---|---|
| `fft3d.c` | the FFT: pipelines, checks, timing, CSV |
| `boxplan.h` | transposes the engine has no case for, built from boxes: the reverse transposes and the block output |
| `test.sh` | correctness matrix on small shapes (`make test`) |
| `submit.sh` | the sweep: one or more Slurm jobs through `jobs/run_list.sbatch` |

## The two decompositions

| `--decomp` | forward | backward |
|---|---|---|
| `slab` (1 × P) | xy-FFT on z-slabs → `slab_zy` → z-FFT on y-slabs | z-FFT → y-slabs to z-slabs → xy-FFT |
| `pencil` (pr × pc) | x-FFT on x-pencils → `pencil_xy` → y-FFT → `ypencil_zpencil` → z-FFT on z-pencils | z-FFT → z to y → y-FFT → y to x → x-FFT |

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
  rotation as in common.h; 1 set for the T9 shapes).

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
alltoallv, p2p and alltoallw, and native and block input/output: 240 runs, ranks oversubscribed. Every run
must pass the plane-wave check, give two `correct=yes` rows and stay within 1e-12 of the P = 1 run. A
build with one deliberately wrong output value (`fft3d_broken`) must be reported as wrong, both for slab
and pencil.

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

Options: `--decomp slab|pencil`, `--method alltoallv|p2p|alltoallw`, `--pr`/`--pc`, `--io native|block`,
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

## Output

- `Results/T9.csv`: common.h's format, two rows per configuration (`fft_slab_fwd/bwd`,
  `fft_pencil_fwd/bwd`, as T11's library rows). `method` is `ours-<method>` or `ours-<method>-block`;
  `pr`/`pc` give the grid. pack, exchange and unpack are summed over all transposes of one direction, and
  `max_bytes_per_rank` counts the data that leaves each rank (the largest value over the ranks).
- `Results/T9_stages.csv`: one row per configuration and direction. It gives the median over the runs of
  the slowest rank's time for each stage: `io_in` (block → first layout), `fft1`, `tr1`, `fft2`, `tr2`,
  `fft3` and `io_out`, with `stages` naming them in order. Stage medians need not add up to `total_us`.
  The last columns are the plane-wave error and the two errors against P = 1.
- `Results/raw/T9.csv`: every timed run.
