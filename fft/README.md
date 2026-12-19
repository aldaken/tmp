# Library FFT drivers (T4, run in T11)

Three programs time a full 3D complex FFT (forward and backward) with one library each, using the same input,
check, timing protocol and CSV format ([fft_bench.c](fft_bench.c), [common.h](../common.h)).

| Program | Library | Decompositions | Options |
|---|---|---|---|
| `heffte_fft` | heFFTe 2.4.1, MKL backend | `--decomp pencil` (grid `--pr x --pc`), `slab` | `--algo alltoall\|alltoallv\|p2p\|p2p_plined`, `--pencils 0\|1`, `--reorder 0\|1` |
| `decomp_fft` | 2DECOMP&FFT 2.2.0, MKL backend | `--decomp pencil` (`p_row = --pr`, `p_col = --pc`), `slab` | – |
| `cdft_fft` | oneMKL Cluster FFT | slab only | `--transpose 1\|0` |
| `mkl_fft` | oneMKL, **one rank** (T5 baseline) | none: the whole array | `--threads T` (OpenMP, default 1) |

Layouts as in T9: **pencil** = x-pencils in, z-pencils out on `pr x pc`; **slab** = z-slabs in, y-slabs out (one global
transpose; `cdft_fft --transpose 0` returns z-slabs instead, with a second transpose). Without `--pr/--pc` the grid is
as square as possible.

## Build and run

The libraries come from `tools/install.sh` (see [tools/README.md](../tools/README.md)).

```bash
source tools/env.sh
make -C fft
mpirun -np 16 fft/heffte_fft --decomp pencil -N 512 --pr 4 --pc 4 --algo p2p --id T11 --csv Results/T11.csv
mpirun -np 16 fft/decomp_fft --decomp slab --Nx 2048 --Ny 256 --Nz 256 --csv Results/T11.csv
mpirun -np 16 fft/cdft_fft --Nx 1024 --Ny 1024 --Nz 128 --csv Results/T11.csv
```

The other options are common.h's: `-N` or `--Nx --Ny --Nz`, `--iters` (100), `--warmup` (20), `--rot-k`, `--id`,
`--csv`, `--raw`, `--placement`, `-v` (print the check).

## What is measured

- Input: a plane wave whose FFT is known exactly. Before timing, every run checks the forward result and the
  round trip. A wrong run gets `correct=NO`, is not timed, and the program exits with an error.
- Forward and backward are timed separately, each starting from a barrier; the time of a run is the maximum
  over the ranks. Buffer rotation as in common.h, by the total size (the three T9 shapes count as 512^3).
- CSV: one row per direction, case `fft_<pencil|slab>_<fwd|bwd>`, method e.g. `heffte-p2p-pencils-reorder`,
  `2decomp`, `mkl-cdft`; `from_grid`/`to_grid` give the layouts. `N` is the cube root of the number of elements
  (512 for all three T9 shapes); the shape itself is in `Nx`, `Ny`, `Nz`. Only `total_us` is measured (the libraries do not
  expose their stages), so `pack_us`, `exchange_us` and `unpack_us` are 0 and the message counts are -1.
- MKL's Cluster FFT overwrites its input: that input set is restored after each run, outside the timing.
- Memory: from N = 256 on (and for the T9 shapes) there is one buffer set; 512^3 then takes about 6 GiB of buffers
  over all ranks (input, output, backward result), plus the library's own workspace.
  If a node runs out, lower `--rot-k`.

## Single-rank baseline (T5)

`fft/mkl_fft` runs the whole FFT on one rank with threaded oneMKL (case `fft_serial_fwd/_bwd`, method
`mkl-<T>t`). It is the reference for every speedup. `jobs/run_list.sbatch` gives a run with `--threads T`
T cores (`--map-by slot:PE=T`) and pins one OpenMP thread per core (`OMP_PLACES=cores`,
`OMP_PROC_BIND=close`); started by hand, do the same, or the threads share one core.

```bash
DRY=1 jobs/t5_submit.sh                  # runs and estimated GPU-hours
jobs/t5_submit.sh                        # job 1: everything, 16 threads and 1 thread
ONE_THREAD_MAX=256 jobs/t5_submit.sh     # jobs 2 and 3: 1 thread only up to N=256
```

Protocol: 20 + 100 runs up to N=256; 3 + 20 from N=512 (and the T9 shapes); 1 + 10 for N=1024; always
5 groups (`--group-size`). Results in `Results/T5.csv`.
