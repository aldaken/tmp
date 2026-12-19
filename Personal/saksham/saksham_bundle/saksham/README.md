# y-pencil → z-pencil redistribution benchmark (rows P15–P20, B11)

Benchmarks the redistribution of an N × N × N tensor of complex doubles from y-pencils to z-pencils (and, as an
extra case, from 3D blocks to z-slabs) with four methods:

| Method | `--method` | What it does | Binary |
|---|---|---|---|
| M1 | `alltoallv` | manual pack → `MPI_Alltoallv` → manual unpack | `bin/redist_yz` |
| M2 | `p2p` | manual pack → `MPI_Isend`/`MPI_Irecv` per partner → manual unpack | `bin/redist_yz` |
| M3 | `alltoallw` | subarray datatypes + `MPI_Alltoallw`, no manual pack | `bin/redist_yz` |
| M4 | `library` | 2DECOMP&FFT `transpose_y_to_z` (pencil case only) | `bin/redist_yz_lib` |
| M4 | `costa` | COSTA `costa::transform`, same boxes as M1–M3 | `bin/redist_yz_costa` |

`redist_yz_lib` and `redist_yz_costa` also run M1–M3, so a whole comparison can use one binary. Results and figures
are in `../../plots/` (see its README).

## Files

```
src/redist_yz.c       the benchmark (all methods; M4 parts compiled in with -DUSE_2DECOMP / -DUSE_COSTA)
src/decomp_wrap.f90   C-callable wrapper over 2DECOMP&FFT
src/costa_wrap.cpp    C-callable wrapper over COSTA
src/copy_bw.c         memcpy rate per rank (hardware reference)
src/redist_yz_gpu.cu  GPU version (not used in the current results)
scripts/*.sh          Slurm job scripts, one per dataset in ../../cluster_results/eval/
socket/, eval/        rankfiles (which core each rank runs on) and check_bindings.py, used by the job scripts
```

## 1 · Build (on the cluster)

Copy this folder to the cluster (e.g. `~/dphpc/saksham`) and build there; `-march=native` must match the CPU, so
the job scripts rebuild on the compute node.

```
make            # bin/redist_yz (M1-M3), bin/copy_bw, bin/redist_yz_gpu (needs nvcc)
make lib        # bin/redist_yz_lib   (+ M4 = 2DECOMP&FFT), needs the library in DECOMP_DIR
make costa      # bin/redist_yz_costa (+ M4 = COSTA),       needs the library in COSTA_DIR
```

The libraries are installed once, into `~/opt` (the Makefile's default paths):

```
# 2DECOMP&FFT v2.2.0 (double precision is the default)
git clone --depth 1 --branch v2.2.0 https://github.com/2decomp-fft/2decomp-fft.git
cmake -S 2decomp-fft -B 2decomp-fft/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/opt/2decomp-fft
cmake --build 2decomp-fft/build -j 8 && cmake --install 2decomp-fft/build

# COSTA (without ScaLAPACK)
git clone --depth 1 https://github.com/eth-cscs/COSTA.git
cmake -S COSTA -B COSTA/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/opt/costa \
      -DCOSTA_SCALAPACK=OFF -DCMAKE_CXX_COMPILER=mpicxx
cmake --build COSTA/build -j 8 && cmake --install COSTA/build
```

Other install locations: `make lib DECOMP_DIR=...`, `make costa COSTA_DIR=...`.

## 2 · Run one measurement

Inside a Slurm job (the course account needs `--gpus=4` to get 16 cores):

```
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"   # same MPI flags as the team
export OMP_NUM_THREADS=1                                          # COSTA uses OpenMP; one thread per rank

mpirun $F --rankfile eval/rankfiles/half_p16 -np 16 bin/redist_yz \
    --case ypencil_zpencil --method alltoallw -N 256 --pgrid 4,4 --csv results.csv

mpirun $F --rankfile eval/rankfiles/half_p16 -np 16 bin/redist_yz_lib   --case ypencil_zpencil --method library -N 256 --pgrid 4,4
mpirun $F --rankfile eval/rankfiles/half_p16 -np 16 bin/redist_yz_costa --case ypencil_zpencil --method costa   -N 256 --pgrid 4,4
```

| Option | Meaning | Default |
|---|---|---|
| `--case` | `ypencil_zpencil` or `block_zslab` | required |
| `--method` | `alltoallv`, `p2p`, `alltoallw`, `library`, `costa` | required |
| `-N` | tensor size (N³ complex doubles); must be divisible by the grid | required |
| `--pgrid px,pc` | pencil grid, px × pc = P; each rank exchanges with pc − 1 partners | near-square |
| `--grid gx,gy,gz` | 3D block grid (block case) | near-cubic |
| `--warmup`, `--iters` | untimed and timed repetitions | 10, 50 |
| `--id`, `--placement` | labels written to the CSV | empty |
| `--csv`, `--raw` | append the summary line / every timed run | none |
| `--setup FILE` | append the one-off setup time (M3 datatypes, M4 init or layout setup) | none |

**Placement.** Pin every rank with a rankfile, otherwise the OS moves ranks and results vary by up to 80%:

| Rankfile | Placement |
|---|---|
| `eval/rankfiles/half_pP` | ranks 0 … P/2−1 on socket 0, P/2 … P−1 on socket 1 (used for the main figures) |
| `socket/rankfiles/P15_together` | each M1–M3 exchange group ({0,4,8,12}, …) on one socket |
| `socket/rankfiles/P17_together` | each 2DECOMP&FFT exchange group ({0,1,2,3}, …) on one socket |
| `eval/rankfiles/p1_s0`, `p4_s0` | 1 or 4 ranks on socket 0 |

Add `--report-bindings` to `mpirun` and pipe its output into `python3 socket/check_bindings.py <rankfile>.plan`
to confirm every rank's socket (the job scripts do this for every run).

**Output.** Each run prints and appends one line in the format of `emit_csv()` in the team's `common.h`:
`id,case,method,N,P,from_grid,to_grid,placement,nodes,iters,pack_us,exchange_us,unpack_us,total_us,...,correct,...`.
Times are the slowest rank per run, median over the timed runs, with 95% confidence intervals. `correct` is `yes`
only if every element of every rank's output equals its expected value. M3 and M4 report their whole call as
`exchange_us` (pack and unpack 0).

## 3 · Reproduce the datasets

Submit from this folder (`mkdir -p eval/logs` first). Each script writes into `eval/` on the cluster, checks every
binding, and the result goes into the `cluster_results/` folder shown:

| Script | Data | Writes on the cluster | Copy into `cluster_results/` |
|---|---|---|---|
| `scripts/eval_consec_vs_tog.sh` | M1–M4 (2DECOMP&FFT), P = 16, N = 16–512, half/half and "together" | `eval/job_<id>/`, `eval/cmp_<id>/` | `2decomp/vary_N/`, `2decomp/vary_N_together/` |
| `scripts/eval_psweep.sh` | M1–M4 (2DECOMP&FFT), N = 512, P = 2, 4, 8, 16, half/half | `eval/psweep_<id>/` | `2decomp/vary_P/` |
| `scripts/eval_costa.sh` | M1–M3 + COSTA, both of the above | `eval/costa_<id>/vary_N/`, `vary_P/` | `costa/vary_N/`, `costa/vary_P/` |
| `scripts/costa_check.sh` | COSTA correctness on all grids, small N | log only | `costa/correctness_check/` |
| `scripts/eval_job.sh` | M1–M4 (2DECOMP&FFT), "together", P = 1, 4, 16, memcpy reference | `eval/job_<id>/` | `archive/together_run1/` (and `_run2/`) |

```
sbatch scripts/eval_costa.sh       # quick test of eval_job.sh: QUICK=1 sbatch scripts/eval_job.sh
```

Copy the CSVs (and the job log from `eval/logs/`, renamed `job_<id>.out`) into the folder shown, then run
`python Personal/saksham/plots/make_plots.py` from the project folder. See `../../cluster_results/README.md` for the layout.
