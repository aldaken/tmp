# T11 library FFTs: how to run and analyse

The full distributed 3D FFT with three libraries (`WORKPLAN.md`, T11): heFFTe, 2DECOMP&FFT and the
oneMKL Cluster FFT. The drivers (`fft/`) and the submit script (`jobs/fft_submit.sh`) are Leo's (T4)
and are on `main`. This folder only adds the analysis.

## 1. Run (on the cluster)

```bash
git pull                                          # main has fft/ and jobs/fft_submit.sh
tools/install.sh download                         # once, login node: download the pinned packages
sbatch tools/install.sh                           # once: build oneAPI/MKL, heFFTe, 2DECOMP&FFT, COSTA + checks
source tools/env.sh
make -C fft
courses                                           # hours left on dphpc_4gpu

DRY=1 ITERS=100 WARMUP=20 jobs/fft_submit.sh      # the runs and the cost; submits nothing
ITERS=100 WARMUP=20 jobs/fft_submit.sh            # one job per shape -> Results/T11.csv
```

`jobs/fft_submit.sh` (see its header) runs, for each shape (512³, 2048×256×256, 1024×1024×128)
and P:

- **heFFTe:** slab, and pencil on the squarest grid, with its defaults (alltoallv, pencils, reorder),
  then one option changed at a time. Pencil also on the other grids. `FULL=1` runs all 16 option
  combinations instead.
- **2DECOMP&FFT:** slab (1 × P) and every pencil grid.
- **MKL Cluster FFT:** slab, with and without the transposed output.

### Status

One job per shape is done at P = 16 with 60 + 5 runs, all correct: 512³ (Leo, job 17186), 2048×256×256
(17888) and 1024×1024×128 (17889), in `Results/T11.csv`. The 512³ job used 6 buffer sets
(`rot_k`) and another node; the other two used 1, after the rotation rule in `common.h` changed. So do
not compare times between 512³ and the other shapes. No repeat jobs are planned: these are the final runs,
and the report must say "one job per configuration".

### Budget: decide before submitting

The script defaults to 60 timed and 5 warm-up runs, while the workplan says 100 and 20; pass
`ITERS=100 WARMUP=20` to follow the workplan. Estimates from `DRY=1` (the 16-core account bills
4 GPU-hours per hour of job time; budget 50 h):

| Setting | GPU-hours, one job per shape | × 3 jobs (workplan) |
|---|---|---|
| P = 16, 60 + 5 runs (script default) | 9 | 27 |
| P = 16, 100 + 20 runs | 15 | 45 |
| P = 16, 100 + 20 runs, `FULL=1` | 36 | 108 |
| P = 4, 8, 16, 100 + 20 runs | 102 | 306 |

"3 jobs" is ambiguous: the script's header reads the workplan's "3 jobs" as one job per shape,
while section 1 of `WORKPLAN.md` asks for 3 jobs per configuration (the right column). Settle this
with Leo and the team first.

P = 16 alone with the workplan's protocol and 3 jobs already uses about 45 of 50 GPU-hours, and T12
needs about 12 more (`../t12_replication/`). Options to agree with the team:

- fewer repetitions (`ITERS=60 WARMUP=5`, Leo's default) for the option sweep, the full protocol only
  for the best configuration of each library;
- 3 jobs only for the best configurations, 1 job for the rest;
- P = 4 and 8 only for the best configuration of each library (`PS="4 8"` with a reduced list).

## 2. Analyse (anywhere with Python 3, numpy and matplotlib)

```bash
python3 Personal/saksham/t11_library_fft/analyze_t11.py               # Results/T11.csv -> Results/plots/T11/
python3 Personal/saksham/t11_library_fft/analyze_t11.py --direction bwd
python3 Personal/saksham/t11_library_fft/analyze_t11.py --csv other.csv --out some/folder
```

| Output | Question it answers |
|---|---|
| `t11_summary.md` | Best configuration of each library per shape, P, decomposition and direction, and how far each one is from the fastest; every heFFTe option against the defaults; 2DECOMP&FFT per grid |
| `t11_best.png` | Which library is fastest, for slab and for pencil? (largest P) |
| `t11_scaling.png` | How does each library scale with P? (only if several P were run) |
| `t11_heffte_options.png` | Which heFFTe option helps or hurts, and by how much? |
| `t11_2decomp_grids.png` | Which process grid is best for 2DECOMP&FFT? |

A point is the median over the jobs, and the whiskers go from the fastest to the slowest job. Runs
with `correct != yes` are dropped with a warning.

**Our own FFT** is the fourth series ("Our slab FFT"), read from `Results/T12_fft.csv`: the normal version of
`../t12_replication/slab_fft.c` with the split `xy_z`, which has the same input and output layout as the library
slabs. It is not the T9 pipeline, and has no pencil and no backward version. For 2048x256x256 and 1024x1024x128 it
ran on the same node model and with the same settings as the libraries (60 + 5 runs, 1 buffer set); for 512^3 the
libraries used 6 buffer sets and another node. When T9 has results, add its rows in `library_of`.
