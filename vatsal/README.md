# Slab z -> y redistribution benchmarks (S01–S04 CPU, G01–G04 GPU)

```
vatsal/
├── Makefile        builds src/ -> bin/
├── src/            C / CUDA sources + common.h, common_gpu.cuh
├── bin/            compiled binaries (git-ignored, `make clean` removes)
├── scripts/        Slurm job scripts (run_s0X.sh, run_g0X.sh) + benchmark_runner.py
└── results/
    ├── benchmark_results.csv   output of benchmark_runner.py
    └── logs/                   Slurm .out/.err files (git-ignored)
```

## Build
```bash
make          # everything
make cpu      # S01–S04 only
make gpu      # G01–G04 only
```

## Run on the cluster
Always submit **from this `vatsal/` directory**:
```bash
sbatch scripts/run_g01.sh          # or run_g02..04, run_s01..04
squeue -u $USER                    # running / queued
sacct -u $USER -S today            # finished jobs
cat results/logs/g01_<jobid>.out   # results
```

Notes:
- GPU scripts use account `dphpc_4gpu` with `--gpus=4` (one GPU per rank).
- The course QoS limits jobs to **1 node**, so the "several nodes" cases
  (S02, S04, G02, G04) currently run on a single node.
- `--mca btl_vader_single_copy_mechanism none` silences the Open MPI CMA
  `Read -1, expected ..., errno = 1` errors on this cluster.

## Sweeps / plots
```bash
python3 scripts/benchmark_runner.py --cases S01 S03 --n-list 128 256 --p 4 8 16
python3 scripts/benchmark_runner.py --plot-only results/benchmark_results.csv
```
