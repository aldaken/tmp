#!/bin/bash
#SBATCH --job-name=bench_sweep
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --gpus=4
#SBATCH --time=00:45:00
#SBATCH --output=results/logs/sweep_%j.out
#SBATCH --error=results/logs/sweep_%j.err

# Full sweep of all 8 cases (S01-S04 CPU, G01-G04 GPU) + plots.
# Submit from the vatsal/ directory:  sbatch scripts/run_sweep.sh
# Course QoS caps jobs at 1 node / 20 CPUs / 4 GPUs, so S02/S04/G02/G04
# ("several nodes") also run on one node here.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_sweep.sh" >&2; exit 1; }

N_LIST="64 128 256 512"
CSV=results/benchmark_results.csv

make -j8

nvidia-smi -L

echo "=== CPU cases: P = 1 2 4 8 16 ==="
python3 scripts/benchmark_runner.py --cases S01 S02 S03 S04 \
    --n-list $N_LIST --p 1 2 4 8 16 --output "$CSV" --no-plot

echo "=== GPU cases: P = 1 2 4 (one GPU per rank) ==="
python3 scripts/benchmark_runner.py --cases G01 G02 G03 G04 \
    --n-list $N_LIST --p 1 2 4 --output "$CSV" --append --no-plot

echo "=== Plots ==="
python3 scripts/benchmark_runner.py --plot-only "$CSV" --plot-dir results/plots
