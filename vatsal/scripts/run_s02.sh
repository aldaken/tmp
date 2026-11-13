#!/bin/bash
#SBATCH --job-name=bench_s02
#SBATCH --account=dphpc
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/s02_%j.out
#SBATCH --error=results/logs/s02_%j.err

# Submit from the vatsal/ directory:  sbatch scripts/run_s02.sh
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_s02.sh" >&2; exit 1; }

# S02: Multi-node placement (e.g., 2 nodes x 8 ranks or 4 nodes x 4 ranks = 16 ranks)
# Method: M1 Alltoall(v) + manual pack
# Evaluates network/interconnect cost across nodes vs intra-node S01

echo "=== Building S02 Executable ==="
make bin/s02_slab_z_to_y

echo "=== Running S02 Benchmark (N=256, P=16, Several nodes: $SLURM_NNODES nodes) ==="
mpirun -np 16 bin/s02_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
