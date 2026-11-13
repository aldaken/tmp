#!/bin/bash
#SBATCH --job-name=bench_s04
#SBATCH --account=dphpc
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/s04_%j.out
#SBATCH --error=results/logs/s04_%j.err

# Submit from the vatsal/ directory:  sbatch scripts/run_s04.sh
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_s04.sh" >&2; exit 1; }

# S04: Multi-node placement (e.g., 2 nodes x 8 ranks or 4 nodes x 4 ranks = 16 ranks)
# Method: M2 Isend/Irecv + manual pack
# Evaluates Point-to-Point non-blocking across nodes vs Collective Alltoall (S02)

echo "=== Building S04 Executable ==="
make bin/s04_slab_z_to_y

echo "=== Running S04 Benchmark (N=256, P=16, Several nodes: $SLURM_NNODES nodes) ==="
mpirun -np 16 bin/s04_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
