#!/bin/bash
#SBATCH --job-name=bench_s03
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/s03_%j.out
#SBATCH --error=results/logs/s03_%j.err

# Submit from the vatsal/ directory:  sbatch scripts/run_s03.sh
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_s03.sh" >&2; exit 1; }

# S03: 1 node, Method M2 (Isend/Irecv + manual pack)
# Evaluates Point-to-Point non-blocking vs Collective Alltoall (S01)

echo "=== Building S03 Executable ==="
make bin/s03_slab_z_to_y

echo "=== Running S03 Benchmark (N=256, P=16, 1 node) ==="
mpirun -np 16 bin/s03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
