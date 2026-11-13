#!/bin/bash
#SBATCH --job-name=bench_s01
#SBATCH --account=dphpc
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/s01_%j.out
#SBATCH --error=results/logs/s01_%j.err

# Submit from the vatsal/ directory:  sbatch scripts/run_s01.sh
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_s01.sh" >&2; exit 1; }

# Load MPI module if running on a cluster environment (e.g. Euler / Alps)
# module load openmpi   # or intel-oneapi-mpi, mpich

echo "=== Building S01 Benchmark ==="
make bin/s01_slab_z_to_y

echo "=== Running S01 Benchmark (N=256, P=16, 1 node) ==="
mpirun -np 16 bin/s01_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
