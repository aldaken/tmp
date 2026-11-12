#!/bin/bash
#SBATCH --job-name=bench_s01
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --time=00:10:00
#SBATCH --output=s01_%j.out
#SBATCH --error=s01_%j.err

# Load MPI module if running on a cluster environment (e.g. Euler / Alps)
# module load openmpi   # or intel-oneapi-mpi, mpich

echo "=== Building S01 Benchmark ==="
mpicc -O3 -std=c99 s01_slab_z_to_y.c -o s01_slab_z_to_y -lm

echo "=== Running S01 Benchmark (N=256, P=16, 1 node) ==="
mpirun -np 16 ./s01_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
