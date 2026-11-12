#!/bin/bash
#SBATCH --job-name=bench_s04
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:10:00
#SBATCH --output=s04_%j.out
#SBATCH --error=s04_%j.err

# S04: Multi-node placement (e.g., 2 nodes x 8 ranks or 4 nodes x 4 ranks = 16 ranks)
# Method: M2 Isend/Irecv + manual pack
# Evaluates Point-to-Point non-blocking across nodes vs Collective Alltoall (S02)

echo "=== Building S04 Executable ==="
mpicc -O3 -std=c99 s04_slab_z_to_y.c -o s04_slab_z_to_y -lm

echo "=== Running S04 Benchmark (N=256, P=16, Several nodes: $SLURM_NNODES nodes) ==="
mpirun -np 16 ./s04_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
