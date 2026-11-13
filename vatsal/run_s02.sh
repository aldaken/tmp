#!/bin/bash
#SBATCH --job-name=bench_s02
#SBATCH --nodes=2
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=8
#SBATCH --time=00:10:00
#SBATCH --output=s02_%j.out
#SBATCH --error=s02_%j.err

# S02: Multi-node placement (e.g., 2 nodes x 8 ranks or 4 nodes x 4 ranks = 16 ranks)
# Method: M1 Alltoall(v) + manual pack
# Evaluates network/interconnect cost across nodes vs intra-node S01

echo "=== Building S02 Executable ==="
mpicc -O3 -std=c99 s02_slab_z_to_y.c -o s02_slab_z_to_y -lm

echo "=== Running S02 Benchmark (N=256, P=16, Several nodes: $SLURM_NNODES nodes) ==="
mpirun -np 16 ./s02_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
