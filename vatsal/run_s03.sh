#!/bin/bash
#SBATCH --job-name=bench_s03
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=16
#SBATCH --time=00:10:00
#SBATCH --output=s03_%j.out
#SBATCH --error=s03_%j.err

# S03: 1 node, Method M2 (Isend/Irecv + manual pack)
# Evaluates Point-to-Point non-blocking vs Collective Alltoall (S01)

echo "=== Building S03 Executable ==="
mpicc -O3 -std=c99 s03_slab_z_to_y.c -o s03_slab_z_to_y -lm

echo "=== Running S03 Benchmark (N=256, P=16, 1 node) ==="
mpirun -np 16 ./s03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
