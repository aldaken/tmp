#!/bin/bash
#SBATCH --job-name=bench_g01
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=4
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/g01_%j.out
#SBATCH --error=results/logs/g01_%j.err

# Submit from the vatsal/ directory:  sbatch scripts/run_g01.sh
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_g01.sh" >&2; exit 1; }

# G01: 1 node, M1 Alltoall + GPU pack/unpack
# One GPU per rank (binary does cudaSetDevice(rank % num_gpus)).
# dphpc_4gpu account: needed for >1 GPU per job (4 GPUs total here).

echo "=== Building G01 ==="
make bin/g01_slab_z_to_y

echo "=== Running G01 (N=256, P=4, $SLURM_NNODES node(s)) ==="
nvidia-smi -L
mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none -np 4 bin/g01_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
