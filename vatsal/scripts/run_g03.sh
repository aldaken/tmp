#!/bin/bash
#SBATCH --job-name=bench_g03
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=4
#SBATCH --time=00:10:00
#SBATCH --output=results/logs/g03_%j.out
#SBATCH --error=results/logs/g03_%j.err

# Submit from the vatsal/ directory:  sbatch scripts/run_g03.sh
cd "${SLURM_SUBMIT_DIR:-.}"
[ -f Makefile ] && [ -d src ] || { echo "Submit this from vatsal/: sbatch scripts/run_g03.sh" >&2; exit 1; }

# G03: 1 node, M2 Isend/Irecv + GPU pack/unpack
# One GPU per rank (binary does cudaSetDevice(rank % num_gpus)).
# dphpc_4gpu account: needed for >1 GPU per job (4 GPUs total here).

echo "=== Building G03 ==="
make bin/g03_slab_z_to_y

echo "=== Running G03 (N=256, P=4, $SLURM_NNODES node(s)) ==="
nvidia-smi -L
mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none -np 4 bin/g03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
