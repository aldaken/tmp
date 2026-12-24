#!/bin/bash -l
#SBATCH --job-name=redist-S07
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --time=00:10:00
#SBATCH --output=Results/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p Results/raw
srun -n 4 Source/redist --case slab_zx --method alltoallv -N 64 \
	--id S07-euler --csv Results/S07-euler.csv --raw Results/raw/S07-euler.csv