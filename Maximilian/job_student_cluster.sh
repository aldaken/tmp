#!/bin/bash
# =============================================================================
#  job_student_cluster.sh - all single-node experiments on the D-INFK student
#  cluster (GB10 node: the only node type with more than 4 CPU cores per job)
#
#  Submit from the Maximilian/ directory:
#      sbatch job_student_cluster.sh
#  Before the first submit: replace YOUR_TAG below (shown at ssh login).
# =============================================================================
#SBATCH --job-name=redist-bench
#SBATCH --account=YOUR_TAG
#SBATCH --time=06:00:00
#SBATCH --gpus=gb10:1
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

# ---- settings (edit here) -----------------------------------------------------
HEFFTE_DIR=$HOME/opt/heffte-aarch64   # built once on a GB10 node, see README step 3
MPI_MODULE=openmpi                    # exact name from `module avail`
PROCS="2 4 8 16"                      # must not exceed --ntasks above
SIZES="64 128 256 512 1024"
REPS=50
WARMUP=5
# --------------------------------------------------------------------------------

. /etc/profile.d/modules.sh
module add "$MPI_MODULE" || { echo "module $MPI_MODULE not found - check 'module avail'"; exit 1; }

cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname), $(nproc) usable CPUs"
lscpu | grep -E 'Model name|Core|Socket|Thread'
module list 2>&1

HEFFTE_ARG=""
[ -e "$HEFFTE_DIR/include/heffte.h" ] && HEFFTE_ARG="HEFFTE=$HEFFTE_DIR" \
    || echo "heFFTe not found in $HEFFTE_DIR - P07 is skipped"

# Rebuild on the compute node (ARM), so binaries match the node and the MPI module.
make clean
make $HEFFTE_ARG

# Correctness first; abort the job if anything is wrong.
make check $HEFFTE_ARG

# All single-node experiments: S05 S11 P05 (+ P07). srun is used automatically
# inside SLURM: one rank per core, bound, block distribution.
make bench $HEFFTE_ARG \
     SIZES="$SIZES" PROCS="$PROCS" REPS=$REPS WARMUP=$WARMUP \
     CORES_PER_NODE=$SLURM_NTASKS

echo "done - results in $SLURM_SUBMIT_DIR/results/"
