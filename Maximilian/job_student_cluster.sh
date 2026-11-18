#!/bin/bash
# =============================================================================
#  job_student_cluster.sh - all single-node experiments on the D-INFK student
#  cluster, GB10 node (studgpu-spark*)
#
#  Submit from the Maximilian/ directory:   sbatch job_student_cluster.sh
#
#  GB10 has two kinds of cores:
#     CPUs 5-9, 15-19   Cortex-X925  3.9 GHz   <- all ranks run here
#     CPUs 0-4, 10-14   Cortex-A725  2.8 GHz   (never used)
#  Every rank is bound to its own fast core, in ascending order
#  (P=2 -> 5 6, P=4 -> 5..8, P=8 -> 5..9 15 16 17). So at most 10 ranks, and
#  P = 2 4 8 are measured on identical cores. The CSV column cpus_node0 shows
#  the CPUs actually used - check it.
# =============================================================================
#SBATCH --job-name=redist-bench
#SBATCH --account=dphpc
#SBATCH --time=06:00:00
#SBATCH --gpus=gb10:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=100G
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

# ---- settings -------------------------------------------------------------------
HEFFTE_DIR=$HOME/opt/heffte-aarch64
FAST_CPUS=5,6,7,8,9,15,16,17,18,19
PROCS="2 4 8"
SIZES="64 128 256 512 1024"
REPS=50
WARMUP=5
# ---------------------------------------------------------------------------------

# OpenMPI 4.1 (/usr/bin): ranks only on FAST_CPUS, one per core, in order.
# --oversubscribe only lifts SLURM's slot count (1 task); binding stays exact.
RUN="LAUNCHER=mpirun CORES_PER_NODE=10"
FLAGS="--oversubscribe --cpu-set $FAST_CPUS --bind-to cpu-list:ordered"

cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $(hostname), $(nproc) usable CPUs"
mpirun --version | head -1

HEFFTE_ARG=""
if [ -e "$HEFFTE_DIR/include/heffte.h" ]; then HEFFTE_ARG="HEFFTE=$HEFFTE_DIR"
else echo "heFFTe not found in $HEFFTE_DIR - P07 is skipped"; fi

make clean
make $HEFFTE_ARG

# Correctness first; the job stops here if anything is wrong.
make check $HEFFTE_ARG $RUN MPI_FLAGS="$FLAGS"

# S05 S11 P05 (+ P07)
make bench $HEFFTE_ARG $RUN MPI_FLAGS="$FLAGS" \
     SIZES="$SIZES" PROCS="$PROCS" REPS=$REPS WARMUP=$WARMUP

echo "done - results in $SLURM_SUBMIT_DIR/results/"
