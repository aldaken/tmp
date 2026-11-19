#!/bin/bash
# Run all ping-pong placements in one Slurm job.
# Adjust the #SBATCH lines and the module load for your cluster.
#SBATCH --job-name=pingpong
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=16          # = max ranks per node you will use in experiments
#SBATCH --exclusive                   # no other jobs sharing the nodes or NIC
#SBATCH --time=00:30:00
#SBATCH --output=pingpong_%j.log

# module load openmpi                 # <- your cluster's MPI module

set -euo pipefail
make -s pingpong
OUT=results_${SLURM_JOB_ID}
mkdir -p "$OUT"
RPN=${SLURM_NTASKS_PER_NODE:-16}

# 1) In-node: two ranks on the same machine (fast copying, no network)
srun --nodes=1 --ntasks=2 ./pingpong > "$OUT/intranode_1pair.csv"

# 2) Cross-node, one pair: the classic alpha and beta of the network
srun --nodes=2 --ntasks-per-node=1 ./pingpong > "$OUT/internode_1pair.csv"

# 3) Cross-node, k pairs at once (k ranks per node share the NIC).
#    Block distribution puts ranks 0..k-1 on node A and k..2k-1 on node B,
#    so every pair (r, r+k) crosses the network.
for k in 2 4 8 16; do
  [ "$k" -le "$RPN" ] || continue
  srun --nodes=2 --ntasks-per-node="$k" --distribution=block \
       ./pingpong > "$OUT/internode_${k}pairs.csv"
done

python3 fit.py "$OUT"/internode_*.csv --plot "$OUT/internode.png" | tee "$OUT/fit_internode.txt"
python3 fit.py "$OUT"/intranode_1pair.csv --plot "$OUT/intranode.png" | tee "$OUT/fit_intranode.txt"
