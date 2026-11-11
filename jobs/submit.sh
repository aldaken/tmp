#!/bin/bash
# Submit plan rows to Slurm. Run from the repository root.
#
#   jobs/submit.sh S07 S08          submit some rows
#   jobs/submit.sh leo              submit all of Leo's rows (S07-S10, B01-B04)
#   DRY=1 jobs/submit.sh leo        print the sbatch commands only
#
# "1node"  = all P ranks on one node (in-node copies).
# "nodes"  = ranks spread evenly over NODES_MULTI nodes, traffic over the network.
#
# Sweep sheet: slab P = 4 16 64, block P = 8 (2x2x2) and 64 (4x4x4).
# P=64 on one node needs a node with >= 64 cores; set CORES_PER_NODE to match
# the cluster and rows that don't fit are skipped with a message.
#
# Other people can add their rows to the table below; the binary only needs the
# same flags (--case --method -N --id --placement --csv --raw).

set -euo pipefail
cd "$(dirname "$0")/.."

CORES_PER_NODE=${CORES_PER_NODE:-128}
NODES_MULTI=${NODES_MULTI:-4}
ACCOUNT_ARGS=${ACCOUNT_ARGS:-}      # e.g. "--account=dphpc --partition=normal"

# row      case            method     placement  P list   bin           extra args
ROWS="
S07        slab_zx         alltoallv  1node      4,16,64  leo/redist    -
S08        slab_zx         alltoallv  nodes      4,16,64  leo/redist    -
S09        slab_zx         p2p        1node      4,16,64  leo/redist    -
S10        slab_zx         p2p        nodes      4,16,64  leo/redist    -
B01        block_xpencil   alltoallv  1node      8,64     leo/redist    -
B02        block_xpencil   alltoallv  nodes      8,64     leo/redist    -
B03        block_xpencil   p2p        1node      8,64     leo/redist    -
B04        block_xpencil   p2p        nodes      8,64     leo/redist    -
"

declare -A ROW_GROUPS=( [leo]="S07 S08 S09 S10 B01 B02 B03 B04" )

want=()
for a in "$@"; do
    if [[ -n ${ROW_GROUPS[$a]:-} ]]; then want+=(${ROW_GROUPS[$a]}); else want+=("$a"); fi
done
(( ${#want[@]} )) || { sed -n '2,8p' "$0"; exit 1; }

mkdir -p results/logs
for id in "${want[@]}"; do
    line=$(awk -v id="$id" '$1 == id' <<< "$ROWS")
    [[ -n $line ]] || { echo "unknown row: $id"; continue; }
    read -r row cas method placement plist bin extra <<< "$line"
    [[ $extra == - ]] && extra=""
    for P in ${plist//,/ }; do
        if [[ $placement == 1node ]]; then
            (( P <= CORES_PER_NODE )) || { echo "skip $row P=$P: does not fit on one node"; continue; }
            nodes=1
        else
            nodes=$(( P < NODES_MULTI ? P : NODES_MULTI ))
            (( P % nodes == 0 )) || { echo "skip $row P=$P: not divisible by $nodes nodes"; continue; }
        fi
        cmd=(sbatch $ACCOUNT_ARGS --job-name="${row}-P${P}" --nodes="$nodes"
             --ntasks="$P" --ntasks-per-node=$(( P / nodes ))
             --export=ALL,ROW="$row",CASE="$cas",METHOD="$method",PLACEMENT="$placement",BIN="$bin",EXTRA="$extra"
             jobs/run_row.sbatch)
        if [[ -n ${DRY:-} ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
    done
done
