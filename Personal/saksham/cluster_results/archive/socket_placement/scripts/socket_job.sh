#!/bin/bash
#SBATCH --job-name=saksham-socket
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --time=00:30:00
#SBATCH --output=logs/socket_%j.out
# Socket experiment for P15 (M3 alltoallw) and P17 (M4 2DECOMP library), y-pencils -> z-pencils.
# A: 16 ranks, 4x4 grid, placements unbound / together / oneout / split  (rankfiles from check_job.sh)
# B: 2 ranks, 1x2 grid, both on socket 0 (pair_same) or one per socket (pair_cross)
# Everything runs twice (r1, r2) with the placement order reversed, to expose drift.
cd "${SLURM_SUBMIT_DIR}"
echo "host=$(hostname) job=${SLURM_JOB_ID} date=$(date -Is)"; lscpu | grep -E "Model name|Socket"
(cd .. && make -B bin/redist_yz >/dev/null && make -B lib >/dev/null) || { echo "BUILD FAILED"; exit 1; }
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
mkdir -p ../results/raw
CSV=../results/socket.csv RAW=../results/raw/socket.csv
bin_of() { [ $1 = P15 ] && echo "../bin/redist_yz --method alltoallw" || echo "../bin/redist_yz_lib --method library"; }
run() { # row P N placement rep
  local row=$1 P=$2 N=$3 p=$4 rep=$5 rf="" grid
  [ $P = 16 ] && grid=4,4 || grid=1,2
  case $p in
    unbound) ;;
    pair_*)  rf="--rankfile rankfiles/$p" ;;
    *)       rf="--rankfile rankfiles/${row}_$p" ;;
  esac
  local plan=rankfiles/${row}_$p.plan; [[ $p == pair_* ]] && plan=rankfiles/$p.plan
  echo "=== $rep $row P=$P N=$N $p"
  mpirun $F $rf --report-bindings -np $P $(bin_of $row) --case ypencil_zpencil -N $N --pgrid $grid \
      --warmup 10 --iters 50 --id $row --placement 1node-$p-$rep --csv $CSV --raw $RAW 2>&1 >/dev/null \
    | if [ $p = unbound ]; then grep -c "not bound" | sed 's/^/unbound ranks: /'; else python3 check_bindings.py $plan; fi
}
ORDER1="unbound together oneout split"; ORDER2="split oneout together unbound"
for rep in r1 r2; do
  [ $rep = r1 ] && ORDER=$ORDER1 || ORDER=$ORDER2
  for N in 128 256 512; do for row in P15 P17; do for p in $ORDER; do run $row 16 $N $p $rep; done; done; done
  PAIRS="pair_same pair_cross"; [ $rep = r2 ] && PAIRS="pair_cross pair_same"
  for N in 64 128 256 512; do for row in P15 P17; do for p in $PAIRS; do run $row 2 $N $p $rep; done; done; done
done
echo "=== done $(date -Is)"
