#!/bin/bash
#SBATCH --job-name=saksham-eval
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --exclude=studgpu-spark[01-06]
#SBATCH --time=01:00:00
#SBATCH --output=eval/logs/eval_%j.out
# Evaluations E1-E9 for P15 (M3 alltoallw) and P17 (M4 2DECOMP&FFT), y-pencils -> z-pencils.
# M1 (alltoallv) and M2 (p2p) on the same harness as reference (ids YZ-M1, YZ-M2).
# Every run is pinned: P=16 with the 'together' rankfiles (no exchange partner on the other
# socket), P=4 and P=1 on socket 0. Submit from Personal/saksham/:  sbatch scripts/eval_job.sh
# Quick check:  QUICK=1 sbatch scripts/eval_job.sh
#
#   E1/E3/E8  P=16, N = 16..512, all 4 methods                 -> results.csv, raw.csv
#   E2        P = 1, 4 at N = 256, 512                         -> results.csv
#   E4        one-off setup (M3 datatypes, M4 library init)    -> setup.csv
#   E5/E6     memory copy rate per rank, same P and placement  -> copy.csv
#   E9        run this job twice (two jobs, ideally two nodes)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
OUT=eval/job_${SLURM_JOB_ID}; mkdir -p "$OUT" eval/logs eval/rankfiles
echo "host=$(hostname) job=${SLURM_JOB_ID} date=$(date -Is)"; lscpu | grep -E "Model name|Socket"
make -B bin/redist_yz bin/copy_bw >/dev/null && make -B lib >/dev/null || { echo "BUILD FAILED"; exit 1; }

F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
RF16_M=socket/rankfiles/P15_together     # groups {0,4,8,12}...: 2 groups per socket
RF16_L=socket/rankfiles/P17_together     # library groups {0,1,2,3}...
printf "rank 0=+n0 slot=0:0\nrank 1=+n0 slot=0:1\nrank 2=+n0 slot=0:2\nrank 3=+n0 slot=0:3\n" > eval/rankfiles/p4_s0
printf "rank 0=+n0 slot=0:0\n" > eval/rankfiles/p1_s0

if [ "${QUICK:-0}" = 1 ]; then NS16="16 64"; NSP="64"; IT_S=3; IT_M=3; IT_L=3
else NS16="16 32 64 128 256 512"; NSP="256 512"; IT_S=200; IT_M=50; IT_L=20; fi

idof() { case $1 in alltoallv) echo YZ-M1;; p2p) echo YZ-M2;; alltoallw) echo P15;; library) echo P17;; esac; }
run() { # method P N rankfile iters
    local m=$1 P=$2 N=$3 rf=$4 it=$5 bin=bin/redist_yz grid
    [ $m = library ] && bin=bin/redist_yz_lib
    case $P in 16) grid=4,4;; 4) grid=2,2;; 1) grid=1,1;; esac
    echo "=== $(idof $m) P=$P N=$N iters=$it"
    mpirun $F --rankfile $rf --report-bindings -np $P $bin --case ypencil_zpencil --method $m -N $N --pgrid $grid \
        --warmup $(( it >= 50 ? 10 : 3 )) --iters $it --id $(idof $m) --placement 1node-together \
        --csv $OUT/results.csv --raw $OUT/raw.csv --setup $OUT/setup.csv 2>&1 >/dev/null \
      | python3 socket/check_bindings.py ${rf}.plan 2>/dev/null || echo "FAILED run"
}
printf "0 0\n1 0\n2 0\n3 0\n" > eval/rankfiles/p4_s0.plan; printf "0 0\n" > eval/rankfiles/p1_s0.plan

# E1 / E3 / E8: P = 16
for N in $NS16; do
    it=$IT_M; [ $N -le 64 ] && it=$IT_S
    for m in alltoallv p2p alltoallw; do run $m 16 $N $RF16_M $it; done
    run library 16 $N $RF16_L $it
done
# E2: P = 4 and P = 1
for N in $NSP; do
    for m in alltoallv p2p alltoallw library; do
        run $m 4 $N eval/rankfiles/p4_s0 $IT_M
        it=$IT_M; [ $N = 512 ] && it=$IT_L
        run $m 1 $N eval/rankfiles/p1_s0 $it
    done
done
# E5 / E6: copy rate with the same P, sizes and placement
for N in $NS16; do mpirun $F --rankfile $RF16_M -np 16 bin/copy_bw -N $N --csv $OUT/copy.csv --placement 1node-together; done
for N in $NSP; do
    mpirun $F --rankfile eval/rankfiles/p4_s0 -np 4 bin/copy_bw -N $N --csv $OUT/copy.csv --placement 1node-together
    mpirun $F --rankfile eval/rankfiles/p1_s0 -np 1 bin/copy_bw -N $N --csv $OUT/copy.csv --placement 1node-together
done
echo "=== correctness"; cut -d, -f21 $OUT/results.csv | sort | uniq -c
echo "=== done $(date -Is)"
