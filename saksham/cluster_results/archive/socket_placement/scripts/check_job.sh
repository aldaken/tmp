#!/bin/bash
#SBATCH --job-name=saksham-sockcheck
#SBATCH --account=dphpc_4gpu
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --ntasks-per-socket=8
#SBATCH --gpus=4
#SBATCH --time=00:10:00
#SBATCH --output=logs/check_%j.out
# Check run for the socket experiment: build, get rank groups, write rankfiles,
# and verify that every rank lands on the socket its rankfile says.
cd "${SLURM_SUBMIT_DIR}"
echo "host=$(hostname) job=${SLURM_JOB_ID}"; lscpu | grep -E "Model name|Socket"
(cd .. && make -B bin/redist_yz >/dev/null && make -B lib >/dev/null) || { echo "BUILD FAILED"; exit 1; }
mpicc -O2 -c -o print_groups.o print_groups.c && mpif90 -o print_groups print_groups.o ../build/decomp_wrap.o $HOME/opt/2decomp-fft/lib/libdecomp2d.a || exit 1
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
printf "0 4 8 12\n1 5 9 13\n2 6 10 14\n3 7 11 15\n" > groups_P15.txt   # redist_yz: ix = r %% 4
mpirun $F -np 16 ./print_groups 4 4 > groups_P17.txt 2>/dev/null
echo "=== P15 groups (M3, from the code)"; cat groups_P15.txt
echo "=== P17 groups (library, measured)"; cat groups_P17.txt
python3 make_rankfiles.py P15 groups_P15.txt rankfiles && python3 make_rankfiles.py P17 groups_P17.txt rankfiles || exit 1
rm -f check.csv
echo "=== binding checks"
for row in P15 P17; do
  if [ $row = P15 ]; then B="../bin/redist_yz --method alltoallw"; else B="../bin/redist_yz_lib --method library"; fi
  for p in together oneout split; do
    rf=rankfiles/${row}_$p
    mpirun $F --rankfile $rf --report-bindings -np 16 $B --case ypencil_zpencil -N 64 --pgrid 4,4 --iters 3 --warmup 1 --id $row --placement 1node-$p --csv check.csv 2>&1 >/dev/null | python3 check_bindings.py $rf.plan
  done
  for p in same cross; do
    rf=rankfiles/pair_$p
    mpirun $F --rankfile $rf --report-bindings -np 2 $B --case ypencil_zpencil -N 64 --pgrid 1,2 --iters 3 --warmup 1 --id $row --placement 1node-pair_$p --csv check.csv 2>&1 >/dev/null | python3 check_bindings.py $rf.plan
  done
done
echo "=== correctness"; cut -d, -f1,3,5,8,21 check.csv
echo "=== one rankfile, as written"; cat rankfiles/P15_together
echo "=== one binding report"; mpirun $F --rankfile rankfiles/P15_split --report-bindings -np 16 ../bin/redist_yz --case ypencil_zpencil --method alltoallw -N 32 --pgrid 4,4 --iters 1 --warmup 0 2>&1 >/dev/null | grep MCW | sort -t' ' -k4 -n
echo "=== done"
