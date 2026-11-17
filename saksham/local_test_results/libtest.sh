cd /work
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
F="--oversubscribe --mca btl_vader_single_copy_mechanism none"
rm -f test/lib_correct.csv test/lib_bench.csv
for spec in "1 1,1" "2 1,2" "2 2,1" "4 2,2" "4 1,4" "8 2,4" "8 4,2" "16 4,4" "16 2,8" "16 8,2"; do set -- $spec
  mpirun $F -np $1 bin/redist_yz_lib --case ypencil_zpencil --method library -N 48 --pgrid $2 --warmup 1 --iters 3 --csv test/lib_correct.csv >/dev/null 2>test/err.txt || { echo "FAIL P=$1 $2"; tail -5 test/err.txt; }
done
# uneven split: N not divisible handled by lib? (our code requires divisibility; skip)
echo "lib correctness:"; awk -F, 'NR>1{print $5,$6,$21}' test/lib_correct.csv
# M1-M3 also still work in the lib binary
mpirun $F -np 4 bin/redist_yz_lib --case ypencil_zpencil --method alltoallw -N 64 --iters 3 2>/dev/null | tail -1 | cut -d, -f3,21
for N in 64 128 256; do
  mpirun $F -np 4  bin/redist_yz_lib --case ypencil_zpencil --method library -N $N --pgrid 2,2 --warmup 10 --iters 50 --id P17 --placement 1node --csv test/lib_bench.csv >/dev/null 2>&1
  mpirun $F -np 16 bin/redist_yz_lib --case ypencil_zpencil --method library -N $N --pgrid 4,4 --warmup 10 --iters 50 --id P17 --placement 1node --csv test/lib_bench.csv >/dev/null 2>&1
done
awk -F, 'NR>1{printf "%s N=%s P=%s %s exch=%.1f [%.1f,%.1f] ok=%s\n",$1,$4,$5,$6,$12,$17,$18,$21}' test/lib_bench.csv
