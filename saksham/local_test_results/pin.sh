cd /work
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
BASE="--mca btl_vader_single_copy_mechanism none"
declare -A PIN=( [none]="--oversubscribe --bind-to none" [core]="--map-by core --bind-to core" [hwthread]="--use-hwthread-cpus --map-by hwthread --bind-to hwthread" )
mkdir -p test; rm -f test/pin.csv test/pin_raw.csv test/bindings.txt
# show placement once per pinning/P
for p in none core hwthread; do for P in 4 8; do
  [ $p = core ] && [ $P -gt 6 ] && continue
  echo "=== $p P=$P" >> test/bindings.txt
  mpirun $BASE ${PIN[$p]} --report-bindings -np $P bin/redist_yz --case block_zslab --method alltoallv -N 32 --iters 1 --warmup 0 >/dev/null 2>>test/bindings.txt
done; done
r() { # pin P bin case method N extra
  local p=$1 P=$2 b=$3 c=$4 m=$5 N=$6; shift 6
  mpirun $BASE ${PIN[$p]} -np $P $b --case $c --method $m -N $N "$@" --warmup 10 --iters 50 --placement "1node-$p" --csv test/pin.csv --raw test/pin_raw.csv >/dev/null 2>&1 || echo "FAIL $p P=$P $c $m N=$N $*"
}
for N in 64 128 256; do
 for P in 4 8; do
  for p in none core hwthread; do
   [ $p = core ] && [ $P -gt 6 ] && continue
   g=$([ $P = 4 ] && echo 2,2 || echo 2,4)
   for m in alltoallw alltoallv p2p; do
     r $p $P bin/redist_yz ypencil_zpencil $m $N --pgrid $g --id P15
     r $p $P bin/redist_yz block_zslab     $m $N --id B11
   done
   r $p $P bin/redist_yz_lib ypencil_zpencil library $N --pgrid $g --id P17
  done
 done
done
echo done
