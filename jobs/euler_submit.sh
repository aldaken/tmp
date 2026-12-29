#!/bin/bash
# Submit the multi-node experiments on Euler (jobs/EULER.md). Run on an Euler login node, after building:
#   source tools/env.sh && make -C Source redist && make -C microbenchmarks && make -C Personal/vatsal/t9_fft fft3d
#
#   DRY=1 jobs/euler_submit.sh redist2     show the runs, the time and the sbatch command; submit nothing
#   jobs/euler_submit.sh redist2           submit
#
# Experiments (nodes x cores per node):
#   check    2 x 8    a few short runs of everything: does it start, land on the right nodes and compute correctly?
#   bridge   1 x 16   (2 GB per core, so that it fits next to a 32-core job) redistribution on ONE Euler node, P = 1, 4, 8, 16: the reference for all multi-node runs,
#                     and at P = 16 also with the student cluster's MPI setup (ob1)
#   micro    2 x 16   ping-pong within a socket, across sockets and between nodes; copy_bw: alpha, beta, gamma
#   redist2  2 x 16   redistribution, P = 16 on 1 and 2 nodes
#   pair2    2 x 16   N = 512 only, P = 16 on 1 and 2 nodes back to back, copy_bw on both nodes between all pairs;
#                     short jobs, spread over the day: SPACING=3 starts them 3 hours apart
#   pair4    4 x 8    the same as pair2 for 2 against 4 nodes, P = 16
#   redist4  4 x 8    redistribution, P = 8 on 1, 2 and 4 nodes, P = 16 on 2 and 4 nodes
#   fft2     2 x 16   T9's FFT at 512^3, P = 16 on 1 and 2 nodes
#   fft4     4 x 8    T9's FFT at 512^3, P = 16 on 2 and 4 nodes
#
# Settings: CASES, METHODS (M1 M2 M3), NS, REPEATS (jobs per experiment: 3; check: 1; pair2, pair4: 6), OUT (Results/euler),
#           SPACING (hours between the earliest starts of the jobs: 0)
# Results: OUT/<experiment>/<row>.csv and raw/<row>.csv, in common.h's format; never mixed with the
# student cluster's. Jobs of one experiment run one after the other (they append to the same files).
#
# Limits of the guest share "public": 48 cores and 128 GiB in use at once, no GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."

ALL_CASES="slab_zy slab_zx pencil_xy ypencil_zpencil block_xpencil block_zslab slab_xpencil"
CASES=${CASES:-${ALL_CASES}}
METHODS=${METHODS:-"M1 M2 M3"}
NS=${NS:-"64 256 512"}
OUT=${OUT:-Results/euler}
CONSTRAINT=${CONSTRAINT:-EPYC_7763&ibfabric7}   # one CPU type, one InfiniBand network
EXP=${1:-}

# Rows of the plan sheet, as in jobs/submit.sh: M1 M2 M3.
declare -A ROW=(
    [slab_zy]="S01 S03 S05" [slab_zx]="S07 S09 S11" [pencil_xy]="P01 P03 P05" [ypencil_zpencil]="P11 P13 P15"
    [block_xpencil]="B01 B03 B05" [block_zslab]="B07 B09 B11" [slab_xpencil]="X01 X02 X03")
declare -A MPI_METHOD=([M1]=alltoallv [M2]=p2p [M3]=alltoallw)

# Buffer rotation, with the workplan's rule (sets that together hold 4 x the node's L3), for these nodes:
# 2 x 256 MiB of L3 -> 2 GiB instead of 200 MiB. N = 64: 512 sets, 128: 64, 256: 8, 512: 1.
rot_k() { local mib_x16=$(( $1 * $1 * $1 / 4096 )); echo $(( (2048 * 16 + mib_x16 - 1) / mib_x16 )); }

runs="" n=0 secs=0
add() {   # ROW NODES PLACEMENT MPI P N SECONDS BINARY ARGS...
    local row=$1 nodes=$2 place=$3 mpi=$4 P=$5 N=$6 s=$7 bin=$8 dir=${OUT}/${EXP}; shift 8
    [[ ${mpi} == ucx ]] || dir+=/${mpi}
    runs+="${row} ${nodes} ${place} ${mpi} ${P} ${N} ${bin} $* --id ${row} --placement ${nodes}node-${place}"
    runs+=" --csv ${dir}/${row}.csv --raw ${dir}/raw/${row}.csv"$'\n'
    n=$(( n + 1 )); secs=$(( secs + s ))
}
# Seconds of one redistribution run: from the student cluster's times (about 2 s / min(P, 8) at N = 512),
# plus 8 s for the start, the buffers and the check. An estimate, only used for the time limit.
redist() {   # NODES MPI P N   for the current case c and method m
    local k iters opt="" t warmup=20
    k=$(rot_k "$4")
    # The warm-up must use every buffer set once. Between nodes, UCX registers a buffer with the InfiniBand
    # card the first time it is sent from; with 512 sets and 20 + 100 runs every timed run would pay for
    # that (N = 64, M1/M2: 40-110 ms instead of 0.35 ms). Real programs reuse their buffers.
    if (( k > warmup )); then warmup=$(( k + 20 )); opt=" --warmup ${warmup}"; fi
    iters=$(( warmup + 100 ))
    local -a rows; read -r -a rows <<< "${ROW[$c]}"
    # a single rank at N = 512 takes seconds per run: the workplan's shorter protocol for such runs
    if (( $3 == 1 && $4 >= 512 )); then iters=23; opt=" --iters 20 --warmup 3 --group-size 4"; fi
    t=$(( 8 + iters * 2 * $4 * $4 * $4 / (512 * 512 * 512) / ($3 < 8 ? $3 : 8) ))
    add "${rows[${m#M} - 1]}" "$1" halves "$2" "$3" "$4" "${t}" Source/redist \
        --case "${c}" --method "${MPI_METHOD[$m]}" -N "$4" --rot-k "${k}${opt}"
}
# Every layout ("NODES,P ...") of one case, method and N directly after another, so they are compared
# under the same conditions.
redist_sweep() {
    local N c m l
    for N in ${NS}; do for c in ${CASES}; do for m in ${METHODS}; do for l in $1; do
        redist "${l%,*}" ucx "${l#*,}" "${N}"
    done; done; done; done
}
# Copy bandwidth of every layout: more nodes also mean more cache and memory bandwidth per rank, which
# must not be mistaken for an effect of the network.
copy_sweep() {
    local N l
    for N in ${NS}; do for l in $1; do
        add copy_bw "${l%,*}" halves ucx "${l#*,}" "${N}" 40 microbenchmarks/copy_bw -N "${N}" --rot-k "$(rot_k "${N}")"
    done; done
}
# Two node counts back to back for every case and method. The probe (32 ranks on all nodes of the job copy
# memory) runs before and after every pair and shows whether other users' load changed in between. The
# layout that runs first alternates from pair to pair; the backwards list of every second job swaps it.
pair_sweep() {   # FEWER MORE (nodes)
    local c m l i=0 order
    probe() { add copy_bw "${nodes}" halves ucx 32 512 10 microbenchmarks/copy_bw -N 512 --rot-k 1; }
    probe
    for c in ${CASES}; do for m in ${METHODS}; do
        if (( i % 2 )); then order="$2 $1"; else order="$1 $2"; fi
        for l in ${order}; do redist "${l}" ucx 16 512; done
        probe
        i=$(( i + 1 ))
    done; done
}
fft_sweep() {
    local m l d
    for m in M1 M3; do for d in "slab" "pencil --pr 4 --pc 4"; do for l in $1; do
        add T9 "${l%,*}" halves ucx "${l#*,}" 512 80 Personal/vatsal/t9_fft/fft3d --decomp "${d}" \
            --method "${MPI_METHOD[$m]}" --io native -N 512 --rot-k 1 --iters 20 --warmup 3 --group-size 4 \
            --stages "${OUT}/${EXP}/T9_stages.csv"
    done; done; done
}

REPEATS_DEFAULT=3 mem=3G
case ${EXP} in
    check)
        nodes=2 cores=8 REPEATS_DEFAULT=1
        short="--iters 5 --warmup 1 --group-size 5"
        for c in ${ALL_CASES}; do for m in M1 M2 M3; do
            read -r -a r <<< "${ROW[$c]}"
            for l in 1,8 2,8 2,16; do
                add "${r[${m#M} - 1]}" "${l%,*}" halves ucx "${l#*,}" 64 4 Source/redist --case "${c}" \
                    --method "${MPI_METHOD[$m]}" -N 64 --rot-k 2 "${short}"
            done
        done; done
        add S01 1 halves ob1 8 64 4 Source/redist --case slab_zy --method alltoallv -N 64 --rot-k 2 "${short}"
        add copy_bw 2 halves ucx 8 128 5 microbenchmarks/copy_bw -N 128 --rot-k 2 "${short}"
        for l in "1 compact" "1 halves" "2 halves"; do
            read -r a b <<< "${l}"
            add pingpong "${a}" "${b}" ucx 2 pingpong 15 microbenchmarks/pingpong "${short}"
        done
        for d in slab pencil; do
            add T9 2 halves ucx 8 64 6 Personal/vatsal/t9_fft/fft3d --decomp "${d}" --method alltoallw \
                --io native -N 64 --rot-k 1 "${short}" --stages "${OUT}/${EXP}/T9_stages.csv"
        done ;;
    bridge)
        nodes=1 cores=16 mem=2G   # 32 GB: with a 32-core job (96 GB) within the 128 GiB of the share
        redist_sweep "1,1 1,4 1,8 1,16"
        for N in ${NS}; do for c in ${CASES}; do for m in ${METHODS}; do redist 1 ob1 16 "${N}"; done; done; done
        copy_sweep "1,1 1,4 1,8 1,16" ;;
    micro)
        nodes=2 cores=16
        add pingpong 1 compact ucx 2 pingpong 120 microbenchmarks/pingpong
        add pingpong 1 halves  ucx 2 pingpong 120 microbenchmarks/pingpong
        add pingpong 2 halves  ucx 2 pingpong 120 microbenchmarks/pingpong
        # 2, 4 and 8 pairs at once between two nodes: how they share the network card
        for P in 4 8 16; do add pingpong 2 halves ucx "${P}" pingpong 150 microbenchmarks/pingpong; done
        add pingpong 1 compact ob1 2 pingpong 120 microbenchmarks/pingpong
        add pingpong 1 halves  ob1 2 pingpong 120 microbenchmarks/pingpong
        copy_sweep "1,1 1,4 1,8 1,16 2,8 2,16" ;;
    redist2) nodes=2 cores=16; redist_sweep "1,16 2,16"; copy_sweep "1,16 2,16" ;;
    pair2)   nodes=2 cores=16 REPEATS_DEFAULT=6; pair_sweep 1 2 ;;
    pair4)   nodes=4 cores=8  REPEATS_DEFAULT=6; pair_sweep 2 4 ;;
    redist4) nodes=4 cores=8;  redist_sweep "1,8 2,8 4,8 2,16 4,16"; copy_sweep "1,8 2,8 4,8 2,16 4,16" ;;
    fft2)    nodes=2 cores=16; fft_sweep "1,16 2,16" ;;
    fft4)    nodes=4 cores=8;  fft_sweep "2,16 4,16" ;;
    *) sed -n '2,26p' "$0"; exit 1 ;;
esac
REPEATS=${REPEATS:-${REPEATS_DEFAULT}}

limit_min=$(( secs * 3 / 2 / 60 + 10 ))
opts=(--account=public --job-name="euler-${EXP}" --nodes="${nodes}" --ntasks-per-node="${cores}"
      --ntasks-per-socket=$(( cores / 2 )) --mem-per-cpu="${MEM_PER_CPU:-${mem}}" --constraint="${CONSTRAINT}"
      --time="$(printf '%02d:%02d:00' $(( limit_min / 60 )) $(( limit_min % 60 )))" --dependency=singleton)
echo "--- ${EXP}: ${n} runs per job, about $(( secs / 60 )) min (estimate), ${REPEATS} job(s)"
echo "    sbatch ${opts[*]} jobs/euler_run_list.sbatch"
(( limit_min <= 240 )) || echo "    note: over 4 h, so the job waits in the 24 h queue; fewer CASES, METHODS or NS make it shorter"
if [[ -n ${DRY:-} ]]; then printf '%s' "${runs}"; exit 0; fi

# shellcheck source=tools/site.sh
source tools/site.sh
[[ ${DPHPC_SITE} == euler ]] || { echo "this is not Euler: use jobs/submit.sh on the student cluster" >&2; exit 1; }
for b in $(awk '{ print $7 }' <<< "${runs}" | sort -u); do
    [[ -x ${b} ]] || { echo "${b} is not built, see the top of this script" >&2; exit 1; }
done
mkdir -p Results/logs "${OUT}/${EXP}/raw" "${OUT}/${EXP}/ob1/raw"
for (( j = 1; j <= REPEATS; j++ )); do
    list="Results/logs/runs-euler-${EXP}-$(date +%Y%m%d-%H%M%S)-${j}.txt"
    # every second job runs the list backwards, so that no layout always comes first
    if (( j % 2 )); then printf '%s' "${runs}"; else printf '%s' "${runs}" | tac; fi > "${list}"
    begin=()
    if (( ${SPACING:-0} > 0 && j > 1 )); then begin=(--begin="now+$(( (j - 1) * SPACING ))hours"); fi
    sbatch "${opts[@]}" ${begin[@]+"${begin[@]}"} --export=ALL,RUNS="${list}",NRUNS="${n}" jobs/euler_run_list.sbatch
done
