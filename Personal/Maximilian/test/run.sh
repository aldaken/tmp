#!/usr/bin/env bash
# =============================================================================
#  test/run.sh - sweeps for `make check` and the experiment targets
#
#  Called by the Makefile, which passes every setting as an environment
#  variable (see `make help`):
#
#    run.sh check BIN LABEL                      [extra driver args...]
#    run.sh bench BIN ID NODES MEM_FACTOR        [extra driver args...]
#
#  check: every P in TEST_P x every shape in TEST_SHAPES, on NODES nodes.
#  bench: every N in SIZES x every P in PROCS, on NODES nodes; each run appends
#         one row to $RESULTS/ID.csv and one row per iteration to
#         $RESULTS/ID_raw.csv (format of ../../common.h). Only progress and skips
#         are printed, never timings.
#
#  Process placement is the same for EVERY benchmark run (see launch()):
#    - P/NODES ranks per node, consecutive world ranks on the same node
#    - EQUAL PINNING: the ranks of a node are split evenly over its SOCKETS
#      sockets (P/NODES/SOCKETS per socket), the first half of a node's ranks on
#      socket 0, the second half on socket 1; inside a socket one rank per
#      physical core, bound, cores in order
#    - never hyper-threads, never oversubscription; runs that would need either
#      or cannot be split evenly are skipped (ALLOW_OVERSUB=1 overrides)
#  The driver reads the binding back from the OS and writes the ranks per
#  socket into the CSV column placement, e.g. "1node:4+4".
# =============================================================================
set -uo pipefail

: "${CORES_PER_NODE:?run through make}"
SOCKETS=${SOCKETS:-1}
CORES_PER_SOCKET=$(( CORES_PER_NODE / SOCKETS ))

# why_not P NODES   - prints the reason if P cannot be placed with equal
# pinning (no output = fine)
why_not() {
    local p=$1 nodes=$2 ppn
    if [ $((p % nodes)) -ne 0 ]; then echo "not divisible by $nodes node(s)"; return; fi
    ppn=$((p / nodes))
    if [ $((ppn % SOCKETS)) -ne 0 ]; then
        echo "$ppn ranks per node cannot be split evenly over $SOCKETS sockets"; return
    fi
    if [ $((ppn / SOCKETS)) -gt "$CORES_PER_SOCKET" ]; then
        echo "$((ppn / SOCKETS)) ranks per socket > $CORES_PER_SOCKET physical cores"; return
    fi
}

# launch P NODES OVERSUB_OK CMD...   returns 3 if the run is skipped
launch() {
    local p=$1 nodes=$2 over=$3 ppn pps f reason pinned=1
    shift 3
    if [ $((p % nodes)) -ne 0 ]; then
        echo "[skip] P=$p is not divisible by NODES=$nodes"; return 3
    fi
    ppn=$((p / nodes))
    reason=$(why_not "$p" "$nodes")
    if [ -n "$reason" ]; then
        if [ "$over" != 1 ]; then echo "[skip] P=$p: $reason"; return 3; fi
        pinned=0
    fi
    pps=$((ppn / SOCKETS))

    if [ "$LAUNCHER" = srun ]; then
        if [ "$pinned" = 1 ]; then
            f="--ntasks-per-socket=$pps --cpus-per-task=1 --cpu-bind=cores --distribution=block:block"
        else
            f="--overcommit --cpu-bind=none"
        fi
        # shellcheck disable=SC2086
        srun -N "$nodes" -n "$p" --ntasks-per-node="$ppn" $f "$@"
        return
    fi

    if [ -n "$MPI_FLAGS" ]; then
        f="$MPI_FLAGS"
    elif [ "$pinned" = 1 ]; then
        # OpenMPI 4: pps ranks on every socket, filled socket by socket.
        # (OpenMPI 5 calls it "package": --map-by ppr:$pps:package)
        f="--map-by ppr:$pps:socket --bind-to core"
    else
        f="--map-by ppr:$ppn:node:OVERSUBSCRIBE --bind-to none"
    fi
    # Single-node experiments never get the hostfile: they run on this node.
    if [ "$nodes" -gt 1 ] && [ -n "$HOSTFILE" ]; then f="$f --hostfile $HOSTFILE"; fi
    # shellcheck disable=SC2086
    $MPIRUN -n "$p" $f "$@"
}

# mem_limit_bytes - memory this job may use on this node: the smallest of
# MemAvailable, the SLURM allocation (SLURM_MEM_PER_NODE, MiB) and every
# cgroup v2 memory.max on the way from this process's cgroup to the root.
mem_limit_bytes() {
    local lim kb cg d v
    kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo 2>/dev/null)
    lim=$(( ${kb:-0} * 1024 ))
    if [ -n "${SLURM_MEM_PER_NODE:-}" ] && [ "$SLURM_MEM_PER_NODE" -gt 0 ] 2>/dev/null; then
        v=$(( SLURM_MEM_PER_NODE * 1024 * 1024 ))
        if [ "$lim" -eq 0 ] || [ "$v" -lt "$lim" ]; then lim=$v; fi
    fi
    cg=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup 2>/dev/null)
    d="/sys/fs/cgroup${cg}"
    while [ -n "$cg" ] && [ "$d" != "/sys/fs" ] && [ "$d" != "/" ]; do
        if [ -r "$d/memory.max" ]; then
            v=$(cat "$d/memory.max")
            if [ "$v" != max ] && { [ "$lim" -eq 0 ] || [ "$v" -lt "$lim" ]; }; then lim=$v; fi
        fi
        d=$(dirname "$d")
    done
    echo "$lim"
}

# fits N NODES MEM_FACTOR   - 1 (with a message) if the buffers of one node
# would not fit into 85 % of mem_limit_bytes. MEM_FACTOR = buffers per tensor:
# 2 for M3 (source + destination), 4 for heFFTe (+ send/receive workspace).
fits() {
    local n=$1 nodes=$2 mf=$3 need lim
    [ "$MEM_CHECK" = 0 ] && return 0
    lim=$(mem_limit_bytes)
    [ "${lim:-0}" -gt 0 ] || return 0
    need=$(( n * n * n * 16 * mf / nodes * 105 / 100 ))   # 16 B per complex double
    if [ $((need * 100)) -gt $((lim * 85)) ]; then
        awk -v b="$need" -v l="$lim" -v n="$n" -v k="$nodes" 'BEGIN {
            printf "  [skip] N=%d: needs ~%.1f GiB per node on %d node(s), %.1f GiB usable (MEM_CHECK=0 disables)\n",
                   n, b / 2^30, k, l / 2^30 }'
        return 1
    fi
    return 0
}

run_check() {
    local bin=$1 label=$2 nodes=${NODES:-1} fails=0 p shape out rc
    shift 2
    echo "=== check $label (nodes=$nodes) ==="
    for p in $TEST_P; do
        for shape in $TEST_SHAPES; do
            printf '  P=%-3s %-10s ' "$p" "$shape"
            # Correctness does not depend on the core count: oversubscribe if needed.
            out=$(launch "$p" "$nodes" 1 "$bin" --mode check --shape "$shape" \
                         --expect-procs "$p" --expect-nodes "$nodes" "$@" 2>&1)
            rc=$?
            if [ $rc -eq 3 ] || grep -q '^\[skip\]' <<< "$out"; then
                grep '^\[skip\]' <<< "$out" | head -1 | sed 's/^\[skip\] /skipped: /'
                continue
            fi
            if [ $rc -eq 0 ] && grep -q '^\[check\] ok' <<< "$out"; then
                echo ok
            else
                echo FAIL; sed 's/^/      /' <<< "$out"; fails=$((fails + 1))
            fi
        done
    done
    [ "$fails" -eq 0 ] || { echo "check $label: $fails failure(s)"; return 1; }
}

run_bench() {
    local bin=$1 id=$2 nodes=$3 mf=$4 fails=0 p n out rc dir csv raw place reason
    shift 4
    mkdir -p "$RESULTS"
    dir="$(cd "$RESULTS" && pwd)"            # absolute: rank 0 may run on another node
    csv="$dir/$id.csv"
    raw="$dir/${id}_raw.csv"
    if [ "$nodes" -gt 1 ]; then place="${nodes}nodes"; else place="1node"; fi
    echo "=== $id -> $csv (nodes=$nodes, sockets/node=$SOCKETS, iters=$ITERS, warmup=$WARMUP, flush=${FLUSH_MB}MiB) ==="

    # Process counts that can never run here are reported once, not per size.
    local procs=""
    for p in $PROCS; do
        reason=$(why_not "$p" "$nodes")
        if [ -n "$reason" ] && [ "$ALLOW_OVERSUB" != 1 ]; then
            echo "  [skip] P=$p: $reason"
        else
            procs="$procs $p"
        fi
    done
    for n in $SIZES; do
        fits "$n" "$nodes" "$mf" || continue
        for p in $procs; do
            out=$(launch "$p" "$nodes" "$ALLOW_OVERSUB" "$bin" --mode bench -N "$n" \
                         --iters "$ITERS" --warmup "$WARMUP" --flush-mb "$FLUSH_MB" \
                         --expect-procs "$p" --expect-nodes "$nodes" \
                         --id "$id" --csv "$csv" --raw "$raw" --placement "$place" "$@" 2>&1)
            rc=$?
            if [ $rc -eq 3 ] || grep -q '^\[skip\]' <<< "$out"; then
                echo "  N=$n $(grep '^\[skip\]' <<< "$out" | head -1)"
            elif [ $rc -ne 0 ]; then
                echo "  N=$n P=$p FAILED"; sed 's/^/      /' <<< "$out"; fails=$((fails + 1))
            else
                echo "  N=$n P=$p done"
            fi
        done
    done
    [ "$fails" -eq 0 ] || { echo "$id: $fails run(s) failed"; return 1; }
}

case "${1:-}" in
    check) shift; run_check "$@" ;;
    bench) shift; run_bench "$@" ;;
    *)     echo "usage: $0 check BIN LABEL [args] | bench BIN ID NODES MEM_FACTOR [args]" >&2
           exit 2 ;;
esac
