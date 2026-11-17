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
#  bench: every shape in SHAPES x every P in PROCS, on NODES nodes; each run
#         appends one row to $RESULTS/ID.csv. Only progress and skips are
#         printed, never timings.
#
#  Process placement is the same for EVERY benchmark run (see launch()):
#    - P/NODES ranks per node, consecutive world ranks on the same node
#    - one rank per PHYSICAL core, bound to it, cores filled in order
#    - never hyper-threads, never oversubscription; runs that would need
#      either are skipped (ALLOW_OVERSUB=1 overrides; the CSV then shows
#      pinning=none)
#  The driver checks the binding it actually got and stores it in the CSV
#  (columns pinning, cpus_node0).
# =============================================================================
set -uo pipefail

: "${CORES_PER_NODE:?run through make}"

# launch P NODES OVERSUB_OK CMD...   returns 3 if the run is skipped
launch() {
    local p=$1 nodes=$2 over=$3 ppn f
    shift 3
    if [ $((p % nodes)) -ne 0 ]; then
        echo "[skip] P=$p is not divisible by NODES=$nodes"; return 3
    fi
    ppn=$((p / nodes))
    local pinned=1
    if [ "$ppn" -gt "$CORES_PER_NODE" ]; then
        if [ "$over" != 1 ]; then
            echo "[skip] P=$p: $ppn ranks per node > $CORES_PER_NODE physical cores"; return 3
        fi
        pinned=0
    fi

    if [ "$LAUNCHER" = srun ]; then
        if [ "$pinned" = 1 ]; then
            f="--cpus-per-task=1 --cpu-bind=cores --distribution=block:block"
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
        f="--map-by ppr:$ppn:node --bind-to core"
    else
        f="--map-by ppr:$ppn:node:OVERSUBSCRIBE --bind-to none"
    fi
    # Single-node experiments never get the hostfile: they run on this node.
    if [ "$nodes" -gt 1 ] && [ -n "$HOSTFILE" ]; then f="$f --hostfile $HOSTFILE"; fi
    # shellcheck disable=SC2086
    $MPIRUN -n "$p" $f "$@"
}

# fits SHAPE NODES MEM_FACTOR   - 1 (with a message) if the buffers of one node
# would not fit into 85 % of MemAvailable. MEM_FACTOR = buffers per tensor:
# 2 for M3 (source + destination), 4 for heFFTe (+ send/receive workspace).
fits() {
    local shape=$1 nodes=$2 mf=$3 nx ny nz need avail_kb
    [ "$MEM_CHECK" = 0 ] && return 0
    [ -r /proc/meminfo ] || return 0
    IFS=x read -r nx ny nz <<< "$shape"
    need=$(( nx * ny * nz * 8 * mf / nodes * 105 / 100 ))
    avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    if [ -n "$avail_kb" ] && [ $((need * 100)) -gt $((avail_kb * 1024 * 85)) ]; then
        awk -v n="$need" -v a="$avail_kb" -v s="$shape" 'BEGIN {
            printf "  [skip] %s: needs ~%.1f GiB per node, %.1f GiB available (MEM_CHECK=0 disables)\n",
                   s, n / 2^30, a / 1048576 }'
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
    local bin=$1 id=$2 nodes=$3 mf=$4 fails=0 p shape out rc csv
    shift 4
    mkdir -p "$RESULTS"
    csv="$(cd "$RESULTS" && pwd)/$id.csv"   # absolute: rank 0 may run on another node
    echo "=== $id -> $csv (nodes=$nodes, reps=$REPS, warmup=$WARMUP, flush=${FLUSH_MB}MiB) ==="
    # Process counts that can never run here are reported once, not per shape.
    local procs="" skipped=""
    for p in $PROCS; do
        if [ $((p % nodes)) -ne 0 ] || \
           { [ $((p / nodes)) -gt "$CORES_PER_NODE" ] && [ "$ALLOW_OVERSUB" != 1 ]; }; then
            skipped="$skipped $p"
        else
            procs="$procs $p"
        fi
    done
    [ -z "$skipped" ] || echo "  [skip] P =$skipped: not divisible by $nodes node(s) or more ranks per node than $CORES_PER_NODE physical cores"
    for shape in $SHAPES; do
        fits "$shape" "$nodes" "$mf" || continue
        for p in $procs; do
            out=$(launch "$p" "$nodes" "$ALLOW_OVERSUB" "$bin" --mode bench --shape "$shape" \
                         --reps "$REPS" --warmup "$WARMUP" --flush-mb "$FLUSH_MB" \
                         --expect-procs "$p" --expect-nodes "$nodes" \
                         --csv "$csv" --exp "$id" --run-id "$RUN_ID" "$@" 2>&1)
            rc=$?
            if [ $rc -eq 3 ] || grep -q '^\[skip\]' <<< "$out"; then
                echo "  $shape $(grep '^\[skip\]' <<< "$out" | head -1)"
            elif [ $rc -ne 0 ]; then
                echo "  $shape P=$p FAILED"; sed 's/^/      /' <<< "$out"; fails=$((fails + 1))
            else
                echo "  $shape P=$p done"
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
