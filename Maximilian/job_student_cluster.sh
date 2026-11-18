#!/bin/bash
# =============================================================================
#  job_student_cluster.sh - all single-node experiments (S05 S11 P05 [P07]) on
#  the D-INFK student cluster, run INSIDE an interactive srun session, on the
#  same hardware and with the same "halves" pinning as jobs/submit.sh:
#  16 cores, 2 sockets, P/2 ranks per socket, one rank bound to each core.
#
#  1. login node, so the run survives a dropped ssh connection:
#        tmux new -s bench                  (re-attach later: tmux attach -t bench)
#  2. get 16 cores (account dphpc_4gpu, only together with 4 GPUs):
#        srun --pty -A dphpc_4gpu --gpus=4 --ntasks=1 --cpus-per-task=16 \
#             --cpu-bind=none -t 01:00:00 bash --login
#     (add --nodelist=studgpu-nodeXX to use the same machine as other results)
#  3. in that shell:
#        cd ~/DPHPC_Project/Maximilian
#        bash job_student_cluster.sh info   # hardware check only, a few seconds
#        bash job_student_cluster.sh        # build, correctness check, benchmarks
#        exit                               # give the node back (budget!)
#
#  Overrides:  SIZES="64 128" PROCS="4 16" RESULTS=results/try bash job_student_cluster.sh
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")"

SIZES=${SIZES:-"16 32 64 128 256 512"}
PROCS=${PROCS:-"2 4 8 16"}
ITERS=${ITERS:-50}
WARMUP=${WARMUP:-10}
RESULTS=${RESULTS:-results/halves}
HEFFTE_DIR=${HEFFTE_DIR:-$HOME/opt/heffte-$(uname -m)}   # built once per architecture
EXPECT_SOCKETS=${EXPECT_SOCKETS:-2}

# ---- 1. what this session may use ---------------------------------------------
# Only the CPUs in this process's affinity mask count (the SLURM allocation),
# not every CPU of the node.
expand() { tr ',' '\n' <<< "$1" | awk -F- '{ if (NF == 2) for (i = $1; i <= $2; i++) print i; else print $1 }'; }
topo() { cat "/sys/devices/system/cpu/cpu$1/topology/$2" 2>/dev/null || echo "?"; }

allowed=$(awk '/^Cpus_allowed_list/ {print $2}' /proc/self/status)
cpus=$(expand "$allowed")
ncpus=$(wc -w <<< "$cpus")
# one line per allowed CPU: socket  physical-core (= lowest sibling CPU)
map=$(for c in $cpus; do
        core=$(topo "$c" core_cpus_list); [ "$core" = "?" ] && core=$(topo "$c" thread_siblings_list)
        echo "$(topo "$c" physical_package_id) ${core%%[,-]*}"
      done | sort -u)
cores=$(wc -l <<< "$map")
sockets=$(awk '{print $1}' <<< "$map" | sort -u | wc -l)
per_socket=$(awk '{n[$1]++} END {for (s in n) printf "socket %s: %d cores\n", s, n[s]}' <<< "$map" | sort)
balanced=$(awk '{n[$1]++} END {m = -1; ok = 1; for (s in n) { if (m < 0) m = n[s]; else if (n[s] != m) ok = 0 } print ok}' <<< "$map")

report() {
    echo "host            $(hostname)"
    echo "cpu             $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
    echo "allowed CPUs    $allowed  ($ncpus logical)"
    echo "physical cores  $cores   sockets used: $sockets"
    echo "$per_socket" | sed 's/^/                /'
    lscpu | grep -E '^(Thread|Core|Socket|NUMA node)' | sed 's/^/lscpu           /'
    echo "mpirun          $(mpirun --version 2>&1 | head -1)"
    echo "heFFTe          $( [ -e "$HEFFTE_DIR/include/heffte.h" ] && echo "$HEFFTE_DIR" || echo "not found in $HEFFTE_DIR (P07 skipped)")"
    echo "slurm           job=${SLURM_JOB_ID:-none} cpus_on_node=${SLURM_CPUS_ON_NODE:-?} mem_per_node=${SLURM_MEM_PER_NODE:-?}MB"
}

problems=""
[ "$sockets" -eq "$EXPECT_SOCKETS" ] || problems+="- the allocation spans $sockets socket(s), expected $EXPECT_SOCKETS\n"
[ "$balanced" = 1 ] || problems+="- the allocated cores are not split evenly over the sockets: equal (halves) pinning impossible\n"
[ "$cores" -eq "$ncpus" ] || problems+="- $ncpus logical CPUs but only $cores physical cores (hyper-threads); P is limited to $cores\n"

mkdir -p "$RESULTS"
hw="$RESULTS/hardware-$(date +%Y%m%d-%H%M%S).txt"
{ report; if [ -n "$problems" ]; then printf 'PROBLEMS:\n%b' "$problems"; fi; } | tee "$hw"

if [ "${1:-}" = info ]; then exit 0; fi
if [ -n "$problems" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "stopping (FORCE=1 runs anyway). Send this output if it is unclear." >&2
    exit 1
fi

# ---- 2. MPI settings of this cluster (same as jobs/run_list.sbatch) ------------
# - inside SLURM, Open MPI counts too few slots and refuses to start without
#   oversubscribe; the Makefile still binds one rank per core
#   (--map-by ppr:P/2:socket --bind-to core) and the CSV column placement shows
#   the binding each run really got, e.g. 1node:4+4
# - the in-node single-copy path (CMA) is not permitted here; without this every
#   large message fails once and falls back, which distorts the timings
export OMPI_MCA_rmaps_base_oversubscribe=1
export OMPI_MCA_btl_vader_single_copy_mechanism=none

ARGS=(LAUNCHER=mpirun CORES_PER_NODE="$cores" SOCKETS="$sockets"
      SIZES="$SIZES" PROCS="$PROCS" ITERS="$ITERS" WARMUP="$WARMUP" RESULTS="$RESULTS")
[ -e "$HEFFTE_DIR/include/heffte.h" ] && ARGS+=(HEFFTE="$HEFFTE_DIR")

# ---- 3. build on this node, check, measure ------------------------------------
make clean
make "${ARGS[@]}"
make check "${ARGS[@]}"
make bench "${ARGS[@]}"

echo
echo "done: $(pwd)/$RESULTS"
echo "placement column (must read 1node:K+K for every run):"
cut -d, -f1,4,5,8 "$RESULTS"/[SP]*[0-9].csv 2>/dev/null | grep -v '^id' | sort -u | head -40
