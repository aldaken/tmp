#!/bin/bash
# T9/T10 correctness matrix on small shapes: slab and pencil, every grid pr x pc of P = 1, 2, 4, 8, 16, the
# methods alltoallv, p2p, alltoallw, and the input/output modes native, block, root and root-slab (each
# with the same method for its input/output transposes; plus a few runs with another --io-method). For
# each run: the plane-wave check
# passes (forward and round trip), both CSV rows say correct=yes, and the error against the P = 1 run of
# the same decomposition is below 1e-12. Then a build with one wrong value (fft3d_broken) must fail.
# Ranks are oversubscribed: run it inside a small job, or locally with a few cores.
#   make -C Personal/vatsal/t9_fft test        (SHAPES="32,16,48 ..." PS="1 2 4" to narrow it down)
set -uo pipefail
cd "$(dirname "$0")"
SHAPES=${SHAPES:-"32,16,48 16,32,32"}
PS=${PS:-"1 2 4 8 16"}
METHODS=${METHODS:-"alltoallv p2p alltoallw"}
IOS=${IOS:-"native block root root-slab"}
MPIRUN=${MPIRUN:-"mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none"}
TMP=$(mktemp -d "${TMPDIR:-/tmp}/t9test.XXXXXX")
trap 'rm -rf "${TMP}"' EXIT
common="--iters 2 --warmup 1 --rot-k 1 --ref ${TMP} -v"
pass=0 fail=0

check() {   # name, output file, expected CSV rows with correct=yes
    local ok=1
    grep -q '^\[check\].*: ok$' "$2" || ok=0
    [[ $(grep -c ',yes,cpu,' "$2") == "$3" ]] || ok=0
    local e
    e=$(sed -n 's/^\[ref\] error against P = 1: forward max \([^ ]*\) l2 [^ ]*, backward max \([^ ]*\) l2.*/\1 \2/p' "$2")
    if [[ -n $3 && $3 != 0 ]]; then
        [[ -n ${e} ]] && awk -v e="${e}" 'BEGIN { split(e, a, " "); exit !(a[1] >= 0 && a[1] < 1e-12 && a[2] >= 0 && a[2] < 1e-12) }' || ok=0
    fi
    if (( ok )); then pass=$((pass + 1)); echo "ok    $1  (P=1 error: ${e:-none})"
    else fail=$((fail + 1)); echo "FAIL  $1"; sed 's/^/      /' "$2" | head -20; fi
}

for shape in ${SHAPES}; do
    IFS=, read -r nx ny nz <<< "${shape}"
    dims="--Nx ${nx} --Ny ${ny} --Nz ${nz}"
    for d in slab pencil; do
        ${MPIRUN} -np 1 ./fft3d --decomp ${d} ${dims} ${common} --write-ref --ref-only > "${TMP}/out" 2>&1
        grep -q '^\[ref\] wrote' "${TMP}/out" || { echo "FAIL  writing the P=1 reference ${d} ${shape}"; cat "${TMP}/out"; exit 1; }
    done
    for P in ${PS}; do
        grids="1,${P}"
        for (( pr = 2; pr <= P; pr++ )); do (( P % pr == 0 )) && grids+=" ${pr},$(( P / pr ))"; done
        for m in ${METHODS}; do
            for io in ${IOS}; do
                ${MPIRUN} -np "${P}" ./fft3d --decomp slab --method "${m}" --io ${io} ${dims} ${common} > "${TMP}/out" 2>&1
                check "${shape} P=${P} slab 1x${P} ${m} ${io}" "${TMP}/out" 2
                for g in ${grids}; do
                    IFS=, read -r pr pc <<< "${g}"
                    ${MPIRUN} -np "${P}" ./fft3d --decomp pencil --pr "${pr}" --pc "${pc}" --method "${m}" --io ${io} \
                        ${dims} ${common} > "${TMP}/out" 2>&1
                    check "${shape} P=${P} pencil ${pr}x${pc} ${m} ${io}" "${TMP}/out" 2
                done
            done
        done
    done
done

# --io-method other than --method, for the root modes: alltoallw, and T8's shared-memory window (shm;
# slab_in/slab_out then use --method, so p2p is tried too)
shape=${SHAPES%% *}; IFS=, read -r nx ny nz <<< "${shape}"
for P in 1 4 8; do
    for io in root root-slab; do
        for d in slab pencil; do
            for iom in alltoallw shm; do
                [[ ${P} == 1 && ${iom} == alltoallw ]] && continue
                for m in alltoallv p2p; do
                    [[ ${iom} == alltoallw && ${m} == p2p ]] && continue
                    ${MPIRUN} -np "${P}" ./fft3d --decomp ${d} --method ${m} --io ${io} --io-method ${iom} \
                        --Nx ${nx} --Ny ${ny} --Nz ${nz} ${common} > "${TMP}/out" 2>&1
                    check "${shape} P=${P} ${d} ${m} ${io} io-method ${iom}" "${TMP}/out" 2
                done
            done
        done
    done
done

# shm with buffer rotation: rank 0's tensors are 3 sets of each window, the shared one included
for d in slab pencil; do
    ${MPIRUN} -np 4 ./fft3d --decomp ${d} --io root-slab --io-method shm --Nx ${nx} --Ny ${ny} --Nz ${nz} \
        --iters 6 --warmup 2 --rot-k 3 --ref ${TMP} -v > "${TMP}/out" 2>&1
    check "${shape} P=4 ${d} root-slab io-method shm rot-k 3" "${TMP}/out" 2
done

# shm is only for the stages to and from rank 0: refused for --method and for the other io modes
for args in "--method shm" "--io native --io-method shm" "--io block --io-method shm"; do
    if ${MPIRUN} -np 2 ./fft3d ${args} --Nx ${nx} --Ny ${ny} --Nz ${nz} ${common} > "${TMP}/out" 2>&1; then
        fail=$((fail + 1)); echo "FAIL  ${args} was accepted"
    else
        pass=$((pass + 1)); echo "ok    ${args} is refused"
    fi
done

# A wrong result must be reported: correct=NO, no timing, exit code 2, error against P = 1 > 0.
for d in slab pencil; do for io in native root "root --io-method shm"; do
    ${MPIRUN} -np 4 ./fft3d_broken --decomp ${d} --io ${io} --Nx ${nx} --Ny ${ny} --Nz ${nz} ${common} > "${TMP}/out" 2>&1
    rc=$?
    if (( rc == 2 )) && grep -q 'WRONG' "${TMP}/out" && [[ $(grep -c ',NO,cpu,' "${TMP}/out") == 2 ]] \
        && ! grep -q 'forward max 0.00e+00' "${TMP}/out"; then
        pass=$((pass + 1)); echo "ok    broken ${d} ${io} build is reported as wrong"
    else
        fail=$((fail + 1)); echo "FAIL  broken ${d} ${io} build was not caught (exit ${rc})"; sed 's/^/      /' "${TMP}/out" | head -20
    fi
done; done
echo "${pass} passed, ${fail} failed"
(( fail == 0 ))
