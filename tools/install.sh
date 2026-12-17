#!/bin/bash
# Install the team's toolchain (T1): the Intel oneAPI C/C++ compiler (icx, icpx) and oneMKL
# (including the Cluster FFT and ScaLAPACK for T4), in pinned versions, without root.
# Everyone runs the same script and gets exactly the same files.
#
# Usage, from the repository root:
#   tools/install.sh download     on the LOGIN node: download the packages (needs internet, little CPU)
#   sbatch tools/install.sh       as a batch job: unpack them and run the check
#   tools/install.sh check        run the check again later (compiles and runs a small MPI + MKL program)
#   tools/install.sh all          download, unpack and check in one go
#
# Where it installs:
#   DPHPC_OPT=/some/folder tools/install.sh ...    default: /scratch/users/$USER/opt
#   The result is $DPHPC_OPT/oneapi-<version>/ (about 4.1 GB; download 0.8 GB).
#   Not in home: home has only 20 GiB. tools/env.sh must use the same DPHPC_OPT.
#
# Every team member runs this script once, in their own account. The cluster has no team folder
# (checked December 2026: nothing for DPHPC in /work/courses, /work/projects or /scratch, and no
# shared group), and we decided not to open our scratch folders to all cluster users instead.
# The lock file makes every member's install identical.
#
# What exactly is installed: tools/oneapi-<version>.lock lists every package, its size and its
# SHA-256 checksum. The packages come from Intel's public APT repository and are unpacked with
# dpkg-deb, so no root and no installer are needed. tools/pin_oneapi.py writes the lock file;
# run it only to move the whole team to another oneAPI version.
#
# The script can be run again at any time: a finished install is never touched again,
# and a download that is already there (with the right checksum) is not repeated.
#
# Slurm: the node type does not matter for the install (we compile for -march=broadwell, the
# CPU of the 1080 Ti nodes, on any node). Do not add a GPU model here: --gpus=1080ti:1 cuts the
# dphpc account from 4 CPUs to 2 (checked with sbatch --test-only, December 2026; see jobs/submit.sh).
#SBATCH --job-name=dphpc-install
#SBATCH --account=dphpc
#SBATCH --ntasks=1
#SBATCH --time=00:30:00
#SBATCH --output=install-%j.log

set -euo pipefail

# ---------------------------------------------------------------------------------------------
# The pinned version. The lock file next to this script says exactly which files belong to it.
# ---------------------------------------------------------------------------------------------
ONEAPI_VERSION=2026.2
REPO_URL=https://apt.repos.intel.com/oneapi

# Inside a batch job, $0 is a copy of this script in Slurm's spool folder: use the submit folder.
REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
LOCK=${REPO}/tools/oneapi-${ONEAPI_VERSION}.lock
OPT=${DPHPC_OPT:-/scratch/users/${USER}/opt}
ONEAPI=${OPT}/oneapi-${ONEAPI_VERSION}      # the version is in the folder name, so two versions never mix
DOWNLOADS=${OPT}/downloads/oneapi-${ONEAPI_VERSION}

log() { echo "[install $(date +%H:%M:%S)] $*"; }
die() { echo "[install] ERROR: $*" >&2; exit 1; }

# The lock file without its comment lines: "sha256 size path-in-repository" per package.
packages() {
    [[ -f ${LOCK} ]] || die "${LOCK} is missing"
    grep -v '^#' "${LOCK}"
}

# ---------------------------------------------------------------------------------------------
# Step 1: download (the login node is fine: it needs internet, not CPU)
# ---------------------------------------------------------------------------------------------
do_download() {
    mkdir -p "${DOWNLOADS}"
    local sha size path file n=0
    while read -r sha size path; do
        file=${DOWNLOADS}/$(basename "${path}")
        n=$((n + 1))
        if [[ -f ${file} ]] && echo "${sha}  ${file}" | sha256sum --check --status; then
            continue
        fi
        log "downloading $(basename "${path}") ($((size / 1000000)) MB)"
        curl --fail --silent --show-error --location --retry 3 --output "${file}.part" "${REPO_URL}/${path}"
        echo "${sha}  ${file}.part" | sha256sum --check --status \
            || die "wrong checksum for $(basename "${path}"): the download is broken, or Intel replaced the file"
        mv "${file}.part" "${file}"
    done < <(packages)
    log "all ${n} packages downloaded and checked, in ${DOWNLOADS}"
}

# ---------------------------------------------------------------------------------------------
# Step 2: unpack (batch job: login nodes allow only 0.5 cores sustained)
# ---------------------------------------------------------------------------------------------
unpack_deb() {   # arguments: DEB TARGET-FOLDER
    if command -v dpkg-deb > /dev/null; then
        dpkg-deb -x "$1" "$2"
    else   # a .deb is an ar archive; the files are in data.tar.*
        local member
        member=$(ar t "$1" | grep '^data\.tar')
        ar p "$1" "${member}" > "$2/${member}"
        tar -x -C "$2" -f "$2/${member}"      # tar recognizes the compression (xz, zstd) itself
        rm "$2/${member}"
    fi
}

do_install() {
    if [[ -f ${ONEAPI}/VERSIONS.txt ]]; then
        log "already installed: ${ONEAPI}"
        return
    fi
    log "host=$(hostname) job=${SLURM_JOB_ID:-none}"

    # Unpack into a temporary folder and rename it only at the very end: a job that is killed
    # halfway leaves no install that looks complete.
    local tmp sha size path file
    rm -rf "${ONEAPI}".tmp-*
    tmp=$(mktemp -d "${ONEAPI}.tmp-XXXX")
    while read -r sha size path; do
        file=${DOWNLOADS}/$(basename "${path}")
        [[ -f ${file} ]] || die "${file} is missing: run 'tools/install.sh download' on the login node first"
        echo "${sha}  ${file}" | sha256sum --check --status || die "wrong checksum: ${file} (delete it and download again)"
        log "unpacking $(basename "${path}")"
        unpack_deb "${file}" "${tmp}"
    done < <(packages)

    # The packages unpack to opt/intel/oneapi/<component>/<version>/. Intel's post-install scripts,
    # which we do not run, would only add "latest" links and register the packages with apt.
    mv "${tmp}/opt/intel/oneapi" "${ONEAPI}"
    rm -rf "${tmp}"

    # Record exactly what is installed, for the report.
    {
        echo "Intel oneAPI ${ONEAPI_VERSION}, installed $(date -Is) on $(hostname) by ${USER} with tools/install.sh"
        echo "lock file sha256: $(sha256sum "${LOCK}" | cut -d' ' -f1)"
        echo "icx: $("${ONEAPI}/compiler/${ONEAPI_VERSION}/bin/icx" --version | head -1)"
        echo "packages:"
        packages | awk '{ n = split($3, p, "/"); print "  " p[n] }'
    } > "${ONEAPI}/VERSIONS.txt.tmp"
    mv "${ONEAPI}/VERSIONS.txt.tmp" "${ONEAPI}/VERSIONS.txt"    # written last: marks the install as complete
    log "installed into ${ONEAPI} ($(du -sh "${ONEAPI}" | cut -f1))"
}

# ---------------------------------------------------------------------------------------------
# Step 3: check that icx, icpx, MKL and the system's Open MPI work together
# ---------------------------------------------------------------------------------------------
do_check() {
    [[ -f ${ONEAPI}/VERSIONS.txt ]] || die "nothing installed in ${ONEAPI} yet"
    local dir
    dir=$(mktemp -d "${OPT}/check-XXXX")
    # shellcheck disable=SC2064
    trap "rm -rf '${dir}'" EXIT

    # Only what the check needs; tools/env.sh does the same for real work.
    # The order is that of Intel's setvars.sh: UMF (needed by the compiler's runtime) first.
    # SETVARS_CALL=1 tells the compiler's vars.sh that its dependencies are set up, which they are.
    # Intel's vars.sh scripts use unset variables, so they fail under set -u: switch it off meanwhile.
    set +u
    local v
    for v in umf/1.2 compiler/${ONEAPI_VERSION} mkl/${ONEAPI_VERSION}; do
        # shellcheck disable=SC1090
        SETVARS_CALL=1 source "${ONEAPI}/${v}/env/vars.sh" > /dev/null
    done
    set -u
    export OMPI_CC=icx OMPI_CXX=icpx

    log "icx:   $(icx --version | head -1)"
    log "mpicc: $(mpicc --version | head -1)"
    mpicc --version | grep -q 'Intel' || die "mpicc does not use icx (OMPI_CC is ignored?)"

    # MPI and an MKL FFT, compiled with the team's flags. The FFT of a unit impulse is all ones.
    cat > "${dir}/check.c" <<'EOF'
#include <mpi.h>
#include <stdio.h>
#include <mkl_dfti.h>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MKL_Complex16 x[8] = {{1, 0}};
    DFTI_DESCRIPTOR_HANDLE h;
    MKL_LONG st = DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 1, 8);
    if (!st) st = DftiCommitDescriptor(h);
    if (!st) st = DftiComputeForward(h, x);
    DftiFreeDescriptor(&h);
    int ok = !st;
    for (int i = 0; i < 8; i++) ok = ok && x[i].real == 1.0 && x[i].imag == 0.0;
    printf("rank %d of %d: MKL FFT %s\n", rank, size, ok ? "ok" : "WRONG");
    MPI_Finalize();
    return !ok;
}
EOF
    # C++ (icpx with the system's libstdc++) is needed later for heFFTe and COSTA (T4).
    cat > "${dir}/check.cpp" <<'EOF'
#include <mpi.h>
#include <complex>
#include <iostream>
#include <vector>
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    std::vector<std::complex<double>> v(4, {1.0, 2.0});
    std::cout << "C++ ok: " << v[3] << "\n";
    MPI_Finalize();
}
EOF
    local flags="-O3 -march=broadwell -fp-model=precise"
    # shellcheck disable=SC2086
    mpicc ${flags} "${dir}/check.c" -o "${dir}/check_c" -qmkl=sequential
    # shellcheck disable=SC2086
    mpicxx ${flags} "${dir}/check.cpp" -o "${dir}/check_cpp"
    # The same mpirun options as jobs/run_list.sbatch.
    mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none -np 2 "${dir}/check_c"
    mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none -np 1 "${dir}/check_cpp"
    log "check passed"
}

# ---------------------------------------------------------------------------------------------
cd "${REPO}"
case ${1:-install} in
    download) do_download ;;
    install)  do_install; do_check ;;
    check)    do_check ;;
    all)      do_download; do_install; do_check ;;
    *)        die "unknown step '$1' (use download, install, check or all)" ;;
esac
