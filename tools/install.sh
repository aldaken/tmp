#!/bin/bash
# Install the team's toolchain, in pinned versions, without root. Everyone runs the same script and
# gets exactly the same files.
#   T1: the Intel oneAPI C/C++ compiler (icx, icpx) and oneMKL (with the Cluster FFT and ScaLAPACK)
#   T4: the libraries heFFTe (MKL backend), 2DECOMP&FFT (MKL backend, gfortran) and COSTA,
#       built from source with that compiler (versions and commits in tools/versions.sh)
#
# Usage, from the repository root:
#   tools/install.sh download     on the LOGIN node: download packages and sources (needs internet, little CPU)
#   sbatch tools/install.sh       as a batch job: unpack, build the libraries, run the checks
#     on Euler:  sbatch -A public --ntasks=4 --mem-per-cpu=4G tools/install.sh   (these override the #SBATCH lines)
#   tools/install.sh check        run the checks again later (small MPI + MKL program, one per library)
#   tools/install.sh all          everything in one go
#
# Where it installs:
#   DPHPC_OPT=/some/folder tools/install.sh ...    default: opt/ in tools/site.sh's
#   DPHPC_BASE (/scratch/users/$USER on the student cluster, /cluster/home/$USER on Euler)
#   oneapi-<version>/ (about 2.3 GB on the cluster; download 0.8 GB), heffte-<v>/, 2decomp-fft-<v>/,
#   costa-<v>/ (small), sources in src/, build logs in logs/.
#   Not in the student cluster's home: it has only 20 GiB. tools/env.sh must use the same DPHPC_OPT.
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

# Inside a batch job, $0 is a copy of this script in Slurm's spool folder: use the submit folder.
REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}

# The pinned version (tools/versions.sh). The lock file says exactly which files belong to it.
# shellcheck source=tools/versions.sh
source "${REPO}/tools/versions.sh"
# shellcheck source=tools/site.sh
source "${REPO}/tools/site.sh"
REPO_URL=https://apt.repos.intel.com/oneapi
LOCK=${REPO}/tools/oneapi-${ONEAPI_VERSION}.lock
OPT=${DPHPC_OPT:-${DPHPC_BASE}/opt}
ONEAPI=${OPT}/oneapi-${ONEAPI_VERSION}      # the version is in the folder name, so two versions never mix
DOWNLOADS=${OPT}/downloads/oneapi-${ONEAPI_VERSION}
SOURCES=${OPT}/src
LOGS=${OPT}/logs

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

    fetch_source heffte      "${HEFFTE_VERSION}" "${HEFFTE_COMMIT}" https://github.com/icl-utk-edu/heffte.git
    fetch_source 2decomp-fft "${DECOMP_VERSION}" "${DECOMP_COMMIT}" https://github.com/2decomp-fft/2decomp-fft.git
    fetch_source costa       "${COSTA_VERSION}"  "${COSTA_COMMIT}"  https://github.com/eth-cscs/COSTA.git
}

# The source of one library at its release tag, checked against the pinned commit.
fetch_source() {   # arguments: NAME VERSION COMMIT URL
    local dir=${SOURCES}/$1-$2 got
    if [[ -d ${dir} && $(git -C "${dir}" rev-parse HEAD 2> /dev/null) == "$3" ]]; then
        log "already downloaded: $1 $2"
        return
    fi
    log "downloading $1 $2"
    rm -rf "${dir}"
    mkdir -p "${SOURCES}"
    git clone --quiet --depth 1 --branch "v$2" "$4" "${dir}" 2> /dev/null || die "cannot clone $4 (tag v$2)"
    got=$(git -C "${dir}" rev-parse HEAD)
    [[ ${got} == "$3" ]] || die "$1 tag v$2 is commit ${got}, but tools/versions.sh pins $3"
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
    mkdir -p "${OPT}"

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
# Step 3: build the libraries (T4) with the team's compiler and flags
# ---------------------------------------------------------------------------------------------
# A value from flags.mk, so the libraries get exactly the flags of our own code.
flags_mk() { make -s --no-print-directory -f "${REPO}/flags.mk" --eval "print-var: ; @echo \$($1)" print-var; }

build_lib() {   # arguments: NAME VERSION CMAKE-OPTIONS...
    local name=$1 version=$2 prefix src build logfile
    shift 2
    prefix=${OPT}/${name}-${version}
    src=${SOURCES}/${name}-${version}
    logfile=${LOGS}/${name}-${version}.log
    if [[ -f ${prefix}/.installed ]]; then
        log "already installed: ${name} ${version}"
        return
    fi
    [[ -d ${src} ]] || die "${src} is missing: run 'tools/install.sh download' on the login node first"
    mkdir -p "${LOGS}"
    rm -rf "${prefix}" "${OPT}/build-${name}"
    build=${OPT}/build-${name}
    log "building ${name} ${version} (log: ${logfile})"
    if ! { cmake -S "${src}" -B "${build}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="${prefix}" "$@" \
           && cmake --build "${build}" -j "${SLURM_CPUS_ON_NODE:-4}" \
           && cmake --install "${build}"; } > "${logfile}" 2>&1; then
        tail -20 "${logfile}" >&2
        die "building ${name} failed, see ${logfile}"
    fi
    rm -rf "${build}"
    date -Is > "${prefix}/.installed"    # written last: marks the install as complete
}

do_install_libs() {
    export DPHPC_OPT=${OPT} DPHPC_COMPILER=intel
    # shellcheck source=tools/env.sh
    source "${REPO}/tools/env.sh"
    local cflags fflags
    cflags=$(flags_mk OPTFLAGS)
    fflags=$(flags_mk FFLAGS)

    # heFFTe: C++, MKL backend. MKL's threading library is passed as a STRING: heFFTe declares it as
    # a path, and CMake would otherwise turn "mkl_sequential" into "<current folder>/mkl_sequential".
    build_lib heffte "${HEFFTE_VERSION}" \
        -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_CXX_FLAGS="${cflags}" -DBUILD_SHARED_LIBS=ON \
        -DHeffte_ENABLE_MKL=ON -DHeffte_ENABLE_FFTW=OFF -DHeffte_MKL_THREAD_LIBS:STRING=mkl_sequential

    # 2DECOMP&FFT: Fortran, built with gfortran (Open MPI's Fortran module exists only for gfortran;
    # the workplan allows this). FFT backend: MKL, with MKL's MPI layer for Open MPI (default: Intel MPI).
    # 2DECOMP forces its own flags, including -march=native (the CPU of the build node), unless
    # FLAGS_SET is given: then we pass its base flags (cmake/compilers/D2D_flags_gnu.cmake) plus ours.
    FC=mpif90 build_lib 2decomp-fft "${DECOMP_VERSION}" -DFLAGS_SET=1 \
        -DCMAKE_Fortran_FLAGS="-cpp -std=f2008 -ffree-line-length-none -fallow-argument-mismatch ${fflags}" \
        -DCMAKE_Fortran_FLAGS_RELEASE= -DFFT_Choice=mkl -DMKL_MPI=openmpi

    # COSTA: C++ library only. Its tests and mini-apps need ScaLAPACK, which COSTA's transform does not.
    build_lib costa "${COSTA_VERSION}" \
        -DCMAKE_CXX_COMPILER=mpicxx -DCMAKE_CXX_FLAGS="${cflags}" \
        -DCOSTA_SCALAPACK=OFF -DCOSTA_WITH_TESTS=OFF -DCOSTA_WITH_APPS=OFF
}

# ---------------------------------------------------------------------------------------------
# Step 4: check that icx, icpx, MKL, the system's Open MPI and the libraries work together
# ---------------------------------------------------------------------------------------------
do_check() {
    [[ -f ${ONEAPI}/VERSIONS.txt ]] || die "nothing installed in ${ONEAPI} yet"
    local dir
    dir=$(mktemp -d "${OPT}/check-XXXX")
    # shellcheck disable=SC2064
    trap "rm -rf '${dir}'" EXIT

    # Exactly the environment every job uses.
    # shellcheck source=tools/env.sh
    export DPHPC_OPT=${OPT} DPHPC_COMPILER=intel
    source "${REPO}/tools/env.sh"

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

    # The libraries: one small program each (tools/checks/), built with flags.mk's library variables,
    # on 1 and 4 ranks. Each prints one line ending in "ok" and fails if a result is wrong.
    local c p
    make -s -C "${REPO}/tools/checks" OUT="${dir}"
    for c in heffte 2decomp costa cdft; do
        for p in 1 4; do
            mpirun --oversubscribe --mca btl_vader_single_copy_mechanism none -np "${p}" "${dir}/check_${c}" \
                | grep -E 'ok$|WRONG' || die "check_${c} failed on ${p} ranks"
        done
    done
    log "check passed"
}

# ---------------------------------------------------------------------------------------------
cd "${REPO}"
case ${1:-install} in
    download) do_download ;;
    install)  do_install; do_install_libs; do_check ;;
    check)    do_check ;;
    all)      do_download; do_install; do_install_libs; do_check ;;
    *)        die "unknown step '$1' (use download, install, check or all)" ;;
esac
