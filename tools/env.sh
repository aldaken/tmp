# shellcheck shell=bash
# Set up the team's toolchain in the current shell or job (T1). Source it, do not run it:
#
#   source tools/env.sh                             Intel compiler (icx, icpx) + oneMKL, the default
#   export DPHPC_COMPILER=gcc; source tools/env.sh  fallback: gcc + oneMKL (state it in the report)
#
# Afterwards `mpicc` / `mpicxx` (the cluster's Open MPI 4.1.6) call icx / icpx, MKL is found, and
# `make` picks up the team flags from flags.mk. Every job script sources this file.
#
# Settings (environment variables, all optional). Export them BEFORE sourcing: in bash, `X=1 source ...`
# sets X only while this file is read, so make would not see it afterwards.
#   DPHPC_OPT       where tools/install.sh installed oneAPI (default: opt/ in tools/site.sh's
#                   DPHPC_BASE: /scratch/users/$USER on the student cluster, /cluster/home/$USER on Euler)
#   DPHPC_COMPILER  intel (default) or gcc
#   DPHPC_QUIET=1   no summary line
#   OMP_NUM_THREADS, MKL_NUM_THREADS   default 1 (the workplan's rule); set them before sourcing to
#                   change them, e.g. for the 16-thread run of T5: export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
#
# Safe to source from scripts with `set -euo pipefail`, and safe to source twice.

_dphpc_env_load() {
    local root opt oneapi v
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    # shellcheck source=tools/versions.sh
    source "${root}/tools/versions.sh"
    # shellcheck source=tools/site.sh
    source "${root}/tools/site.sh" || return 1

    opt=${DPHPC_OPT:-${DPHPC_BASE}/opt}
    oneapi=${opt}/oneapi-${ONEAPI_VERSION}
    export DPHPC_OPT=${opt}
    export DPHPC_COMPILER=${DPHPC_COMPILER:-intel}
    export DPHPC_ONEAPI=${oneapi}
    # Libraries (T4), used by flags.mk. They may not be installed yet: only programs that use them need them.
    export DPHPC_HEFFTE=${opt}/heffte-${HEFFTE_VERSION}
    export DPHPC_2DECOMP=${opt}/2decomp-fft-${DECOMP_VERSION}
    export DPHPC_COSTA=${opt}/costa-${COSTA_VERSION}

    case ${DPHPC_COMPILER} in intel | gcc) ;; *)
        echo "tools/env.sh: DPHPC_COMPILER=${DPHPC_COMPILER} is not known (use intel or gcc)" >&2
        return 1 ;;
    esac
    if [[ ! -f ${oneapi}/VERSIONS.txt ]]; then
        echo "tools/env.sh: no oneAPI ${ONEAPI_VERSION} in ${oneapi}." >&2
        echo "  Install it once: tools/install.sh download && sbatch tools/install.sh" >&2
        echo "  (or set DPHPC_OPT to the folder you installed into)" >&2
        return 1
    fi

    # Euler: Open MPI 4.1.6 (the student cluster's version) and CMake come from modules. Only once: a
    # second `module purge` would drop them from PATH while Intel's scripts below are skipped.
    if [[ ${DPHPC_SITE} == euler && ${_DPHPC_ENV_DONE:-} != "${DPHPC_COMPILER}:${oneapi}" ]]; then
        # a non-interactive shell (nohup, some job shells) may not have the module command yet
        command -v module > /dev/null 2>&1 || source /etc/profile > /dev/null 2>&1
        module purge > /dev/null 2>&1
        module load stack/2024-06 gcc/12.2.0 openmpi/4.1.6 cmake/3.27.7 > /dev/null 2>&1
        if ! command -v mpicc > /dev/null; then
            echo "tools/env.sh: could not load Euler's modules (stack/2024-06 gcc/12.2.0 openmpi/4.1.6)" >&2
            return 1
        fi
    fi

    # Intel's own scripts set PATH, LD_LIBRARY_PATH, CPATH, MKLROOT, ... in the order of Intel's
    # setvars.sh: UMF (a dependency of the compiler's runtime) first. SETVARS_CALL=1 tells the
    # compiler's script that this dependency is taken care of (otherwise it prints a warning).
    # Sourcing twice is skipped, so PATH does not grow.
    if [[ ${_DPHPC_ENV_DONE:-} != "${DPHPC_COMPILER}:${oneapi}" ]]; then
        local parts=("umf/${UMF_VERSION}" "mkl/${ONEAPI_VERSION}")
        [[ ${DPHPC_COMPILER} == intel ]] && parts=("umf/${UMF_VERSION}" "compiler/${ONEAPI_VERSION}" "mkl/${ONEAPI_VERSION}")
        for v in "${parts[@]}"; do
            # shellcheck disable=SC1090
            SETVARS_CALL=1 source "${oneapi}/${v}/env/vars.sh" > /dev/null || return 1
        done
        export _DPHPC_ENV_DONE=${DPHPC_COMPILER}:${oneapi}
    fi

    # Open MPI's wrappers (mpicc, mpicxx) call these compilers instead of gcc/g++.
    if [[ ${DPHPC_COMPILER} == intel ]]; then
        export OMPI_CC=icx OMPI_CXX=icpx
    else
        unset OMPI_CC OMPI_CXX
    fi

    # One thread per rank unless the caller chose otherwise.
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
    export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

    if [[ ${DPHPC_QUIET:-0} != 1 ]]; then
        echo "[env] $(mpicc --version | head -1) | oneMKL ${ONEAPI_VERSION} | ${oneapi}" \
             "| OMP_NUM_THREADS=${OMP_NUM_THREADS} MKL_NUM_THREADS=${MKL_NUM_THREADS}" >&2
    fi
}

# Intel's scripts use unset variables and may return non-zero on harmless checks, which would stop
# a caller that uses `set -eu`. So switch both off while loading and restore the caller's settings.
_dphpc_env_opts=$-
set +eu
_dphpc_env_load
_dphpc_env_rc=$?
[[ ${_dphpc_env_opts} == *e* ]] && set -e
[[ ${_dphpc_env_opts} == *u* ]] && set -u
unset -f _dphpc_env_load
unset _dphpc_env_opts
# shellcheck disable=SC2317   # return works when sourced, which is the only intended use
return "${_dphpc_env_rc}" 2> /dev/null || exit "${_dphpc_env_rc}"
