# shellcheck shell=bash
# The pinned toolchain versions, read by tools/install.sh and tools/env.sh.
# Changing ONEAPI_VERSION needs a matching tools/oneapi-<version>.lock (tools/pin_oneapi.py writes it),
# and every team member runs tools/install.sh again.
ONEAPI_VERSION=2026.2
UMF_VERSION=1.2      # unified memory framework, a dependency of the compiler's runtime (see the lock file)

# Libraries (T4): built from source by tools/install.sh with the compiler above. The commit is checked
# after download, so a moved tag cannot change what we build.
HEFFTE_VERSION=2.4.1  HEFFTE_COMMIT=6e16996e5a3eb65c60fd62fd4d93c4b2df833033  # github.com/icl-utk-edu/heffte
DECOMP_VERSION=2.2.0  DECOMP_COMMIT=4db5a878a2727e6682b28704560614db0efe6607  # github.com/2decomp-fft/2decomp-fft
COSTA_VERSION=2.3.3   COSTA_COMMIT=02d8ff6b069b75039d7f75f32ced7c566d413e4b   # github.com/eth-cscs/COSTA
