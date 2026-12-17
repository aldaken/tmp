# shellcheck shell=bash
# The pinned toolchain versions, read by tools/install.sh and tools/env.sh.
# Changing ONEAPI_VERSION needs a matching tools/oneapi-<version>.lock (tools/pin_oneapi.py writes it),
# and every team member runs tools/install.sh again.
ONEAPI_VERSION=2026.2
UMF_VERSION=1.2      # unified memory framework, a dependency of the compiler's runtime (see the lock file)
