# Toolchain (T1)

Every experiment is built with the same compiler, the same libraries and the same flags:

| What | Value |
|---|---|
| Compiler | Intel oneAPI DPC++/C++ Compiler 2026.2.1 (`icx`, `icpx`) |
| Libraries | Intel oneMKL 2026.2 (sequential; includes the Cluster FFT and ScaLAPACK) |
| MPI | the cluster's Open MPI 4.1.6 (`/usr/bin/mpicc`), calling `icx` / `icpx` |
| Flags | `-O3 -march=broadwell -fp-model=precise` ([flags.mk](../flags.mk)) |
| Threads | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` |

The cluster has no Intel compiler and no team folder, so **every team member installs it once in their
own account** with the script below. All installs are identical: every file is pinned by its checksum.

## Install once (about 2 minutes, 2.3 GB in your scratch)

On the cluster, from the repository root:

```bash
tools/install.sh download    # on the login node: downloads 0.8 GB from Intel and checks every file
sbatch tools/install.sh      # unpacks into /scratch/users/$USER/opt/oneapi-2026.2 and tests it
```

The job writes `install-<jobid>.log`. It must end with `check passed`. Running the script again does
no harm: whatever is already there is skipped.

## Build

In every new shell, before `make`:

```bash
source tools/env.sh
make -C leo redist
```

`env.sh` prints one line, e.g. `[env] Intel(R) oneAPI DPC++/C++ Compiler 2026.2.1 ... OMP_NUM_THREADS=1 ...`.
Without it, `make` stops with: `mpicc does not call the Intel compiler: run 'source tools/env.sh' first`.

## Run

Use [jobs/submit.sh](../jobs/submit.sh) as before: [jobs/run_list.sbatch](../jobs/run_list.sbatch)
sources `tools/env.sh` itself. A job script of your own must do the same:

```bash
source tools/env.sh
```

`env.sh` works in scripts with `set -euo pipefail`. If oneAPI is not installed, it stops the script with
a message that says what to do.

Run only on the 1080 Ti nodes: ask for `--gpus=4 --prefer=1080ti`, **not** `--gpus=1080ti:4`, which
gets only 8 CPUs instead of 16. `submit.sh` already does this, and `run_list.sbatch` stops right away on
any other node (see `jobs/submit.sh` for details).

## Your own Makefile

```make
include ../flags.mk                     # path from your Makefile to the repository root
CFLAGS = $(OPTFLAGS) -std=c11 -Wall     # add only flags that do not change speed (-std, -W, -I, -D)

prog: prog.c
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' $< -o $@ $(MKL_LIBS)
```

| Variable | Meaning |
|---|---|
| `MPICC`, `MPICXX` | `mpicc`, `mpicxx` (calling `icx`, `icpx`) |
| `OPTFLAGS` | the team's optimization flags, for C and C++ |
| `MKL_LIBS` | link sequential oneMKL (`-qmkl=sequential`) |
| `BUILD_INFO` | compiler, version and flags in one string without commas, for the CSV column `build` (e.g. `icx-2026.2.1 -O3 -march=broadwell -fp-model=precise`) |

## Settings

Export them **before** `source tools/env.sh`. (In bash, `X=1 source tools/env.sh` keeps `X` only
while the file is read, so `make` would not see it.)

| Variable | Default | Use |
|---|---|---|
| `DPHPC_OPT` | `/scratch/users/$USER/opt` | the folder `install.sh` installs into and `env.sh` reads from |
| `DPHPC_COMPILER` | `intel` | `gcc`: the fallback (gcc with the same `flags.mk` and oneMKL); the report must say so |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | `1` | e.g. `16` for the multi-threaded run of T5 |
| `DPHPC_QUIET` | `0` | `1`: no summary line |
| `REQUIRE_CPU` (job script) | `E5-2630 v4` | empty: run on any node, e.g. for tests |

## Files

| File | Purpose |
|---|---|
| `install.sh` | download, unpack and test oneAPI (`download`, `install`, `check`, `all`) |
| `env.sh` | set up the compiler, MKL and threads in a shell or job |
| `versions.sh` | the oneAPI version, used by both scripts |
| `oneapi-2026.2.lock` | the 28 Intel packages of this version, with size and SHA-256 |
| `pin_oneapi.py` | writes the lock file (only to move the team to another version) |
| [`../flags.mk`](../flags.mk) | compiler flags for every Makefile |

How it works: the packages come from Intel's public APT repository and are unpacked with `dpkg-deb`, so
no root and no Intel installer are needed. Left out are the GPU parts of MKL and the 450 MB debugger.

## Changing the version

Only for the whole team at once, because results built with different versions are not comparable:

```bash
python3 tools/pin_oneapi.py 2026.3 > tools/oneapi-2026.3.lock
# set ONEAPI_VERSION=2026.3 in tools/versions.sh (and UMF_VERSION if the lock file has another umf package)
```

Then every member runs the install again. The old version stays in its own folder.

## Problems

| Message | Fix |
|---|---|
| `tools/env.sh: no oneAPI 2026.2 in ...` | install first, or set `DPHPC_OPT` to where you installed it |
| `mpicc does not call the Intel compiler` | `source tools/env.sh` in this shell |
| `wrong checksum ...` | delete the named file and run `tools/install.sh download` again |
| `WRONG NODE: ...` in a job log | Slurm gave a node with another CPU; submit the same rows again |
| `Disk quota exceeded` | the install must go to scratch, not home (`DPHPC_OPT`) |
