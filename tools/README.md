# Toolchain (T1)

Everything is built with Intel `icx`/`icpx` 2026.2.1, oneMKL 2026.2 and the cluster's Open MPI 4.1.6,
using the flags in [flags.mk](../flags.mk) (`-O3 -march=broadwell -fp-model=precise`) and one thread per rank.
The same script builds the libraries for M4 and the library FFTs (T4): heFFTe 2.4.1, 2DECOMP&FFT 2.2.0
(with gfortran) and COSTA 2.3.3, plus oneMKL's Cluster FFT.

## Install once

Each team member installs it in their own account (2.3 GB in scratch). From the repository root on the cluster:

```bash
tools/install.sh download    # login node: downloads and checks the pinned packages and sources
sbatch tools/install.sh      # installs into /scratch/users/$USER/opt, builds the libraries, tests all
# on Euler (installs into /cluster/home/$USER/opt):
sbatch -A public --ntasks=4 --mem-per-cpu=4G tools/install.sh
```

The log `install-<jobid>.log` must end with `check passed`.

## Build and run

```bash
source tools/env.sh          # in every new shell, before make
make -C Source
```

`jobs/run_list.sbatch` sources `env.sh` itself. Your own job scripts must too.

In your own Makefile:

```make
include ../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall

prog: prog.c
	$(MPICC) $(CFLAGS) -DDPHP_BUILD_INFO='"$(BUILD_INFO)"' $< -o $@ $(MKL_LIBS)
```

`flags.mk` defines `MPICC`, `MPICXX`, `OPTFLAGS`, `MKL_LIBS` and `BUILD_INFO` (compiler, version and flags,
for the CSV column `build`). For the libraries it adds `HEFFTE_CFLAGS`/`HEFFTE_LIBS`, `COSTA_CFLAGS`/`COSTA_LIBS`,
`DECOMP_FFLAGS`/`DECOMP_LIBS` and `CDFT_LIBS`; [checks/Makefile](checks/Makefile) shows how each is used.
Programs with 2DECOMP are linked with `$(MPICC)` or `$(MPICXX)`, not with the Fortran compiler.

## Settings

Export these before `source tools/env.sh`:

- `DPHPC_COMPILER=gcc`: gcc fallback (state it in the report).
- `OMP_NUM_THREADS`, `MKL_NUM_THREADS`: default 1.
- `DPHPC_OPT`: install folder, default `/scratch/users/$USER/opt` (student cluster) or
  `/cluster/home/$USER/opt` (Euler), see `site.sh`.

To change the oneAPI version, run `tools/pin_oneapi.py <version>` to write a new lock file, then update
`tools/versions.sh`. This changes the version for the whole team at once.
