# DPHPC project
## links
- project description: [Benchmarking tensor distribution and redistribution](https://docs.google.com/document/d/1-IXWMCAApHUNFG53khynerODMIwkCLqr3szK4W97PPw/edit?tab=t.0#heading=h.qpg5w4klymak)
- project plan: [Google Sheets](https://docs.google.com/spreadsheets/d/13OrB7K3n3UYXcR-GGJLeellqNKXkWfRjlyTuD8gP7tI/edit?usp=sharing)
- mattermost channel: [Mattermost](https://chat.spcl.inf.ethz.ch/spcl/channels/dphpc26---tensor-partitioning)

## Repository layout
| Folder | Contents |
|---|---|
| [`Source/`](Source/) | the unified redistribution engine, benchmark binary and tests: use this for all new runs |
| [`jobs/`](jobs/) | Slurm submission scripts |
| [`tools/`](tools/) | toolchain install, environment and library checks |
| [`Results/`](Results/) | measured CSVs of the plan rows |
| [`Report/`](Report/) | the LaTeX report |
| [`Personal/`](Personal/) | each member's earlier code, experiments and plots (`leo`, `vatsal`, `djordje`, `saksham`, `prathamesh`, `Maximilian`); kept as reference |

`common.h` (timing, CSV format) and `flags.mk` (compiler flags) at the top level are shared by everything.

## Report
in [`Report`](Report/), run
```bash
make report.pdf
```

## Student cluster
#### Logging in to the D-INFK `student-cluster`
1. logging in for the **first time** (`<name>` is your ETH username):
```bash
# create ssh key
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_infcluster
# copy ssh key
ssh-copy-id -i ~/.ssh/id_ed25519_infcluster.pub -o IdentitiesOnly=yes <name>@student-cluster.inf.ethz.ch
# test whether you can log in without password
ssh -i ~/.ssh/id_ed25519_infcluster <name>@student-cluster.inf.ethz.ch
```
#### Running a job on the student cluster
1. copy the repository
```bash
rsync -avzCF . <name>@student-cluster.inf.ethz.ch:/home/<name>/dphpc  
```
2. compile on the remote
```bash
ssh <name>@student-cluster.inf.ethz.ch
cd dphpc/
source tools/env.sh && make -C Source
```
3. submit the job
```bash
jobs/submit.sh S07 B01  
```

See [Source/README.md](Source/README.md) for all cases, methods, process-grid options, and the callable API.

- watch -> `squeue`
- kill -> `scancel <jobid>`
- output -> see the `Results/logs/` job log

On the cluster, the course tag is either **`dphpc`** (200h, max 24h runtime) or `dphpc_4gpu` (50h) if you need four GPUs.

#### What the student cluster allows (measured November 2026)
| Limit | Value | What it means for the plan |
|---|---|---|
| Nodes per job | 1, on every partition | "Several nodes" rows cannot run here |
| Account `dphpc` | 4 cores, 24 GB, 1 GPU | P ≤ 4, N ≤ 512 |
| Account `dphpc_4gpu` | 16 cores, 96 GB, 4 GPUs | P ≤ 16, N ≤ 1024; P = 64 does not fit |
| Jobs per user | 3 submitted at a time | put many runs into one job |
| CPU-only partition | batch jobs are moved to the GPU nodes | not usable |
| Open MPI 4.1.6 | not CUDA-aware; miscounts slots inside Slurm | GPU buffers go through host memory; `mpirun` needs `--oversubscribe` |

Whatever you ask for, Slurm gives you the cores of your account (check with `sbatch --test-only`).
Logs full of `Read -1, expected ..., errno = 1` come from Open MPI's in-node copy path, which is not
permitted here; `--mca btl_vader_single_copy_mechanism none` is the usual way to turn it off
(`jobs/run_list.sbatch` sets it).
Ranks are pinned to cores and placed by `MAP_BY` (default `halves`): the first half of the ranks runs on
socket 0 and the second half on socket 1, so both sockets carry the same number of ranks and neighbouring
ranks share a socket. The placement of every rank is written into the job log (`--report-bindings`).
Pinning makes runs repeatable; *where* ranks go changes the speed: filling socket 0 first
(`MAP_BY=compact`) made 8 ranks 28-36% slower for the block rows, and alternating between the sockets
(`MAP_BY=scatter`) made block P=16 about 30% slower than `compact`. Other users' jobs can still share the
machine and its memory bandwidth.

#### Several nodes: Euler
See [jobs/EULER.md](jobs/EULER.md).

#### Running plan rows (`jobs/submit.sh`)
`submit.sh` above runs one binary once. `jobs/submit.sh` runs whole rows of the plan: every P and N
of a row, sorted into at most two jobs (one per account) so the job limit is not a problem.
```bash
DRY=1 jobs/submit.sh S07 B01   # show the runs and the sbatch commands, submit nothing
jobs/submit.sh S07 B01         # submit
NS="64 128" jobs/submit.sh leo # a group of rows, only some sizes
```
Jobs are not exclusive: other jobs can share the machine. The cluster decides where a job runs (it ignores
`--nodelist` and `--exclude`, and naming the GPU model with `--constraint` or `--gpus=1080ti:4` makes it allocate
only 8 CPUs). `jobs/submit.sh` therefore asks with `--prefer=1080ti`, and `jobs/run_list.sbatch` stops right away
if the node does not have the 1080 Ti nodes' CPU (Xeon E5-2630 v4). Every CSV line records `host` and `job`.
Repeat a sweep in several jobs: without pinning the same run differed by about 50% between jobs at N=64
and by about 4% from N=256 on; with pinning the spread is below about 3.5%.

`python3 Personal/leo/plot.py` turns `Results/*.csv` into figures (`Results/plots/`) and a summary table.

#### Unified benchmark and legacy files

| File | Purpose |
|---|---|
| `Source/redist.c`, `Source/redist.h` | common box-based M1–M3 engine and reusable `create` / `exec` transpose API |
| `Source/bench.c` | common CPU/MPI CLI benchmark, built as `Source/redist` |
| `Personal/leo/redist.c`, `Personal/vatsal/src/redist.c`, `Personal/saksham/saksham_bundle/saksham/src/redist_yz.c` | historical source implementations; not used for new unified runs |
| `jobs/submit.sh`, `jobs/run_list.sbatch` | choose the runs and submit them to Slurm |
| `Personal/leo/plot.py` | figures and summary table from `Results/*.csv` |

One run on your own machine (needs an MPI installation):
```bash
DPHPC_COMPILER=gcc make -C Source
mpirun --oversubscribe -np 4 Source/redist --case slab_zx --method alltoallv -N 64
```
The seven cases and all three methods are listed in [Source/README.md](Source/README.md).
The output line reports `correct=yes` if the redistribution was correct.

The file `.rsync-filter` makes `rsync -F` skip `Results/` and compiled programs.

The full sweep on the cluster:
```bash
# on your machine: copy the code. Never copy Results/, or older files overwrite newer ones there.
rsync -avzCF --exclude Results . <name>@student-cluster.inf.ethz.ch:/home/<name>/dphpc
# on the cluster
cd dphpc && source tools/env.sh && make -C Source
DRY=1 jobs/submit.sh unified      # shows the runs, submits nothing
jobs/submit.sh unified
squeue -u <name>                  # empty list = finished
# on your machine: fetch the results and plot them
rsync -az --include='*/' --include='*.csv' --exclude='*' <name>@student-cluster.inf.ethz.ch:/home/<name>/dphpc/Results/ Results/
python3 Personal/leo/plot.py
```
Use `NS` and `PS` to select the sizes and ranks for a sweep; the defaults match the work plan's common sizes.
N=1024 is an optional extension and should only be selected for P >= 8.
- results -> `Results/<row>.csv` (one line per run) and `Results/raw/<row>.csv` (every iteration)
- logs -> `Results/logs/`
- to add your rows: one line in the `ROWS` table in `jobs/submit.sh` (row, P list, binary,
  argument template with `{N} {P} {ROW} {CSV} {RAW}`). Any MPI binary works.
