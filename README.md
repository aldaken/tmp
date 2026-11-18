# DPHPC project
## links
- project description: [Benchmarking tensor distribution and redistribution](https://docs.google.com/document/d/1-IXWMCAApHUNFG53khynerODMIwkCLqr3szK4W97PPw/edit?tab=t.0#heading=h.qpg5w4klymak)
- project plan: [Google Sheets](https://docs.google.com/spreadsheets/d/13OrB7K3n3UYXcR-GGJLeellqNKXkWfRjlyTuD8gP7tI/edit?usp=sharing)

## Report
in [`report`](report/), run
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
make <...> # compile
```
3. submit the job from `dphpc/`
```bash
bash submit.sh <nodes> <ranks-per-node> <minutes> <binary> [args...]
```

- watch -> `squeue`
- kill -> `scancel <jobid>`
- output -> see `slurm-<jobid>.out`

In `submit.sh`, the course tag is either **`dphpc`** (200h, max 24h runtime) or `dphpc_4gpu` (50h) if you need four GPUs.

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

#### Running plan rows (`jobs/submit.sh`)
`submit.sh` above runs one binary once. `jobs/submit.sh` runs whole rows of the plan: every P and N
of a row, sorted into at most two jobs (one per account) so the job limit is not a problem.
```bash
DRY=1 jobs/submit.sh S07 B01   # show the runs and the sbatch commands, submit nothing
jobs/submit.sh S07 B01         # submit
NS="64 128" jobs/submit.sh leo # a group of rows, only some sizes
```
Jobs are not exclusive: other jobs can share the machine. The cluster decides where a job runs (it ignores
`--nodelist`, and `--constraint` makes it allocate only 8 CPUs): `dphpc_4gpu` jobs ran on three different
1080 Ti machines with the same CPU. Every CSV line records `host` and `job`.
Repeat a sweep in several jobs: without pinning the same run differed by about 50% between jobs at N=64
and by about 4% from N=256 on; with pinning the spread is below about 3.5%.

`python3 leo/plot.py` turns `results/*.csv` into figures (`results/plots/`) and a summary table.

#### How to reproduce Leo's rows (S07, S09, B01, B03)
Which file does what:

| File | Purpose |
|---|---|
| `leo/redist.c` | the benchmark (CPU, MPI); built as `leo/redist`; **all results in `results/` come from this** |
| `leo/redist_gpu.cu` | the same benchmark on GPUs; tested at P=4 on 4 GPUs (`dphpc_4gpu`), not used for any results yet |
| `jobs/submit.sh`, `jobs/run_list.sbatch` | choose the runs and submit them to Slurm |
| `leo/plot.py` | figures and summary table from `results/*.csv` |

One run on your own machine (needs an MPI installation):
```bash
cd leo && make redist
mpirun --oversubscribe -np 4 ./redist --case slab_zx --method alltoallv -N 64
```
`--case` is `slab_zx` or `block_xpencil`, `--method` is `alltoallv` or `p2p`, `-N` is the cube size.
The output line ends in `yes` if the redistribution was correct.

Build on the cluster and never copy compiled programs there: `-march=native` builds for the CPU of the machine
that compiles, so a program built on a laptop runs on the cluster with the wrong code generation. The file
`.rsync-filter` makes `rsync -F` skip `results/` and the compiled programs of `leo/` (add yours to it).
(Our first sweeps ran a laptop-built `leo/redist` by accident; see `results/README.md` for what we checked.)

The full sweep on the cluster:
```bash
# on your machine: copy the code. Never copy results/, or older files overwrite newer ones there.
rsync -avzCF --exclude results . <name>@student-cluster.inf.ethz.ch:/home/<name>/dphpc
# on the cluster
cd dphpc && make -C leo redist
DRY=1 jobs/submit.sh leo          # shows the runs, submits nothing
jobs/submit.sh leo
squeue -u <name>                  # empty list = finished
# on your machine: fetch the results and plot them
rsync -az --include='*/' --include='*.csv' --exclude='*' <name>@student-cluster.inf.ethz.ch:/home/<name>/dphpc/results/ results/
python3 leo/plot.py
```
The sweep is P = 4, 16 (slab) and 8, 16 (block) for N = 64 to 1024, in one job of about 30 minutes.
Repeat it in a few jobs: the same run varies a lot between jobs at N=64.
- results -> `results/<row>.csv` (one line per run) and `results/raw/<row>.csv` (every iteration)
- logs -> `results/logs/`
- to add your rows: one line in the `ROWS` table in `jobs/submit.sh` (row, P list, binary,
  argument template with `{N} {P} {ROW} {CSV} {RAW}`). Any MPI binary works.
