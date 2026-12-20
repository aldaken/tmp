# T8: running the last three jobs

T8 measures redistributions where one rank holds all the data: rank 0 distributes the whole tensor
(`root_zslab`, `root_xpencil`, `root_block`) or collects it (`zslab_root`, `xpencil_root`,
`block_root`). Each case runs with M1 `alltoallv`, M2 `p2p`, M3 `alltoallw` and `shm` (a shared-memory
window). That gives 24 rows, `T8_<case>_<method>`, each with its own CSV. Details are in
[Source/README.md](../Source/README.md), section "Root cases (T8)".

Every measurement is repeated in 3 jobs ("rounds"). Most of them are done. The `dphpc_4gpu` budget of
the account that ran them is used up, so the last three jobs have to run on your account.

| P | round 1 | round 2 | round 3 |
|---|---|---|---|
| 1 (account `dphpc`) | done | done | done |
| 2, 4 (`dphpc_4gpu`) | done | done | **to do** |
| 8, 16 (`dphpc_4gpu`) | done | **to do** | **to do** |

## What it costs

One job is 288 runs (24 rows × 2 values of P × 6 sizes N = 16 … 512) and takes about 1.5 h. It holds 4 GPUs,
so it costs about **5.5–6 GPU-hours** of your 50-hour `dphpc_4gpu` budget. All three jobs together
cost about **17–18 GPU-hours**. Check what you have left with `courses`.

The jobs request a time limit of 2.5 h (×4 GPUs = 10 GPU-h). Slurm only starts a job if that much is
still left in your budget. Afterwards you are charged only for the time the job actually ran.

## 1. Get the code and build it

On the student cluster, in your checkout of the repository:

```bash
git checkout main && git pull
wc -l Results/T8_root_zslab_shm.csv     # must say 55 (header + 54 lines). If not, the results so far are missing: stop and ask
source tools/env.sh                     # the team toolchain (icx + oneMKL) from tools/install.sh, T1
make -C Source clean && make -C Source
```

If `source tools/env.sh` says oneAPI is not installed, install it first. See the top of
`tools/install.sh`: `tools/install.sh download` on the login node, then `sbatch tools/install.sh`.
T8 does not use heFFTe, COSTA or 2DECOMP. If they are missing, the build uses a stub, which is fine here.

Quick check (takes a second; a CMA warning `Read -1, expected …` may appear and is harmless):

```bash
mpirun -np 2 Source/redist --case root_zslab --method shm -N 32 | tail -1     # the line must contain ",yes,"
```

## 2. Submit the three jobs

From the repository root, after `source tools/env.sh`:

```bash
PS="8 16" TIME_BIG=02:30:00 jobs/submit.sh t8     # round 2, P = 8, 16
PS="2 4"  TIME_BIG=02:30:00 jobs/submit.sh t8     # round 3, P = 2, 4
PS="8 16" TIME_BIG=02:30:00 jobs/submit.sh t8     # round 3, P = 8, 16
```

- Each line prints `Submitted batch job <jobid>`. Note the three job IDs for step 4.
- You may have 3 jobs submitted per account, but only 1 of them runs at a time. The other two wait
  with the reason `QOSGrpJobsLimit`, which is normal. They therefore never write to the same CSV at
  the same time.
- `DRY=1` in front of a line shows the 288 runs without submitting anything.
- A pending reason of `QOSGrpGRESMinutes` means your remaining budget is below 10 GPU-h. In that
  case, cancel the job (`scancel <jobid>`) and tell the team.

## 3. Watch the jobs

```bash
squeue -u $USER                        # empty = all finished
for j in $(squeue -h -u $USER -t R -o %i); do f=$(ls Results/logs/*-$j.out 2>/dev/null); [ -z "$f" ] && { echo "$j: no log yet"; continue; }; n=$(sed -n 's/^run list: .*(\([0-9]*\) runs)/\1/p' $f); d=$(grep -c '^===' $f); echo "$j $(squeue -h -j $j -o '%a %M'): $d / $n started ($((100*d/n))%) - now: $(grep '^===' $f | tail -1 | cut -c5-40)"; done
```

All results must come from the 1080 Ti nodes (CPU Xeon E5-2630 v4). The job asks for them, but Slurm
may put it on another node. Then the job stops at once, before measuring anything, and its log
`Results/logs/redist-big-<jobid>.out` says `WRONG NODE`. Submit the same line again.

## 4. Check and commit

When `squeue -u $USER` is empty:

```bash
for j in <jobid1> <jobid2> <jobid3>; do echo "$j: $(tail -1 Results/logs/redist-big-$j.out), FAILED: $(grep -c '^FAILED' Results/logs/redist-big-$j.out)"; done
                                                                    # each: "done: 288 runs, FAILED: 0"
grep -l ",NO," Results/T8_*.csv                                     # prints nothing
awk -F, 'NF!=34' Results/T8_*.csv                                   # prints nothing
awk -F, 'NF!=10' Results/raw/T8_*.csv                               # prints nothing
wc -l Results/T8_*.csv                                              # 91 for every file (header + 90)
```

90 lines per row = 5 values of P × 6 sizes × 3 rounds. Then commit only the T8 result files:

```bash
git add Results/T8_*.csv Results/raw/T8_*.csv
git commit -m "T8: rounds 2-3 for P=8,16 and round 3 for P=2,4"
git pull --rebase && git push
```

If one of the checks fails, do not commit. Send the output and the job's log from `Results/logs/`.
