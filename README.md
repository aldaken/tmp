# DPHPC project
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
ssh-copy-id -i id_ed25519_infcluster -o IdentitiesOnly=yes <name>@student-cluster.inf.ethz.ch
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

## links
- project description: [Benchmarking tensor distribution and redistribution](https://docs.google.com/document/d/1-IXWMCAApHUNFG53khynerODMIwkCLqr3szK4W97PPw/edit?tab=t.0#heading=h.qpg5w4klymak)
- project plan: [Google Sheets](https://docs.google.com/spreadsheets/d/13OrB7K3n3UYXcR-GGJLeellqNKXkWfRjlyTuD8gP7tI/edit?usp=sharing)
