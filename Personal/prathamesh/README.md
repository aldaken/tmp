# Prathamesh — Person 5

The shared M1–M3 implementation is now maintained in [`Source/`](../../Source/);
the benchmark sources in this folder are retained as historical references.

| Item | What it is | Status |
|---|---|---|
| Shared task: α-β ping-pong | Measures latency (α) and time per byte (β = 1/bandwidth). Feeds the 'Alpha-beta model' calculator and the "α-β model fit" analysis. | Code done, tested locally. On the student cluster it can only measure inside one node (see below). Cluster run pending |
| X01–X03 | z-slabs (1×P grid) → x-pencils (√P×√P grid), methods M1, M2, M3, several nodes. Cost of switching between a slab app and a pencil FFT library. | Code done twice, both verified locally: standalone in [`slab2pencil/`](slab2pencil/) (8 B `double`), and as `--case slab_xpencil` in [`Personal/leo/redist.c`](../leo/redist.c) (16 B complex). **Blocked:** needs several nodes |
| B05–B06 | 3D blocks → x-pencils with MPI datatypes (M3, `Alltoallw`), 1 node and several nodes. Datatype half of the block→pencil comparison (M1/M2 are Person 2's B01–B04). | Code done as `--method alltoallw` in [`Personal/leo/redist.c`](../leo/redist.c), verified locally. 16 B complex, the same as Leo's B01–B04 results. B05 ready to run (`jobs/submit.sh prathamesh`). **B06 blocked:** needs several nodes |

## The student cluster runs one node per job

Every partition of the D-INFK student cluster has `MaxNodes=1`
(`scontrol show partition`, checked 2026-11-13), and a job gets at most
16 cores (account `dphpc_4gpu`) or 4 (`dphpc`); see the cluster section of
the [top-level README](../../README.md). So on this cluster:

- rows marked "several nodes" in the plan cannot run: X01–X03 and B06 here,
  and about a third of the team's rows;
- P = 64 does not fit for any row (16 cores at most);
- the ping-pong measures copying inside one node (shared memory), not the
  network.

## Folder layout

```
Personal/prathamesh/
├── README.md              this file
├── plot.py                figures from the cluster results: `slab2pencil` (X01–X03)
│                          or `block` (B01/B03/B05 from ../../Results/), into plots/
├── slab2pencil/           X01–X03: z-slabs → x-pencils, M1/M2/M3
│   ├── README.md          who sends what, rank mapping, options, output
│   ├── slab2pencil.c      benchmark with built-in correctness check
│   ├── run_cluster.sh     Slurm job for the student cluster: P = 4, 16 in one node
│   └── Makefile           `make` builds, `make test` runs a local check
└── pingpong/              α-β measurement (shared task)
    ├── README.md          how to build, run, and read the output
    ├── pingpong.c         MPI ping-pong benchmark (single pair or k concurrent pairs)
    ├── fit.py             fits α and β, prints bandwidth and break-even size, plots
    ├── run_cluster.sh     Slurm job for the student cluster: 1, 2, 4, 8 pairs in one node
    ├── Makefile           `make` builds, `make test` runs a local check
    └── example_local_plot.png   sample output from a laptop run (in-node only)
```

The M3 method and the X case for the shared benchmark live outside this
folder, in [`Personal/leo/redist.c`](../leo/redist.c), so that B05–B06 use exactly
the same layouts, timing and output as Leo's B01–B04.

## The ping-pong in one paragraph

Sending a message costs a fixed fee (α, latency) plus a price per byte
(β). Two ranks bounce a message back and forth for sizes 8 B – 64 MiB:
the flat floor at small sizes is α, the slope at large sizes is β. On the
student cluster both ranks sit on the same node, so α and β describe
copying through shared memory, which is what every 1-node experiment pays.
Because an experiment with P ranks has all of them copying at once, the
benchmark also runs k pairs together (up to 8 in a 16-core job) and
reports the bandwidth each pair actually gets. For the calculator cells
B12 (α, µs) and B13 (GB/s), use the fit whose k matches the experiment
(k = P/2).

## Slab → pencil in one paragraph

An app that stores the cube as z-slabs (each rank has whole x-y planes)
must convert it to x-pencils (each rank has whole x-lines) before a pencil
FFT library can use it. Each slab lies inside one column of the pencil
grid, so it sends one equal-sized piece to each of the √P pencils in that
column and nothing to anyone else. Every piece arrives as one contiguous
block, so there is no unpack step. `slab2pencil` times this with M1, M2
and M3 (rows X01–X03) and checks every element. Elements are 8-byte
`double`, as in `Personal/vatsal/src/common.h`; build with `-DCOMPLEX_ELEM` for 16-byte
complex double (the plan's Sweep tab). Details, options and the output
columns are in [`slab2pencil/README.md`](slab2pencil/README.md).

## Quick start

Ping-pong:

```bash
cd Personal/prathamesh/pingpong
make test               # local sanity check (needs an MPI install)
sbatch run_cluster.sh   # on the student cluster, from this folder: 1, 2, 4, 8 pairs
```

Slab → pencil (X01–X03):

```bash
cd Personal/prathamesh/slab2pencil
make test                                    # local check: P = 4, 8, 16, both rank mappings
mpirun -np 16 ./slab2pencil -n 64,128,256    # all three methods, CSV on stdout
sbatch run_cluster.sh                        # on the student cluster: P = 4, 16, one node
```

B01, B03 and B05 together, pinned, on the student cluster (from the repository
root, after `make -C leo redist`). `jobs/run_list.sbatch` takes its mpirun flags
from `MPIRUN_FLAGS`, so pinning needs no change to the shared scripts:

```bash
export MPIRUN_FLAGS="--oversubscribe --mca btl_vader_single_copy_mechanism none --report-bindings --map-by core --bind-to core:overload-allowed"
DRY=1 jobs/submit.sh B01 B03 B05   # show the runs, submit nothing
jobs/submit.sh B01 B03 B05         # submit; results/B0x.csv on the cluster
```

The pinned results (job 4117) are in `results/B01_pinned.csv`, `B03_pinned.csv`
and `B05_pinned.csv`, next to the older unpinned `results/B01.csv` etc.

Plots, after copying `results/B0*.csv` back (see the top-level README):

```bash
python3 Personal/prathamesh/plot.py block        # pinned B01/B03/B05 → Personal/prathamesh/plots/block_*.png (--unpinned: older runs)
python3 Personal/prathamesh/plot.py slab2pencil  # X01–X03 → Personal/prathamesh/plots/slab2pencil_*.png
```

## Open points for the team

- **"Several nodes" rows cannot run on the student cluster** (see above).
  Either the course gives us a machine that allows multi-node jobs (ask the
  TAs, e.g. Euler), or the plan drops these rows or runs them on one node
  and says so in the report.
- **Rank counts:** the Sweep tab says P = 4, 16, 64 (and 8, 64 for blocks).
  P = 64 does not fit; `jobs/submit.sh` uses P = 4, 16 for slabs and 8, 16
  for blocks (2×2×2 → 4×2 pencils, 2×2×4 → 4×4). Update the Sweep tab.
- **Element type:** `slab2pencil` and `Personal/vatsal/src/common.h` use double (8 B);
  the Sweep tab and `Personal/leo/redist.c` (with Leo's first results) use complex
  double (16 B). Results are not comparable until one is picked, and
  B05 must use whatever B01–B04 use.
- **Pin ranks to cores in every run.** With `--oversubscribe` (needed on the
  cluster), Open MPI does not pin ranks, so they land on either of the
  machine's two sockets at random. Unpinned, a slab → pencil run took up to
  2× as long as pinned; two pinned jobs agree within 2.5% for N = 128–512
  (up to 7% at N = 64, and at N = 1024 on 4 ranks). M1 and M2 are tied, so
  which of the two is ahead changes between runs, pinned or not.
  `--map-by core --bind-to core:overload-allowed` does it; our scripts pin
  by default. `jobs/run_list.sbatch` does not, but takes the flags from
  `MPIRUN_FLAGS`: job 4117 reran B01, B03 and B05 pinned that way.
- **X rows have no analysis row:** proposed comparison is cross-over cost
  vs one slab swap (S rows) and one pencil swap (P rows) at the same N, P.
- **X rows in the sheet:** "Short strips" should be long strips (x is never
  cut), and the pattern is even and sparse (√P partners), not uneven.
- **Only if we get a multi-node machine:** agree on ranks per node, and on
  which rank holds which pencil. With `Personal/leo/redist.c`'s numbering, a slab's
  partners are neighbouring ranks, so with ranks filled node by node the
  exchange can stay inside one node even on several nodes. `slab2pencil`'s
  default (2DECOMP-style) numbering spreads them across nodes.
