# Prathamesh — Person 5

| Item | What it is | Status |
|---|---|---|
| Shared task: α-β ping-pong | Measures network latency (α) and bandwidth (β = 1/bandwidth) on the cluster. Feeds the 'Alpha-beta model' calculator and the "α-β model fit" analysis. | Code done, tested locally; cluster run pending |
| X01–X03 | z-slabs (1×P grid) → x-pencils (√P×√P grid), methods M1, M2, M3, several nodes. Cost of switching between a slab app and a pencil FFT library. | Waiting on shared harness (Person 1) |
| B05–B06 | 3D blocks → x-pencils with MPI datatypes (M3, `Alltoallw`), 1 node and several nodes. Datatype half of the block→pencil comparison (M1/M2 are Person 2's B01–B04). | Waiting on shared harness (Person 1) |

## Folder layout

```
Prathamesh/
├── README.md              this file
└── pingpong/              α-β measurement (shared task)
    ├── README.md          how to build, run, and read the output
    ├── pingpong.c         MPI ping-pong benchmark (single pair or k concurrent pairs)
    ├── fit.py             fits α and β, prints bandwidth and break-even size, plots
    ├── run_cluster.sh     Slurm job: in-node, cross-node 1 pair, cross-node k pairs
    ├── Makefile           `make` builds, `make test` runs a local check
    └── example_local_plot.png   sample output from a laptop run (in-node only)
```

## The ping-pong in one paragraph

Sending a message costs a fixed fee (α, latency) plus a price per byte
(β). Two ranks bounce a message back and forth for sizes 8 B – 64 MiB:
the flat floor at small sizes is α, the slope at large sizes is β.
Because the real experiments run many ranks per node, which share one
network card, the benchmark also runs k pairs at once and reports the
bandwidth each pair actually gets. Use that number, at the ranks-per-node
the experiments use, in the calculator cells B12 (α, µs) and B13 (GB/s).

## Quick start

```bash
cd Prathamesh/pingpong
make test               # local sanity check (needs an MPI install)
sbatch run_cluster.sh   # on the cluster; edit #SBATCH lines and module load first
```

## Open points for the team

- **Ranks per node:** every multi-node result depends on it (ranks share
  the NIC). Agree on a fixed value and record it in the Sweep tab.
- **B rows at P=8:** x-pencils need a 2D grid of 8 ranks (2×4 or 4×2);
  the sheet doesn't say which. Affects B01–B06.
- **X rows have no analysis row:** proposed comparison is cross-over cost
  vs one slab swap (S rows) and one pencil swap (P rows) at the same N, P.
