# Work plan after the midterm presentation

Goal of the project: a **guide that says which distribution strategy is best for which FFT shape**, on one node,
measured end to end. A strategy is the decomposition (slab, pencil or block), the grid (Pr × Pc), the pinning and
rank mapping, the method (M1 Alltoallv + pack, M2 Isend/Irecv + pack, M3 Alltoallw + datatypes, M4 library) and the
division (partitioned or replicated).

The work is split into six streams of about the same size, one per person. **Persons A–F are roles, not team
members:** choose who takes which letter at the kickoff. (Letters, because "Person 1/2/5" already means specific
people in the plan sheet.)

Efforts are rough estimates in **person-days (PD)**, used only to balance the load.

---

## 1. Rules for every experiment

These rules come straight from the midterm feedback. Nothing is measured before tasks F1, F2 and F4 are done.

| Rule | Value |
|---|---|
| Compiler | Intel oneAPI `icx` / `icpx` (`ifx` for Fortran), for our code **and** the libraries |
| Flags | one file `flags.mk`, included by every Makefile. Proposal: `-O3 -march=broadwell -fp-model=precise`. The CPU is a Xeon E5-2630 v4 (Broadwell: AVX2, no AVX-512). Never change the flags per experiment |
| MPI flags | `--mca btl_vader_single_copy_mechanism none --bind-to core --report-bindings`, plus the mapping of the chosen placement |
| Threads | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, except in the hybrid runs (L2) and the single-rank run (E4) |
| Timing | W warm-up iterations (one fixed value between 20 and 50), then 5 groups × 20 timed iterations. Report the median, the std of the 5 group medians and the 95% CI of the median. 3 jobs per configuration |
| Cache | buffer rotation: iteration i uses buffer set i mod k. k = 6 for N = 128–512; k = ⌈100 MB / footprint⌉ for N ≤ 64 (6 sets would still fit in the 2 × 25 MB L3); k = 1 for N = 1024 (6 sets do not fit in memory) |
| Default placement | `halves` (first half of the ranks on socket 0, second half on socket 1), unless the experiment varies the placement |
| Sizes | P ∈ {1, 2, 4, 8, 16}; N ∈ {16, 32, 64, 128, 256, 512}; N = 1024 only for a few headline runs at P ≥ 8 (a run at N = 1024 and P = 2 takes about 17 min) |
| Correctness | every run checks its result before it is timed. A wrong run is never recorded |
| Output | the CSV format of the new `common.h`. Each CSV line records the build (compiler and flags), `host` and `job` |
| Scope | 1 node, CPU only. Multi-node and GPU are parked (see section 7) |

Budget: P = 16 needs the `dphpc_4gpu` account (50 h). At the kickoff, check how many hours are left and split them
between the streams.

---

## 2. Who does what

| Person | Stream | Core tasks | Core PD | If time | Report | Total |
|---|---|---|---|---|---|---|
| **A** | Toolchain and pack kernels | F1, K1, K2, K3 | 11 | W2 (2) | 2 | 15 |
| **B** | Measurement protocol and pinning | F2, F4, G1, L1 | 11 | W3 (2) | 2 | 15 |
| **C** | Libraries | F3, E3, L3, E5 | 12 | – | 2 | 14 |
| **D** | Our own FFT pipeline | E1, E2, L2 | 11 | W1 (2) | 2 | 15 |
| **E** | Redistribution baselines and replication | R1, R2, R3, R4 | 12 | – | 2 + 1 | 15 |
| **F** | Analysis, model and guide | F5, E4, G2, G3 | 12 | – | 2 | 14 |

**Report sections.** Each person writes the results of their own tasks, plus one general section:

| Person | General section |
|---|---|
| A | experimental setup: hardware, compiler, **every flag** |
| B | measurement method: timing, rotation, pinning |
| C | related work and libraries |
| D | background: distributed 3D FFT, slab vs pencil |
| E | the methods M1–M4 and the decompositions; final consistency pass over the whole report (+1) |
| F | model, guide, conclusions, abstract |

---

## 3. Tasks

"Needs" lists the tasks whose **results or code** must exist before this task can be **measured**. Writing the code
can almost always start earlier (see section 5).

### F · Foundation (week 1, blocks everything)

| ID | Task | Owner | PD | Needs | Done when |
|---|---|---|---|---|---|
| F0 | **Kickoff:** make the decisions in section 6 | all | ½ | – | decisions written into this file |
| F1 | **Toolchain.** Use oneAPI on the cluster (`module avail`, otherwise install the Base Toolkit with oneMKL in `$HOME`). Use `OMPI_CC=icx OMPI_CXX=icpx` with Open MPI 4.1.6. Fortran: rebuild Open MPI 4.1.6 with `ifx`, or keep 2DECOMP on gfortran and document that exception. Write `flags.mk` and include it in every Makefile. Record the compiler, flags and MKL version in the env file | A | 3 | F0 | every code in the repo builds with `flags.mk` |
| F2 | **Timing protocol** in [common.h](common.h): warm-up, groups, std, buffer rotation, new CSV columns (`Nx,Ny,Nz,pr,pc,grid_map,rot_k,build,std_us`). **Publish the API and the CSV format on day 2**, because D, E and F start from them | B | 3 | F0 | the new `common.h` is merged; one example benchmark uses it |
| F3 | **Libraries** built with icx and oneMKL: heFFTe (MKL backend), 2DECOMP&FFT (MKL backend), COSTA, plus a minimal test program for the oneMKL Cluster FFT | C | 3 | F1 | all four libraries pass a correctness test on the cluster |
| F4 | **Job scripts and placements:** extend [jobs/submit.sh](jobs/submit.sh) and [jobs/run_list.sbatch](jobs/run_list.sbatch) with halves / compact / scatter / unpinned, group-aware rankfiles (together / split, from [saksham/…/socket/rankfiles](saksham/saksham_bundle/saksham/socket/rankfiles)), `numactl --interleave=all`, and ranks × threads with `OMP_PLACES`. The binding of every run is checked | B | 2 | F0 | `DRY=1` shows each placement; the log shows the bindings |
| F5 | **One analysis script** for the new CSV format. It replaces [leo/plot.py](leo/plot.py), [saksham/plots/make_plots.py](saksham/plots/make_plots.py), [results/m_methods_comparison.py](results/m_methods_comparison.py) and the per-person plot scripts. Standard figures: time vs N, time vs P, breakdown, speedup vs P = 1, error bars from the std | F | 3 | F2 (format only) | figures come out of fake CSVs in the new format |

### R · Redistribution baselines (week 2)

Each case gets **one** implementation in the harness chosen at the kickoff. The transposes are exported through the
interface agreed at the kickoff, so the FFT pipeline (E1, E2) can call them.

| ID | Task | Owner | PD | Needs | Starts from | Done when |
|---|---|---|---|---|---|---|
| R1 | **Slab** z→y and z→x × M1, M2, M3 | E | 3 | F1, F2 | [leo/redist.c](leo/redist.c) (S07/S09), [Maximilian/exp_slab_*](Maximilian/) (S05/S11), [vatsal/src/redist.c](vatsal/src/redist.c) (S01/S03) | full sweep, 3 jobs |
| R2 | **Pencil** x→y and y→z × M1, M3, M4 (heFFTe, 2DECOMP, COSTA); P = 8 grids 2×4 and 4×2; mapping row and col | E | 3 | F1, F2, F3 | [Maximilian/exp_p05_06.c](Maximilian/exp_p05_06.c), [exp_p07_08.cpp](Maximilian/exp_p07_08.cpp), [djordje/p11, p13](djordje/), [saksham redist_yz.c](saksham/saksham_bundle/saksham/src/redist_yz.c) | full sweep, 3 jobs |
| R3 | **Block → x-pencil, block → z-slab, slab → pencil (X01)** × M1, M3 (the missing B05), COSTA. P = 8 (grid 2×2×2) and P = 16 (grid 2×2×4) | E | 4 | F1, F2, F3 | [leo/redist.c](leo/redist.c) (B01/B03), [djordje/b07, b09](djordje/), saksham `block_zslab` | full sweep, 3 jobs |
| R4 | **Replication, redistribution part:** c = 2, one copy per socket. Measure the cost of creating the copy (partitioned → replicated) and the transpose that then stays inside one socket | E | 2 | R1 | – | time with and without creating the copy |

### E · End-to-end FFT (weeks 2–3, the core of the guide)

| ID | Task | Owner | PD | Needs | Done when |
|---|---|---|---|---|---|
| E1 | **Our FFT pipeline, slab:** local FFTs with oneMKL DFTI, transpose pluggable (M1, M2, M3). Times every stage, runs forward and backward, compares the error with the P = 1 result | D | 4 | F1, F2, R1 | slab FFT runs with every method, time per stage in the CSV |
| E2 | **Our FFT pipeline, pencil and block input:** grids Pr × Pc including 1 × P; input and output in 3D blocks; minimal shape set (cube, 2048×256×256, 1024×1024×128) | D | 4 | E1, R2, R3 | all decompositions × methods, 3 jobs |
| E3 | **Library FFTs:** heFFTe (MKL; `use_pencils` on/off; alltoall, alltoallv, p2p, p2p_plined; `use_reorder`), 2DECOMP&FFT (MKL; `p_row` × `p_col` including 1 × P), oneMKL Cluster FFT (slab). The same configurations as E1 and E2 | C | 4 | F2, F3 | the same sweep as E1 and E2 |
| E4 | **Single rank:** the whole 3D FFT with oneMKL on 1 rank with 1 thread, and with 16 threads (`OMP_PLACES=cores`). This is the reference for every speedup | F | 2 | F1, F2 | N = 16–1024, 3 jobs |
| E5 | **Replication in the FFT:** slab FFT with c = 2 copies. Redundant x-FFTs, the transpose stays on one socket. Compare with the partitioned slab FFT, with and without creating the copy | C | 2 | R4, E1 | when does replication pay off? |

### L · Pinning and division strategies (week 3)

| ID | Task | Owner | PD | Needs | Done when |
|---|---|---|---|---|---|
| L1 | **Pinning study.** Placements: halves, compact, scatter, unpinned, together, split; mapping row and col; first-touch vs interleave. **Part a:** all R cases. **Part b:** E2 and E3 at N = 256 and 512, P = 8 and 16 | B | 4 | F4, R1–R3 (a); E2, E3 (b) | best placement per case, with its effect on the e2e FFT |
| L2 | **Hybrid MPI + threads:** 2 ranks × 8 threads (one rank per socket) and 4 × 4, with threaded MKL and OpenMP pack. 1 × 16 comes from E4 | D | 3 | E2, F4 | comparison with 16 × 1 |
| L3 | **Partitioning:** block vs block-cyclic distribution (COSTA), including uneven N | C | 3 | F3, R1, R2 | effect of contiguity vs load balance |

### K · Pack and unpack kernels (weeks 2–4)

| ID | Task | Owner | PD | Needs | Done when |
|---|---|---|---|---|---|
| K1 | **Assembly and compiler reports** for every pack and unpack loop: `icx -qopt-report=3` or `-Rpass-missed=loop-vectorize`, `gcc -fopt-info-vec-missed` for comparison, `objdump -d` (`ymm` or not?) | A | 2 | F1 | table: loop, vectorized yes/no, why |
| K2 | **Kernel variants:** current loop, `memcpy` per row, compiler-vectorized, AVX2 intrinsics, AVX2 with non-temporal stores, `mkl_zomatcopy`, M1 receiving directly into the output (no unpack). Measure at P = 1 and P = 16, contiguous runs from 512 B to 8 KB. Hand the best variant to E and D as "M1-opt" | A | 4 | K1 | M1-opt measured on all R cases |
| K3 | **Hardware counters** (`perf stat`, if the cluster allows it). Check the write-allocate hypothesis: memory traffic is about 2× the bytes written with normal stores, about 1× with non-temporal stores | A | 2 | K2 | confirmed or refuted |

### G · Model and guide (weeks 2–4)

| ID | Task | Owner | PD | Needs | Done when |
|---|---|---|---|---|---|
| G1 | **Microbenchmarks:** ping-pong for one pair on the same socket and one pair across the sockets (α, β), `copy_bw` per number of ranks (γ). Starts from [Prathamesh/pingpong](Prathamesh/pingpong/) and [copy_bw.c](saksham/saksham_bundle/saksham/src/copy_bw.c) | B | 2 | F1 | α, β (same socket and across sockets) and γ in a table |
| G2 | **α-β-γ model:** fitted **only** on G1, then predicts R, E and L. Table of errors; predicted crossovers between slab and pencil and between the methods | F | 4 | G1; R1–R3, E2, E3 for the check | the model and its error table |
| G3 | **The guide:** per case, N and P the best decomposition, grid, placement, method and division. Heatmaps, a decision tree, the speedup over P = 1 and over heFFTe's defaults | F | 3 | G2, L1–L3, E5, K2 | the guide figures and the table for the report |

### W · Other workloads (only if there is time, from week 4)

| ID | Task | Owner | PD | Needs |
|---|---|---|---|---|
| W1 | More shapes at constant volume: quasi-2D 4096×4096×8, long 64×64×32768, both axis orders | D | 2 | E2, E3 |
| W2 | Uneven sizes: N ∈ {96, 100, 1000}, P ∈ {6, 12}, and the r2c output shape (N/2+1) × N × N | A | 2 | R1–R3, E2 |
| W3 | Weak scaling: constant number of elements per rank (P = 2: 256×256×512 … P = 16: 512×512×1024) | B | 2 | E2, E3 |

---

## 4. Dependencies

Solid arrows: the target cannot be **measured** before the source is done. Colour = person.

```mermaid
flowchart LR
  F0["F0 Kickoff · all"]
  subgraph WV1["Week 1 · foundation"]
    F1["F1 Toolchain · A"]
    F2["F2 Timing protocol · B"]
    F4["F4 Placements · B"]
    F3["F3 Libraries · C"]
    F5["F5 Analysis script · F"]
  end
  subgraph WV2["Week 2 · baselines"]
    R1["R1 Slab · E"]
    R2["R2 Pencil · E"]
    R3["R3 Block, X01 · E"]
    E1["E1 FFT slab · D"]
    E3["E3 Library FFTs · C"]
    E4["E4 Single rank · F"]
    G1["G1 Microbenchmarks · B"]
    K1["K1 Assembly · A"]
  end
  subgraph WV3["Week 3 · strategies"]
    E2["E2 FFT pencil, block · D"]
    R4["R4 Replication redist · E"]
    E5["E5 Replication FFT · C"]
    L1["L1 Pinning · B"]
    L2["L2 Hybrid · D"]
    L3["L3 Block-cyclic · C"]
    K2["K2 Kernel variants · A"]
  end
  subgraph WV4["Week 4 · model and guide"]
    K3["K3 Counters · A"]
    G2["G2 Model · F"]
    G3["G3 Guide · F"]
  end
  subgraph WV5["If time"]
    W1["W1 Shapes · D"]
    W2["W2 Uneven · A"]
    W3["W3 Weak scaling · B"]
  end

  F0 --> F1 & F2 & F4
  F1 --> F3 & K1 & G1 & E4 & R1
  F2 --> F5 & E4 & R1 & R2 & R3 & E3
  F3 --> R2 & R3 & E3 & L3
  R1 --> E1 & R4 & L3
  E1 & R2 & R3 --> E2
  R4 & E1 --> E5
  F4 --> L1 & L2
  R1 & R2 & R3 & E2 & E3 --> L1
  E2 --> L2
  R2 --> L3
  K1 --> K2 --> K3
  G1 & R1 & R2 & R3 & E2 & E3 --> G2
  G2 & L1 & L2 & L3 & E5 & K2 --> G3
  E2 & E3 --> W1 & W3
  R3 & E2 --> W2

  classDef pAll fill:#eeeeee,stroke:#555,color:#000
  classDef pA fill:#fde2e2,stroke:#c0392b,color:#000
  classDef pB fill:#e2ecfd,stroke:#2c5aa0,color:#000
  classDef pC fill:#e3f6e5,stroke:#2e7d32,color:#000
  classDef pD fill:#fff1d6,stroke:#b9770e,color:#000
  classDef pE fill:#efe3fb,stroke:#7b3fa0,color:#000
  classDef pF fill:#dff5f5,stroke:#1f7a7a,color:#000
  class F0 pAll
  class F1,K1,K2,K3,W2 pA
  class F2,F4,G1,L1,W3 pB
  class F3,E3,L3,E5 pC
  class E1,E2,L2,W1 pD
  class R1,R2,R3,R4 pE
  class F5,E4,G2,G3 pF
```

**Critical path:** F0 → F1 → F3 → R2/R3 → E2 → L1b / L2 → G2 → G3 → report. A delay in F1 or F3 delays everything,
so they have fallbacks (section 6).

---

## 5. What runs in parallel, week by week

Each column is one person. Everything in the same row runs at the same time. *Italics* = writing code before the
inputs it needs are ready (it only needs the API agreed at the kickoff, not the results).

| Week | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| 1 | F1 toolchain | F2 timing protocol → F4 placements | F3 libraries (from day 3, needs F1's compiler); *E3 code* | *E1 code* (MKL on a laptop is enough) | *port R1–R3 to the harness and the F2 API* | F5 analysis script (needs only the CSV format); *E4 code* |
| 2 | K1 assembly; *K2 code* | G1 microbenchmarks; *L1 rankfiles* | E3 runs | E1 runs; *E2 code* | R1, R2, R3 runs | E4 runs; plots of incoming R/E data |
| 3 | K2 kernel variants, M1-opt | L1a pinning (redistribution) | L3 block-cyclic; E5 (after R4) | E2 runs; L2 hybrid | R4; support D with the transpose interface | G2 fit on G1 |
| 4 | K3 counters; W2 | L1b pinning (e2e); W3 | finish E5; report | finish L2; W1 | report: methods; consistency pass | G2 check, G3 guide |
| 5 | report | report | report | report | report | report |

**Hand-offs** (the producer delivers them, the consumer must not wait longer than needed):

| From → to | What | When |
|---|---|---|
| B → everyone | `common.h` API and CSV format (F2) | day 2 |
| A → C, everyone | compiler and `flags.mk` (F1) | day 3 |
| C → E | library builds for the M4 parts of R2 and R3 (F3) | end of week 1 |
| E → D | transposes with the agreed interface (R1, then R2 and R3) | during week 2 |
| A → E, D | best pack variant as M1-opt (K2) | end of week 3 |
| B → F | α, β, γ (G1) | end of week 2 |
| everyone → F | CSVs in `results/<task>/` | as soon as a sweep is done |

---

## 6. Decisions at the kickoff (F0)

1. **One benchmark harness for all R tasks.** Candidates:
   - [Maximilian/test/driver.c](Maximilian/test/driver.c): one driver for all experiments, checks before timing, cache flush, reads the bindings back, env file;
   - [leo/redist.c](leo/redist.c): source of most current results.
2. **Interface of a transpose** for the FFT pipeline, e.g. `plan = transpose_create(case, method, grid, comm)` and
   `transpose_exec(plan, in, out)`.
3. **Fixed values:** W (20–50), the rule for the rotation count k, the flag set in `flags.mk`.
4. **Fortran/2DECOMP:** rebuild Open MPI with `ifx`, or keep gfortran for 2DECOMP and document that.
5. **Minimal shape set** for E2 and E3. Proposal: 512³, 2048×256×256, 1024×1024×128.
6. **Split of the remaining `dphpc_4gpu` hours** between the streams.
7. **Fallbacks:**
   - If oneAPI does not work by day 3, measure with gcc and the same `flags.mk` and document the exception.
   - If a library does not build with icx, use its gcc build and document it.

---

## 7. Midterm feedback → tasks, and what is parked

| Feedback | Covered by |
|---|---|
| Report the exact flags and keep them the same | F1, `flags.mk`, report section of A |
| Switch to icx/icpx | F1, F3 |
| oneMKL for M4 | F3, E3 (Cluster FFT, MKL backends), E1 (local FFTs), K2 (`mkl_zomatcopy`) |
| 20–50 warm-up, median over 20, groups for the std | F2 |
| Buffer rotation (i mod 6) against L3 effects | F2 |
| Different pinnings | F4, L1 |
| Partitioning and/or replication | R4, E5, L3, L2 |
| Connect to the e2e FFT and explain what is faster | E1–E5, G2, G3 |
| Pack assembly, manual vectorization | K1–K3 |
| Single rank | E4 |
| Vary workloads if there is time | W1–W3 |
| Continue on 1 node | all tasks |
| CPU FFTs now, GPUs later | E1–E5 on the CPU |

**Parked:**
- **Multi-node:** the supervisor will tell us later how to handle it. Until then, the cross-socket results (L1, R4,
  E5) are our stand-in for "node-local vs remote".
- **GPU:** later, possibly with Triton or CUB for pack kernels. Note: as far as we know, Triton needs compute
  capability ≥ 7.0, and the cluster's 1080 Ti GPUs have 6.1; CUB works on them.
