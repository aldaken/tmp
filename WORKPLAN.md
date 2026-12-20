# Work plan after the midterm presentation

## 1. Rules for every experiment

| Rule | Value |
|---|---|
| Benchmark | **Every redistribution experiment uses [Source/](Source/)**: one binary, one timing code, one CSV format. The reusable `redist.h` API exposes transposes to the FFT pipeline (T9). The other benchmark codes in the repo are only sources to port from |
| Branches | Work on top of `main`, and merge a branch as soon as its task is done, so that `main` always shows what exists |
| Compiler | Intel oneAPI `icx` / `icpx` (`ifx` for Fortran), for our code **and** the libraries |
| Toolchain | Nobody installs anything by hand. Everyone uses the scripts from T1/T4: `tools/install.sh` installs pinned versions, and `tools/env.sh` sets the environment and is sourced by every job script. Install into `/scratch/users/<login>/opt` (home has only 20 GiB), or into the team directory if T1 finds one |
| Node type | **Always run on the GTX 1080 Ti nodes** (2 × Xeon E5-2630 v4, the CPU of all earlier results). Otherwise Slurm may pick RTX 5060 Ti nodes (Xeon E5-2680 v4) or RTX 2080 Ti nodes (Xeon Gold 6240), whose results are not comparable. Request `--gpus=4 --prefer=1080ti`, **not** `--gpus=1080ti:4`: naming the GPU model cuts the job from 16 to 8 CPUs, and `--exclude`/`--nodelist` are ignored. `--prefer` is only a wish, so `jobs/run_list.sbatch` checks the CPU and stops on any other node before measuring. We do not use the GPUs; they only get us the cores. Check that the `host` in the CSV is a 1080 Ti node |
| Flags | One file `flags.mk`, included by every Makefile. Proposal: `-O3 -march=broadwell -fp-model=precise` (Xeon E5-2630 v4: AVX2, no AVX-512). The flags never change between experiments, and the report lists them exactly |
| MPI flags | `--mca btl_vader_single_copy_mechanism none --bind-to core --report-bindings`, plus the mapping of the placement |
| Placement | `halves` for every run: the first half of the ranks on socket 0, the second half on socket 1 (`--map-by ppr:P/2:socket`; for P = 1, `--map-by core`) |
| Threads | `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, except the 16-thread single-rank run (T5) |
| Timing | **20 warm-up runs**, then 5 groups of 20 timed runs. Report the median, the standard deviation of the 5 group medians and the 95% CI of the median. 3 jobs per configuration. **Exceptions for large FFTs**, where one run takes seconds and is out of cache: T5 (`jobs/t5_submit.sh`) runs N = 512 and the T9 shapes with 3 warm-up + 20 timed runs (5 groups of 4), N = 1024 with 1 + 10 (5 groups of 2), and the 1-thread runs from N = 512 on in only one of the 3 jobs. T11 (`jobs/fft_submit.sh`) runs 5 warm-up + 60 timed runs (3 groups of 20), one job per shape. T9 (`Personal/vatsal/t9_fft/submit.sh`) runs 3 warm-up + 20 timed runs (5 groups of 4); T10 (`t10_submit.sh`) runs 20 + 100 up to N = 256 and 3 + 20 at N = 512, as T5. Fewer jobs for T9/T10: see "Reductions for T9 and T10" below. Reason: cost (1-thread 1024³ at 20 + 100 would take ~3.5 h ≈ 14 GPU-hours). The group medians spread by ≤ 2% at these sizes (T5 job 17881). The report states the exceptions |
| Cache | Buffer rotation: run i uses buffer set i mod k, k = ⌈200 MiB / tensor size⌉ (4 × the 2 × 25 MB L3; automatic in `common.h`): N = 16: 3200, 32: 400, 64: 50, 128: 7, N ≥ 256: 1 (one run already touches far more than the cache). `--rot-k 1` turns rotation off, for the check that it matters only for small N. The same rule for every benchmark. Measured cold: isolated transposes (T7); whole FFTs are rotated as a whole, so their stages pass data through the cache as in real use |
| Sizes | P ∈ {1, 2, 4, 8, 16}; N ∈ {16, 32, 64, 128, 256, 512}; N = 1024 only for a few runs at P ≥ 8 |
| Correctness | Every run checks its result before it is timed. A wrong run is never recorded |
| Output | The CSV format of the new `common.h`. Each line records the build (compiler and flags), `host` and `job` |
| Scope | 1 node, CPU only. No multi-node runs, no GPUs |
| Budget | P = 16 needs the `dphpc_4gpu` account (50 h). Each person runs their own experiments in their own account; check your hours with `courses` before your first sweep |
| Results | Commit results to git after every sweep. Scratch is not backed up, and home is deleted when access to the cluster ends (the last Monday of the semester holidays) |

## 2. Who does what

Each of the six team members **claims exactly one person**: write your name in "Claimed by" and commit, one member per
person, first come first served.

| Person | When | Tasks | Report section | Claimed by |
|---|---|---|---|---|
| **A** | start (weeks 1–2) | T1, T4, T5, T6 | experimental setup: hardware, compiler, every flag, libraries | Leo |
| **B** | start (weeks 1–2) | T2, T3 | measurement method; the methods M1–M4 as implemented in `Source/` | Djordje |
| **C** | middle (weeks 2–3) | T7, T8 | results: redistribution; data starting on one rank | Maximilian |
| **D** | middle (weeks 2–3) | T9, T10 | background: distributed 3D FFT; results: our FFT pipeline, end to end from one rank | Vatsal |
| **E** | end (weeks 3–4) | T11, T12 | related work (libraries); results: library FFTs, replication, end-to-end comparison | Saksham |
| **F** | end (weeks 3–4) | T13, T14, T15 | model, guide, conclusions, abstract; final editing of the report | |

- Each person writes their report section right after their own tasks, so A and B have nothing left to do at the end.
- A start or middle task counts as done only when its **README says how to build and run it**. The later persons
  use the code without its author.

## 3. Tasks

"Needs" lists the tasks that must be done before this one can be measured. Writing the code can start earlier.

### Start (weeks 1–2): A, B

| ID | Task | Person | Needs | Done when |
|---|---|---|---|---|
| T1 | **Toolchain and flags, as scripts.** The cluster provides no Intel compiler and no MKL, and everyone has their own login, so the result of T1 is a script that anyone can run, not an installation in A's account.<br>• `tools/install.sh` installs only the oneAPI C/C++ compiler and oneMKL (not the whole Base Toolkit, because of the quota), with pinned versions. It runs as a batch job on a 1080 Ti node, because login nodes allow only 0.5 cores sustained.<br>• `tools/env.sh` sets `PATH`, MKL, and `OMPI_CC=icx OMPI_CXX=icpx` for the cluster's Open MPI 4.1.6.<br>• `flags.mk` is included in every Makefile we still use.<br>• **Where to install:** run `space`. If the course has a team directory under `/work/courses` or `/work/projects`, install once there for everyone. Otherwise test whether teammates can read your scratch (`chmod -R o+rX`). If neither works, each member runs `tools/install.sh` once; it is the same script with the same versions.<br>• Fallback: if oneAPI does not work within 3 days, use gcc with the same `flags.mk` and state that in the report | A | – | a **second team member**, from their own account, builds `Personal/leo/redist.c` using only `tools/` |
| T2 | **Timing protocol** in [common.h](common.h): 20 warm-up runs, 5 groups × 20 timed runs, standard deviation of the group medians, buffer rotation, new CSV columns (`Nx,Ny,Nz,pr,pc,rot_k,build,std_us`), P = 1 allowed. Publish the API in the first days: T3, T9 and T13 build on it | B | – | merged into `main`, used by `Personal/leo/redist.c` |
| T3 | **All plan cases in `Personal/leo/redist.c`** (see "Plan rows" below). The code is reused, not rewritten:<br>• `Personal/leo/redist.c` is generic: a case is only two lists of boxes, and M1, M2 and M3 work on any boxes.<br>• Merge branch `prathamesh/person5`; it adds M3 and `slab_xpencil`.<br>• Copy only the box definitions of the missing cases from two forks of the same file: `slab_zy` and `pencil_xy` from [Personal/vatsal/src/redist.c](Personal/vatsal/src/redist.c); `ypencil_zpencil` and `block_zslab` from `Personal/saksham/saksham_bundle/saksham/src/redist_yz.c`.<br>• Make every transpose callable as a function (`create` / `exec`) for T9 and T12.<br>• Add the rows to [jobs/submit.sh](jobs/submit.sh) | B | T2 | all cases correct with M1–M3 at P = 1–16; README lists the cases, the methods and the function interface |
| T4 | **Libraries and M4.** Add heFFTe (MKL backend), 2DECOMP&FFT (MKL backend) and COSTA, with pinned versions, to `tools/install.sh`, built with T1's compiler; also link the oneMKL Cluster FFT. Add M4 to `Personal/leo/redist.c` by reusing the existing C-callable wrappers: heFFTe from [Personal/Maximilian/exp_p07_08.cpp](Personal/Maximilian/exp_p07_08.cpp) (P07); 2DECOMP and COSTA from saksham's `decomp_wrap.f90` and `costa_wrap.cpp` (P17), which were written for a fork of `Personal/leo/redist.c` and take the same boxes. Write the drivers for the full 3D library FFTs that T11 runs. Fortran: rebuild Open MPI with `ifx`, or build 2DECOMP with gfortran and document that | A | T1, T3 | a second team member installs the libraries with `tools/install.sh`; M4 runs in `Personal/leo/redist.c` as listed below; the FFT drivers pass a correctness test; README |
| T5 | **Single-rank baseline:** the whole 3D FFT with oneMKL on one rank, with 1 thread and with 16 threads (`OMP_PLACES=cores`), N = 16–1024, 3 jobs. Reference for every speedup and for T10 | A | T1, T2 | CSV in `Results/` |
| T6 | **Re-run the microbenchmarks.** Re-run the ping-pong (branch `prathamesh/person5`) and `copy_bw` (saksham) with buffer rotation and `flags.mk`, in one short job. Why: the existing ping-pong reuses one buffer, so on the same socket messages of 128 KB–8 MB come from the L3 and run 2.0–2.5× faster than the fit. Our transposes send messages of exactly that size | A | T1, T2 | α, β (same socket and across sockets) and γ, measured with a cold cache |

### Plan rows: where each one runs

Every 1-node row of the plan sheet is re-run in T7 with `Source/redist`. No row needs a new benchmark.

| `--case` | 1-node rows | Box definition comes from | M1 / M2 / M3 | M4 |
|---|---|---|---|---|
| `slab_zy` | S01, S03, S05 | `Personal/vatsal/src/redist.c` | generic code | COSTA |
| `slab_zx` | S07, S09, S11 | unified layout definitions | generic code | COSTA |
| `pencil_xy` | P01, P03, P05, P07; grids of P09, P10 | `Personal/vatsal/src/redist.c` | generic code | heFFTe (P07), 2DECOMP, COSTA |
| `ypencil_zpencil` | P11, P13, P15, P17; grids of P19, P20 | saksham `redist_yz.c` | generic code | 2DECOMP (P17), COSTA, heFFTe |
| `block_xpencil` | B01, B03, B05 | unified layout definitions (M3 from branch `prathamesh/person5`) | generic code | COSTA |
| `block_zslab` | B07, B09, B11 | saksham `redist_yz.c` | generic code | COSTA |
| `slab_xpencil` | X01, X02, X03 (marked "several nodes" in the sheet, but they run on one node) | branch `prathamesh/person5` | generic code | COSTA |
| `root_*` (T8) | new | new layout: rank 0 owns everything | generic code | – (shared-memory window instead) |

- **Not run:** every "several nodes" row (S02, S04, …, B12). The rule is one node only.
- **Replaced by `Source/`, used only as reference values:** `Personal/Maximilian/` (S05, S11, P05, P07), `Personal/djordje/`
  (P11, P13, B07, B09) and the measurement code of saksham's `redist_yz.c`.

### Middle (weeks 2–3): C, D

| ID | Task | Person | Needs | Done when |
|---|---|---|---|---|
| T7 | **Redistribution sweeps:** every 1-node plan row listed below, × M1, M3 and M4, plus M2 only at N = 512 (so far M1 ≈ M2). Pencil grids: square √P × √P, skinny 2 × P/2 and flat P/2 × 2 (rows P09/P10/P19/P20; at P = 8 the grids are 2×4 and 4×2). Sizes and repetitions as in section 1 | C | T1, T3, T4 | one CSV per plan row in `Results/`, all correct |
| T8 | **One rank holds all the data (redistribution).** New cases in the unified engine; for M1–M3 they are only a new source layout (rank 0's box is the whole tensor, every other box is empty), so the only new code is the shared-memory window. Rank 0 holds the whole tensor and distributes it into z-slabs, x-pencils or 3D blocks; and the reverse, collecting everything on rank 0. Methods: M1 (rank 0 packs, then `MPI_Scatterv` / `MPI_Gatherv`; z-slabs are contiguous and need no pack), M2 (`MPI_Isend` / `MPI_Irecv` per rank), M3 (one subarray datatype per rank), and a shared-memory window (`MPI_Win_allocate_shared`: every rank copies its own part directly from rank 0's memory, possible only within one node). The question: M1–M3 are limited by how fast rank 0 alone can copy (about 8 GB/s for one rank, saksham `copy_bw`); the window lets all ranks copy at the same time | C | T3 | all cases correct and measured; best method per target layout |
| T9 | **Our own FFT pipeline:** local FFTs with oneMKL, transposes through `Source/redist.h` (M1, M2, M3).<br>• Slab: 2D FFT → 1 transpose → 1D FFT.<br>• Pencil: 1D FFT → x→y → 1D FFT → y→z → 1D FFT, on grids Pr × Pc including 1 × P.<br>• Block input and output.<br>Shapes 512³, 2048×256×256 and 1024×1024×128. Time per stage, forward and backward, error compared with a P = 1 run | D | T1, T3 | all decompositions × methods measured, 3 jobs; README |
| T10 | **One rank holds all the data (end to end):** rank 0 holds the data → distribute (best method of T8) → distributed FFT (T9) → collect on rank 0. Compare with the FFT on rank 0 alone (T5, 1 and 16 threads). Two routes: distribute directly into pencils, or into z-slabs (contiguous) and then transpose. The question: from which N and P does distributing pay off when the data starts and ends on one rank? | D | T5, T8, T9 | break-even N per P, for both routes |

**Reductions for T9 and T10** (person D, budget). Three jobs of everything would cost ≈ 79 GPU-hours; `dphpc_4gpu` had 22 left. What is measured, all at 1 job per configuration unless stated:

| Task | Measured (job) | Left out of the plan |
|---|---|---|
| T9 | P = 16 only (as T11). The 3 shapes × slab and every pencil grid (1×16 … 16×1) × M1–M3, native input/output (18108); **512³ in 2 jobs** (18108, 18132). Block input/output with M1 (18108) and M3 (18132) | jobs 2–3 for 2048×256×256 and 1024×1024×128, job 3 for 512³, block input/output with M2 (≈ 8 GPU-hours) |
| T10 | Transposes of the FFT with **M3 only** (fastest in T9 job 18108, by 25–30 %). Distribute/collect with M1 (baseline) and T8's shared-memory window (7–8× faster than M1 in T8). Slab and pencil (near-square grid). `root` and `root-slab`: P = 4, 16 at N = 16–512 (18130) and P = 2, 8 at N = 16–256 (18131). `native` (the FFT alone): P = 4, 16 at N = 16–512 (18132) | P = 2, 8 at N = 512; `native` at P = 2, 8; jobs 2–3 (≈ 21 GPU-hours) |

The T10 comparison uses T5 (1 and 16 threads); T5 has 3 jobs except 1 thread from N = 512 on (1 job). The report states these reductions.

### End (weeks 3–4): E, F

| ID | Task | Person | Needs | Done when |
|---|---|---|---|---|
| T11 | **Library FFTs:** run T4's drivers with the configurations of T9: heFFTe (`use_pencils` on/off; alltoall, alltoallv, p2p, p2p_plined; `use_reorder`), 2DECOMP&FFT (`p_row` × `p_col` including 1 × P), oneMKL Cluster FFT (slab). 3 jobs | E | T2, T4 | comparison with T9 at the same N, P and shape |
| T12 | **Replication**, c = 2 (each socket holds a full copy). Redistribution part, in the unified engine: the cost of creating the copy, and the transpose that then stays on one socket. FFT part, in T9's pipeline: slab FFT with redundant x-FFTs. Compare with the partitioned version, with and without creating the copy | E | T3, T9 | when does replication pay off? |
| T13 | **One analysis script** for the new CSV format. It replaces `Personal/leo/plot.py`, `Personal/saksham/plots/make_plots.py` and `Results/m_methods_comparison.py`. Figures: time vs N, time vs P, breakdown, speedup vs P = 1, error bars from the standard deviation | F | T2 | every figure of the report comes from it |
| T14 | **α-β-γ model.** Start from the existing ping-pong fits and `copy_bw`, refit on T6, then predict T7–T11 without fitting to them. It must handle:<br>• β inside vs outside the cache;<br>• the overhead per message of each method: ping-pong α is 0.6–0.9 µs, but saksham's `message_size` analysis found about 2.5 µs per message inside the exchange;<br>• the link between the sockets: about 10 GB/s per direction, which agrees with saksham's 22 GB/s for both directions together;<br>• a single source rank for T8 | F | T6, T7, T8, T9, T11 | the model, its error table, the predicted crossovers |
| T15 | **The guide:** for each case, N and P, the best decomposition, grid, method and division, plus the scenario "data starts on one rank". Heatmaps, a decision tree, the speedup over T5 and over heFFTe's defaults | F | T7, T10, T11, T12, T13, T14 | the guide figures and table for the report |

## 4. Dependencies

An arrow means the target cannot be measured before the source is done. Tasks with no path between them run in
parallel. Colour = person.

```mermaid
flowchart LR
  subgraph PH1["Start · weeks 1–2 · A, B"]
    T1["T1 Toolchain · A"]
    T2["T2 Timing protocol · B"]
    T3["T3 Cases in Personal/leo/redist.c · B"]
    T4["T4 Libraries, M4 · A"]
    T5["T5 Single rank · A"]
    T6["T6 Microbenchmarks · A"]
  end
  subgraph PH2["Middle · weeks 2–3 · C, D"]
    T7["T7 Redistribution sweeps · C"]
    T8["T8 One rank → all · C"]
    T9["T9 FFT pipeline · D"]
    T10["T10 One rank → FFT → one rank · D"]
  end
  subgraph PH3["End · weeks 3–4 · E, F"]
    T11["T11 Library FFTs · E"]
    T12["T12 Replication · E"]
    T13["T13 Analysis script · F"]
    T14["T14 Model · F"]
    T15["T15 Guide · F"]
  end

  T1 --> T4 & T5 & T6 & T7 & T9
  T2 --> T3 & T5 & T6 & T11 & T13
  T3 --> T4 & T7 & T8 & T9 & T12
  T4 --> T7 & T11
  T5 & T8 & T9 --> T10
  T9 --> T12
  T6 & T7 & T8 & T9 & T11 --> T14
  T7 & T10 & T11 & T12 & T13 & T14 --> T15

  classDef pA fill:#fde2e2,stroke:#c0392b,color:#000
  classDef pB fill:#e2ecfd,stroke:#2c5aa0,color:#000
  classDef pC fill:#e3f6e5,stroke:#2e7d32,color:#000
  classDef pD fill:#fff1d6,stroke:#b9770e,color:#000
  classDef pE fill:#efe3fb,stroke:#7b3fa0,color:#000
  classDef pF fill:#dff5f5,stroke:#1f7a7a,color:#000
  class T1,T4,T5,T6 pA
  class T2,T3 pB
  class T7,T8 pC
  class T9,T10 pD
  class T11,T12 pE
  class T13,T14,T15 pF
```

**Critical path:** T2 → T3 → T9 → T10 / T12 → T15. T2 and T3 (person B) block the most work, so B gets the
API of T2 out in the first days.
