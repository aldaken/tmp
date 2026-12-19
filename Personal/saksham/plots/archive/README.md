# Archive

This folder also holds the two explanatory diagrams, `methods_diagram` (every stage, call and copy of the four
methods on a small example) and `data_division` (how the tensor is divided in the y → z step). Both are described
in [../README.md](../README.md).

## Archived experiments

Experiments that are not part of the main analysis (see [../README.md](../README.md) for the methods, the
placement and the three main figures). Regenerate these figures with
`python Personal/saksham/plots/make_plots.py --archive`.

Unless stated otherwise: P = 16, ranks 0–7 on socket 0 and 8–15 on socket 1 (job 4629, `studgpu-node06`).
The "memcpy" unit is the time one rank needs to `memcpy` its whole share of the tensor while all ranks do the
same (46.2 ms at N = 512). "e1" below refers to the main figure `2decomp/vary_N.png`.

![](scaling_from_P1.png)

**scaling_from_P1 · No method reaches 16× speedup; M3 scales best, M4 worst.**
Speedup = time at P = 1 ÷ time at P = 16 (P = 16 with the placement above). At N = 512: M3 7.0×, M1 5.7×, M2 4.7×,
M4 3.5×. All methods are bound by memory bandwidth, which does not grow with the number of ranks: one rank copies at
7.9 GB/s, 16 ranks at about 46 GB/s in total (5.9×). The differences come from the P = 1 baselines: with one rank,
Open MPI's datatype self-copy makes M3 slow (2.8 memcpy), so it gains more; M4 with one rank is a pack plus one
contiguous copy (1.9 memcpy), so it gains less. P = 1 and 4 were measured on `studgpu-node02` (job 4184, all ranks on
socket 0), P = 16 on `studgpu-node06`; both nodes give the same memcpy and pack times up to N = 256.

![](setup_cost.png)

**setup_cost · M3's setup is negligible, M4's setup matters only for small N.**
`MPI_Type_create_subarray` only stores a description (3 sizes, 3 offsets) for each partner: 0.05–0.08 ms, independent
of N. `decomp_2d_init` creates Cartesian communicators, computes the decomposition for all three pencil orientations
and initialises the library's memory pool: 2.2–7.1 ms. That is large compared with one transpose at small N and small
at large N. The higher values at N = 16 (the library's first call in the job) and N ≥ 256 (largest pool buffers) are
probably one-time allocation effects; this is not verified.

![](memcpy_efficiency.png)

**memcpy_efficiency · M3 reaches about 40% of memcpy speed, M4 about 35%, M1/M2 about 18%.**
These are the totals of e1 inverted (1 / 2.36 ≈ 42%, 1 / 3.11 ≈ 32%, 1 / 6.05 ≈ 17% at N = 512). With "together", M3
reached 66–76%; the difference is the cross-socket traffic, which M3 now pays and M4 does not. That is why M3 and M4
are much closer here than in a placement that keeps every group on one socket.

![](copy_model.png)

**copy_model · The copy-count model predicts M4, but underestimates M1–M3.**
The model only counts copies through local memory (3.75 for M1/M2/M4, 1.75 for M3). It has no term for data crossing
sockets. M4 has none and lands near or below the line (it skips the unpack the model assumed). M1–M3 lie above the
line because 2 of 3 partners are on the other socket, which the model ignores. The cross-socket term from e7 explains
M3's measured time: at N = 256, its "together" time (7.5 ms) plus 134 MB crossing at 22 GB/s (6.1 ms) gives 13.6 ms,
against 13.7 ms measured.

![](socket_cost.png)

**socket_cost · The extra time is proportional to the bytes crossing sockets, independent of method and rank count.**
Each socket has its own memory controller and L3 cache. Data copied to a rank on the other socket has to cross the
link between the two CPUs, which has a fixed bandwidth (fitted: 22 GB/s). Every byte that crosses therefore adds the
same time, whether M3 or M4 sends it and whether 2 or 16 ranks are active. (Data: `cluster_results/archive/socket_placement/`, job 4182, `studgpu-node02`.)

![](socket_placement.png)

**socket_placement · "split" is slowest, and unbound lands close to it.**
Placement decides how many bytes cross. "oneout" sends 805 MB across at N = 512 and "split" 1074 MB, so split costs
more. The placement used for e1 (ranks 0–7 / 8–15) is exactly "split" for M1–M3 and "together" for M4. Without
pinning, the OS also tends to fill socket 0 first, which is why unbound lands near split for M3.

![](message_size.png)

**message_size · Time is flat below about 10 KB per message and linear above.**
Each message has a fixed cost (α ≈ 2.5 µs) for matching sender and receiver and synchronising through the shared
segment. Below about 10 KB this dominates; above it, the copy time dominates and grows with size. The per-byte rate
is β ≈ 1.1 GB/s per rank with this placement, against 1.8 GB/s with "together": with 2 of 3 partners on the other
socket, most bytes cross the 22 GB/s link that all 16 ranks share. M1 and M2 fit the same α and β because they use the
same transport.

![](reproducibility.png)

**reproducibility · Pinned runs repeat within about 1%, unbound runs vary by up to 81%.**
Without binding, the OS chooses each rank's core in every run and may move ranks during a run. That changes which
partners share a socket (socket_cost) and which data is in which cache. Pinned runs fix this, so the only remaining variation
is noise. (Data: `cluster_results/archive/together_run1/`, `together_run2/` and `socket_placement/`; jobs 4182, 4184, 4185, all "together" or the e7 placements, on `studgpu-node02`.)
