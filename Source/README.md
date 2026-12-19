# Unified redistribution benchmark

This directory contains the common redistribution engine and benchmark used for the plan's one-node transpose cases. The older `Personal/leo/`, `Personal/vatsal/`, `Personal/djordje/`, and Saksham implementations remain as historical/reference sources; new experiments should use this implementation.

## Build and run

On the cluster, source the pinned toolchain and build the benchmark plus reusable static library:

```sh
source tools/env.sh
make -C Source
mpirun --oversubscribe -np 4 Source/redist \
  --case slab_zx --method alltoallv -N 64
```

For a local MPI installation without oneAPI, use `DPHPC_COMPILER=gcc make -C Source`.

Run the local correctness matrix with `source tools/env.sh && make -C Source test` (or use `DPHPC_COMPILER=gcc` locally). It checks all seven cases with M1–M3 at P=1,2,4,8,16 and both 2×4/4×2 pencil grids at P=8.

The executable uses the common CLI/timing/CSV implementation in `common.h`. Defaults are 20 warm-ups, 100 timed runs (5 groups of 20), and buffer rotation: `--rot-k` sets (automatic by default, see `common.h`) of input and output tensors, and run i uses set i mod k, for every method; M1/M2 also rotate their staging buffers. The output of one run is checked before the timing; a wrong case is reported with `correct=NO` and not timed. For local correctness smoke tests, shorter settings are available, for example `--warmup 1 --iters 2`. The result line reports `correct=yes` only if all output values match their expected global coordinates.

Common options include `-N n` for a cube, `--Nx n --Ny n --Nz n` for a rectangular tensor, `--grid gx,gy,gz` for block layouts, and `--pgrid a,b` for pencil layouts. Process-grid factors must multiply to the MPI rank count and divide the corresponding tensor dimensions. If omitted, near-square/near-cubic grids are selected where applicable.

For example, compare the two P=8 shapes for either pencil transpose with `--pgrid 2,4` and `--pgrid 4,2`. For block-to-pencil cases, `--grid` controls the 3-D source decomposition independently of `--pgrid` for the pencil destination.

## Unified cases

| Case | Source layout | Destination layout | Relevant plan rows |
|---|---|---|---|
| `slab_zy` | z-slabs | y-slabs | S01, S03, S05 |
| `slab_zx` | z-slabs | x-slabs | S07, S09, S11 |
| `pencil_xy` | x-pencils | y-pencils | P01, P03, P05 |
| `ypencil_zpencil` | y-pencils | z-pencils | P11, P13, P15 |
| `block_xpencil` | 3-D blocks | x-pencils | B01, B03, B05 |
| `block_zslab` | 3-D blocks | z-slabs | B07, B09, B11 |
| `slab_xpencil` | z-slabs | x-pencils | X01, X02, X03 |

Every case supports the three hand-written methods:

- `alltoallv` (M1): pack to contiguous staging buffers, `MPI_Alltoallv`, unpack.
- `p2p` (M2): pack, nonblocking point-to-point exchange with only nonempty partners, unpack.
- `alltoallw` (M3): one MPI subarray datatype per nonempty partner and `MPI_Alltoallw`, without manual pack/unpack.

and the library methods (M4, T4), the same boxes moved by a library (`m4.h`, `m4.cpp`, `m4_decomp.f90`):

| `--method` | Library | Cases |
|---|---|---|
| `heffte` (alltoallv), `heffte_alltoall`, `heffte_p2p`, `heffte_p2p_plined` | heFFTe 2.4.1 `reshape3d`, no local reorder | all |
| `costa` | COSTA 2.3.3 `transform`, the tensor as an Nz × (Ny·Nx) matrix | all |
| `2decomp` | 2DECOMP&FFT 2.2.0 `transpose_x_to_y` / `transpose_y_to_z` | `pencil_xy`, `ypencil_zpencil` |

M4 is built when `tools/env.sh` finds the libraries (`tools/install.sh`); otherwise `m4_stub.c` takes its place and the M4 methods stop with a message. The libraries do the whole redistribution in one call, so M4 reports all its time as `exchange_us` (pack and unpack are 0). heFFTe uses the same exchange communicator as M1–M3; COSTA always gets all ranks (it needs boxes covering the whole tensor) and sends only non-empty overlaps. 2DECOMP's ranks are renumbered so that its grid matches the plan's, and plan creation checks that its pencils equal the plan's boxes. 2DECOMP keeps one decomposition per process, so one `2decomp` plan at a time. Rows: `jobs/submit.sh m4`.

The two pencil-to-pencil cases use a communicator for their actual exchange group: `pencil_xy` groups ranks sharing the z-pencil index, and `ypencil_zpencil` groups ranks sharing the x-pencil index. Other layouts use the supplied communicator. Layouts are represented as per-rank boxes and the same intersection-based communication engine implements all three methods.

## Code map

The implementation is split by responsibility so a reader can follow a transpose without tracing one large source file:

| File | Responsibility |
|---|---|
| `bench.c` | CLI parsing, benchmark setup, timing, verification, and CSV output |
| `redist.h` | Public opaque-plan API used by benchmark and FFT clients |
| `redist_internal.h` | Private plan state and interfaces between implementation modules |
| `layout.c` | Case/method parsing, process-grid validation, rank boxes, and pencil communicators |
| `exchange.c` | Box intersections, packing, MPI datatype setup, and M1–M4 execution |
| `m4.h`, `m4.cpp`, `m4_decomp.f90`, `m4_stub.c` | M4: heFFTe, COSTA and 2DECOMP behind the plan interface |
| `plan.c` | Collective plan creation and cleanup |
| `redist.c` | Public execution/accessor functions and deterministic correctness data |
| `test_all.c` | MPI correctness matrix across cases, methods, rank counts, and pencil-grid shapes |

The plan follows the same sequence for every case:

1. Validate the case and process grid, then create the exchange communicator if the case is a pencil transpose.
2. Describe each rank's source and destination as global-coordinate boxes.
3. Intersect each local source box with partner destination boxes to derive send/receive regions.
4. Prepare either staging buffers (M1/M2) or subarray datatypes (M3), then reuse that plan for each execution.

The case-specific code ends at box construction. Packing, partner selection, and MPI calls are shared by all cases, which keeps layout changes separate from communication-method changes.

## Callable API

`redist.h` exposes an opaque reusable plan:

1. `redistribution_plan_create()` collectively creates the layout, exchange communicator, counts/displacements, staging buffers or MPI datatypes.
2. `redistribution_plan_exec()` performs one transpose and optionally returns pack/exchange/unpack durations in seconds. A plan can be reused for repeated FFT stages and rotates M1/M2 staging buffers on each call.
3. `redistribution_plan_destroy()` releases the plan and any subcommunicator it owns.

Input and output arrays are local, contiguous boxes with x fastest, then y, then z. `redistribution_plan_local_boxes()` and `redistribution_plan_local_counts()` describe the exact buffers expected on each rank. Test-data helpers are included for correctness checks. Build the callable implementation as `Source/libredist.a`; include `Source/redist.h` and link the archive when using it from an FFT pipeline.
