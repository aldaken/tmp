/**
 * exp_p07_08.cpp - core of P07/P08
 *
 *   family   Pencil (2D cut), process grid sqrt(P) x sqrt(P)
 *   step     x-pencils -> y-pencils, same decomposition as P05/P06
 *   method   M4 = library reference, heFFTe's reshape layer
 *   P07 / P08 = the same program; one node or several is decided by the
 *   launcher, not by this code.
 *
 * C++ and not C because heFFTe's reshape layer is a C++ template API
 * (std::unique_ptr, std::vector, box3d<index>); its C interface, heffte_c.h,
 * exposes only whole FFTs (heffte_forward_... and heffte_backward_...), not a
 * bare redistribution. The extern "C" block at the bottom keeps test/ in C.
 *
 * heFFTe chosen over 2DECOMP&FFT: C++ rather than Fortran, actively developed
 * as part of ECP, GPU backends (CUDA/ROCm/oneAPI), and it takes explicit box
 * descriptions, so the decomposition of P05/P06 can be reproduced exactly
 * instead of adopting the library's own.
 *
 * ---------------------------------------------------------------------------
 *  No layout transposition
 * ---------------------------------------------------------------------------
 *  Both boxes are created with order {0, 1, 2}, i.e. dimension 0 (x) is the
 *  fastest in memory on both sides:
 *
 *      source      [nz_loc][ny_loc][Nx]
 *      destination [nz_loc][Ny][nx_loc]
 *
 *  heFFTe indexes a box as data[k*plane + j*line + i] with i = dim 0, so
 *  order {0,1,2} is exactly the C layout above, identical to P05/P06.
 *
 *  This matters for what make_reshape3d() builds: when input and output boxes
 *  carry the SAME order it uses direct_packer (plain strided copy); only a
 *  differing order makes it insert transpose_packer, which is the local
 *  transpose we are deliberately not measuring here. plan_options::use_reorder
 *  is set to false for the same reason, though for a bare reshape it is the
 *  box orders that decide.
 *
 * ---------------------------------------------------------------------------
 *  What this measures, and the fairness caveat for the report
 * ---------------------------------------------------------------------------
 *  heFFTe's reshape packs into contiguous staging buffers and then calls one
 *  MPI collective (MPI_Alltoallv by default). Structurally that is M1, not M3:
 *  P07/P08 is therefore "M1 done by a tuned library", and the honest reading
 *  of P05-P08 together is M3-by-hand vs M1-by-library, not "our M3 vs their
 *  M3". plan_options::algorithm selects the collective, so the same geometry
 *  can be run against alltoallv / alltoall / p2p / p2p_plined for a per-method
 *  reference rather than a single number.
 */
/* The deprecated MPI C++ bindings are not used here and warn under -Wextra. */
#define OMPI_SKIP_MPICXX  1
#define MPICH_SKIP_MPICXX 1
#include <mpi.h>

#include <heffte.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "exp_pencil.h"   /* block_range, Pencil, GridMap, pencilxy_geometry */

/* ========================================================================= */
/*  Boxes                                                                    */
/* ========================================================================= */

using index_t = long long;
using box_t   = heffte::box3d<index_t>;

/* heFFTe box dimensions are (x, y, z) and `high` is INCLUSIVE. An empty range
 * (a rank with no indexes on some axis) must therefore produce high < low,
 * which box3d::empty() recognises - that is what low+count-1 does for count 0. */
static box_t make_box(long x0, long nx, long y0, long ny, long z0, long nz)
{
    return box_t({ (index_t)x0, (index_t)y0, (index_t)z0 },
                 { (index_t)(x0 + nx - 1), (index_t)(y0 + ny - 1), (index_t)(z0 + nz - 1) },
                 { 0, 1, 2 });   /* x fastest, no transposition */
}

/** Source box of rank r: whole x, own y-range, own z-range. */
static box_t src_box_of(long Nx, long Ny, long Nz, int P, int Pr, int Pc,
                        GridMap map, int r)
{
    Pencil g{};
    if (pencilxy_geometry(&g, P, r, Nx, Ny, Nz, Pr, Pc, map) != 0)
        return make_box(0, 0, 0, 0, 0, 0);          /* empty box */
    return make_box(0, Nx, g.y0, g.ny_loc, g.z0, g.nz_loc);
}

/** Destination box of rank r: own x-range, whole y, same z-range. */
static box_t dst_box_of(long Nx, long Ny, long Nz, int P, int Pr, int Pc,
                        GridMap map, int r)
{
    Pencil g{};
    if (pencilxy_geometry(&g, P, r, Nx, Ny, Nz, Pr, Pc, map) != 0)
        return make_box(0, 0, 0, 0, 0, 0);
    return make_box(g.x0, g.nx_loc, 0, Ny, g.z0, g.nz_loc);
}

/* ========================================================================= */
/*  Handle                                                                   */
/* ========================================================================= */

/* box3d keeps its members const, so it is not assignable and cannot be stored
 * and overwritten here; only the element counts are kept, derived from the
 * same geometry the boxes were built from. */
struct PencilLib {
    Pencil   g;                                     /* same geometry as P05/P06 */
    std::unique_ptr<heffte::reshape3d_base<index_t>> shaper;
    std::vector<elem_t> workspace;                  /* complex double, in elements */
    std::size_t src_elems = 0, dst_elems = 0;
};

/* ========================================================================= */
/*  C API, so test/ can stay in C                                            */
/* ========================================================================= */

extern "C" {

/**
 * Builds the reshape plan. `algorithm` picks heFFTe's collective:
 *   0 = alltoallv (heFFTe default)   1 = p2p_plined
 *   2 = p2p                          3 = alltoall (padded)
 * Returns NULL if the geometry is invalid. Plan construction is collective.
 */
void *pencilxy_lib_create(MPI_Comm world, long Nx, long Ny, long Nz,
                          int Pr, int Pc, int grid_map, int algorithm)
{
    int P = 0, rank = 0;
    MPI_Comm_size(world, &P);
    MPI_Comm_rank(world, &rank);

    const GridMap map = (grid_map == 1) ? GRID_COL_MAJOR : GRID_ROW_MAJOR;

    PencilLib *h = new PencilLib();
    if (pencilxy_geometry(&h->g, P, rank, Nx, Ny, Nz, Pr, Pc, map) != 0) {
        delete h;
        return nullptr;
    }

    /* heFFTe wants every rank's box, indexed by rank, on every rank. The
     * decomposition is deterministic, so each rank can build the full lists. */
    std::vector<box_t> in_boxes, out_boxes;
    in_boxes.reserve((std::size_t)P);
    out_boxes.reserve((std::size_t)P);
    for (int r = 0; r < P; r++) {
        in_boxes.push_back(src_box_of(Nx, Ny, Nz, P, Pr, Pc, map, r));
        out_boxes.push_back(dst_box_of(Nx, Ny, Nz, P, Pr, Pc, map, r));
    }
    h->src_elems = (std::size_t)in_boxes[(std::size_t)rank].count();
    h->dst_elems = (std::size_t)out_boxes[(std::size_t)rank].count();

    heffte::plan_options opts(heffte::backend::stock{});
    opts.use_reorder = false;                 /* no local transpose */
    opts.use_pencils = true;                  /* we hand it pencils already */
    switch (algorithm) {
        case 1:  opts.algorithm = heffte::reshape_algorithm::p2p_plined; break;
        case 2:  opts.algorithm = heffte::reshape_algorithm::p2p;        break;
        case 3:  opts.algorithm = heffte::reshape_algorithm::alltoall;   break;
        default: opts.algorithm = heffte::reshape_algorithm::alltoallv;  break;
    }

    /* stream_type is void* for every CPU backend, hence nullptr. */
    h->shaper = heffte::make_reshape3d<heffte::backend::stock>(
                    nullptr, in_boxes, out_boxes, world, opts);

    /* make_reshape3d returns an empty pointer when the two layouts are
     * identical and equally ordered - true at P = 1, where an x-pencil and a
     * y-pencil are both the whole tensor. Then the exchange is a plain copy. */
    if (h->shaper) h->workspace.resize(h->shaper->size_workspace());

    return h;
}

/** One redistribution: src (x-pencil) -> dst (y-pencil). */
void pencilxy_lib_exchange(void *handle, const elem_t *src, elem_t *dst)
{
    PencilLib *h = static_cast<PencilLib *>(handle);
    if (h->shaper)
        h->shaper->apply(1 /* batch_size */, src, dst, h->workspace.data());
    else
        std::memcpy(dst, src, h->src_elems * sizeof(elem_t));
}

std::size_t pencilxy_lib_src_elems(const void *handle)
{ return static_cast<const PencilLib *>(handle)->src_elems; }

std::size_t pencilxy_lib_dst_elems(const void *handle)
{ return static_cast<const PencilLib *>(handle)->dst_elems; }

/** Bytes of scratch heFFTe asked for (0 when no reshape is needed). */
std::size_t pencilxy_lib_workspace_bytes(const void *handle)
{ return static_cast<const PencilLib *>(handle)->workspace.size() * sizeof(elem_t); }

/** 1 if heFFTe decided no communication is needed at all. */
int pencilxy_lib_is_noop(const void *handle)
{ return static_cast<const PencilLib *>(handle)->shaper ? 0 : 1; }

void pencilxy_lib_destroy(void *handle)
{ delete static_cast<PencilLib *>(handle); }

} /* extern "C" */

/* ========================================================================= */
/*  Stand-alone program (P07/P08): setup + exchange only                     */
/* ========================================================================= */
#ifndef EXP_AS_LIBRARY

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, P = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    long nx = 128, ny = 128, nz = 128;
    int  iters = 10, grid_map = 0, algorithm = 0;
    const char *alg_name = "alltoallv";

    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--shape") && i + 1 < argc &&
            std::sscanf(argv[++i], "%ldx%ldx%ld", &nx, &ny, &nz) == 3) continue;
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) {
            iters = std::atoi(argv[++i]); continue;
        }
        if (!std::strcmp(argv[i], "--grid-map") && i + 1 < argc) {
            const char *v = argv[++i];
            if      (!std::strcmp(v, "row")) grid_map = 0;
            else if (!std::strcmp(v, "col")) grid_map = 1;
            else { if (!rank) std::fprintf(stderr, "--grid-map row|col\n");
                   MPI_Finalize(); return 2; }
            continue;
        }
        if (!std::strcmp(argv[i], "--algorithm") && i + 1 < argc) {
            const char *v = argv[++i];
            if      (!std::strcmp(v, "alltoallv")) { algorithm = 0; alg_name = v; }
            else if (!std::strcmp(v, "p2p_plined")){ algorithm = 1; alg_name = v; }
            else if (!std::strcmp(v, "p2p"))       { algorithm = 2; alg_name = v; }
            else if (!std::strcmp(v, "alltoall"))  { algorithm = 3; alg_name = v; }
            else { if (!rank) std::fprintf(stderr,
                       "--algorithm alltoallv|p2p|p2p_plined|alltoall\n");
                   MPI_Finalize(); return 2; }
            continue;
        }
        if (rank == 0)
            std::fprintf(stderr, "usage: %s [--shape NXxNYxNZ] [--iters N] "
                                 "[--grid-map row|col] "
                                 "[--algorithm alltoallv|p2p|p2p_plined|alltoall]\n",
                         argv[0]);
        MPI_Finalize();
        return 2;
    }
    if (nx < 1 || ny < 1 || nz < 1 || iters < 1) {
        if (rank == 0) std::fprintf(stderr, "invalid arguments (shape and iters must be >= 1)\n");
        MPI_Finalize();
        return 2;
    }

    int Pr = 0, Pc = 0;
    if (pencil_grid_square(P, &Pr, &Pc) != 0) {
        if (rank == 0)
            std::printf("[skip] P=%d is not a perfect square (pencil needs 1, 4, 9, 16, ...)\n", P);
        MPI_Finalize();
        return 0;
    }

    void *h = pencilxy_lib_create(MPI_COMM_WORLD, nx, ny, nz, Pr, Pc, grid_map, algorithm);
    if (!h) {
        if (rank == 0) std::fprintf(stderr, "[ERROR] pencilxy_lib_create failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const std::size_t src_elems = pencilxy_lib_src_elems(h);
    const std::size_t dst_elems = pencilxy_lib_dst_elems(h);
    /* Plain new[] rather than the 64-byte slab_alloc of the M3 experiments:
     * heFFTe copies through its own workspace, so the alignment of these two
     * buffers is not what this measurement is about. */
    std::vector<elem_t> src(src_elems), dst(dst_elems);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
        std::printf("exp_p07_08: pencil x->y, M4 heFFTe reshape | P=%d, grid %dx%d | "
                    "%ldx%ldx%ld | grid-map=%s algorithm=%s | no transposition | "
                    "workspace %.2f MiB%s | %d exchanges\n",
                    P, Pr, Pc, nx, ny, nz, grid_map ? "col" : "row", alg_name,
                    pencilxy_lib_workspace_bytes(h) / 1048576.0,
                    pencilxy_lib_is_noop(h) ? " (no-op: layouts identical)" : "",
                    iters);

    for (int i = 0; i < iters; i++) pencilxy_lib_exchange(h, src.data(), dst.data());

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::printf("exp_p07_08: done\n");

    pencilxy_lib_destroy(h);
    MPI_Finalize();
    return 0;
}

#endif /* EXP_AS_LIBRARY */
