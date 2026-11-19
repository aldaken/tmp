/**
 * exp_pencil.h - API of the pencil experiments (2D process grid Pr x Pc)
 *
 * Builds on common.h: block_range(), ExchangePlan, slab_exchange(),
 * plan_destroy(), slab_alloc(), xmalloc() are reused unchanged.
 *
 * P05 / P06: pencil x -> y, method M3 (derived MPI datatypes + MPI_Alltoallw,
 * no manual packing). P05 = one node, P06 = several nodes; that difference is
 * made by the launcher, not by this code.
 *
 * ---------------------------------------------------------------------------
 *  Why a 2D grid changes the structure
 * ---------------------------------------------------------------------------
 *  Slab (E01-E04): one axis is cut, every rank talks to every other rank,
 *  the collective runs on MPI_COMM_WORLD.
 *
 *  Pencil x->y: two axes are cut over a Pr x Pc grid. z is cut along the grid
 *  ROW index and does not move; y (source) and x (destination) are cut along
 *  the grid COLUMN index. So only the Pc ranks of one grid row exchange data,
 *  and the collective runs on a row sub-communicator of size Pc = sqrt(P).
 *  Pr independent all-to-alls run concurrently.
 *
 * ---------------------------------------------------------------------------
 *  Destination memory order
 * ---------------------------------------------------------------------------
 *  The global (z,y,x) index order is kept: x stays the fastest axis in both
 *  layouts. A later 1-D FFT along y would therefore run on STRIDED data.
 *  That is what 2DECOMP&FFT does ("ordinary ijk-ordered 3D arrays") and what
 *  heFFTe does with plan_options::use_reorder = false, so the M4 reference of
 *  P07/P08 can be configured to do the same amount of work.
 */
#ifndef EXP_PENCIL_H
#define EXP_PENCIL_H

#include <math.h>
#include <mpi.h>
#include <stddef.h>

#include "common.h"

/* ========================================================================= */
/*  Mapping of world ranks onto the grid                                     */
/* ========================================================================= */
/**
 * Decides whether a grid ROW is made of consecutive world ranks. That governs
 * whether the row exchange of P06 stays inside a node or crosses the network,
 * so it is a controlled variable of the experiment and never left to the MPI.
 *
 *   GRID_ROW_MAJOR  r = rank / Pc, c = rank % Pc
 *                   -> one row is Pc consecutive ranks: with block placement
 *                      the exchange is intra-node while Pc <= ranks per node
 *   GRID_COL_MAJOR  c = rank / Pr, r = rank % Pr
 *                   -> one row is strided across the whole world: with block
 *                      placement every row exchange crosses all nodes
 */
typedef enum {
    GRID_ROW_MAJOR = 0,
    GRID_COL_MAJOR
} GridMap;

/* ========================================================================= */
/*  Geometry                                                                 */
/* ========================================================================= */
/**
 * Ownership of rank (r, c) for the step x-pencil -> y-pencil:
 *
 *            source (x-pencil)              destination (y-pencil)
 *   z        block_range(Nz, Pr, r)         SAME - z never moves
 *   y        block_range(Ny, Pc, c)         whole axis
 *   x        whole axis                     block_range(Nx, Pc, c)
 *
 *   local    [nz_loc][ny_loc][Nx]           [nz_loc][Ny][nx_loc]
 */
typedef struct {
    int  P, Pr, Pc;        /* world size, grid rows, grid columns              */
    int  rank, r, c;       /* world rank and its grid coordinates              */
    long Nx, Ny, Nz;       /* global tensor                                    */
    long z0, nz_loc;       /* z-range, cut over Pr; same before and after      */
    long y0, ny_loc;       /* SOURCE: y-range, cut over Pc                     */
    long x0, nx_loc;       /* DESTINATION: x-range, cut over Pc                */
    MPI_Comm row;          /* the Pc ranks sharing r; rank in row == c         */
    GridMap  map;
} Pencil;

/* ========================================================================= */
/*  Exchange plan                                                            */
/* ========================================================================= */
/**
 * Wraps ExchangePlan from common.h and adds ownership of the RECEIVE types.
 * In the slab experiments the receive side was contiguous (MPI_DOUBLE with a
 * plain count), so common.h only tracks owns_sendtype. Here both sides are
 * derived types, so the extra flags live next to the reused plan rather than
 * inside it - that way common.h/common.c stay untouched.
 */
typedef struct {
    ExchangePlan ex;           /* counts, byte displacements, types, comm, P   */
    int         *owns_recvtype;/* 1 = created here, must be freed              */
} PencilPlan;

/* ------------------------------------------------------------------------- */

/**
 * Square grid Pr = Pc = sqrt(P). Returns 0 on success, 1 if P is not a perfect
 * square (the pencil family needs 1, 4, 9, 16, 25, ... ranks).
 */
static inline int pencil_grid_square(int P, int *Pr, int *Pc)
{
    if (P < 1) return 1;
    /* sqrt in double then correct by hand: for large P the rounding of
     * sqrt() must not decide whether 49 becomes 6 or 7. */
    int s = (int)(sqrt((double)P) + 0.5);
    while ((long)s * s > (long)P) s--;
    while ((long)(s + 1) * (s + 1) <= (long)P) s++;
    if ((long)s * s != (long)P) return 1;
    *Pr = *Pc = s;
    return 0;
}

/**
 * Fills every geometry field of `g` for ONE rank, without touching g->row.
 * Returns 0 on success, 1 if Pr*Pc != world_size or an axis is < 1.
 *
 * Header-only on purpose: P07/P08 (the M4 library reference) is C++ and must
 * decompose the tensor EXACTLY as P05/P06 does, otherwise the two methods
 * would not be measuring the same redistribution. Both call this.
 */
static inline int pencilxy_geometry(Pencil *g, int world_size, int rank,
                                    long Nx, long Ny, long Nz,
                                    int Pr, int Pc, GridMap map)
{
    if (Pr < 1 || Pc < 1 || (long)Pr * (long)Pc != (long)world_size) return 1;
    if (Nx < 1 || Ny < 1 || Nz < 1) return 1;

    g->P    = world_size;
    g->Pr   = Pr;
    g->Pc   = Pc;
    g->rank = rank;
    g->Nx   = Nx;
    g->Ny   = Ny;
    g->Nz   = Nz;
    g->map  = map;
    g->row  = MPI_COMM_NULL;

    if (map == GRID_ROW_MAJOR) { g->r = rank / Pc; g->c = rank % Pc; }
    else                       { g->c = rank / Pr; g->r = rank % Pr; }

    block_range(Nz, Pr, g->r, &g->z0, &g->nz_loc); /* z: cut over the rows    */
    block_range(Ny, Pc, g->c, &g->y0, &g->ny_loc); /* source y: over columns  */
    block_range(Nx, Pc, g->c, &g->x0, &g->nx_loc); /* dest   x: over columns  */
    return 0;
}

/**
 * pencilxy_geometry() for this rank, plus the row communicator.
 * On success pencilxy_free() must be called to release the communicator.
 */
int pencilxy_init(Pencil *g, MPI_Comm world, long Nx, long Ny, long Nz,
                  int Pr, int Pc, GridMap map);

/** Frees the row communicator (plan_destroy does NOT do this). */
void pencilxy_free(Pencil *g);

/** Local element counts: nz_loc*ny_loc*Nx and nz_loc*Ny*nx_loc. */
size_t pencilxy_src_elems(const Pencil *g);
size_t pencilxy_dst_elems(const Pencil *g);

/**
 * Builds the plan (datatypes, counts, byte offsets) on g->row.
 * Returns 0 = ok, 1 = a local buffer or byte displacement does not fit the int
 * offsets of MPI_Alltoallw (> 2 GiB); the plan is then empty and unusable.
 */
int pencilxy_plan_create(const Pencil *g, PencilPlan *plan);

/** Frees receive types, then the reused plan. Safe on an empty plan. */
void pencil_plan_destroy(PencilPlan *plan);

/** The exchange: a single MPI_Alltoallw on the row communicator. */
void pencil_exchange(const PencilPlan *plan, const elem_t *src, elem_t *dst);

#endif /* EXP_PENCIL_H */
