/**
 * exp_p05_06.c - core of P05/P06
 *
 *   family   Pencil (2D cut), process grid sqrt(P) x sqrt(P)
 *   step     x-pencils -> y-pencils, partners are the ranks of one grid row
 *   method   M3 = derived MPI datatypes + MPI_Alltoallw, NO manual packing
 *   P05 / P06 = the same program; one node or several is decided by the
 *   launcher (Makefile: mpirun/srun), not by this code.
 *
 * This file contains only the communication (plan + exchange) and the geometry
 * it needs. Allocation, plan teardown and the Alltoallw call are shared with
 * the slab experiments (common.c). Reference data, verification, timing and
 * output belong in test/.
 *
 * ---------------------------------------------------------------------------
 *  Memory layout (row-major, C convention)
 * ---------------------------------------------------------------------------
 *  source (x-pencil, local [nz_loc][Ny_loc][Nx]):
 *      src[ ((z - z0) * ny_loc + (y - y0)) * Nx + x ]
 *
 *  destination (y-pencil), PENCIL_ORDER_KEEP, local [nz_loc][Ny][nx_loc]:
 *      dst[ ((z - z0) * Ny + y) * nx_loc + (x - x0) ]
 *
 *  destination (y-pencil), PENCIL_ORDER_TRANSPOSE, local [nz_loc][nx_loc][Ny]:
 *      dst[ ((z - z0) * nx_loc + (x - x0)) * Ny + y ]
 *
 * ---------------------------------------------------------------------------
 *  What rank (r,c) sends to rank (r,c')
 * ---------------------------------------------------------------------------
 *  "What I hold" intersected with "what it needs":
 *      z in Z_r (all of my z)   y in Y_c (all of my y)   x in X_c'
 *  Shape (nz_loc, ny_loc, nx_q). Note that y is my FULL local extent, which is
 *  why the send type below uses ny_loc and not a per-partner y count.
 *
 * ---------------------------------------------------------------------------
 *  Worked example to check the datatypes by hand
 * ---------------------------------------------------------------------------
 *  Nx = Ny = Nz = 4, grid 2 x 2, rank (0,0):
 *  nz_loc = ny_loc = nx_loc = 2, z0 = y0 = x0 = 0. Source is [2][2][4].
 *
 *  SEND to (0,1)  (its x-range is {2,3}, so nx_q = 2, x0_q = 2):
 *      the right half of each of the 4 local (z,y) rows; rows are Nx = 4
 *      apart, also across the z-plane boundary, because a z-plane is ny_loc
 *      whole rows -> vector(count 4, blocklen 2, stride 4), offset 2*8 = 16 B.
 *
 *  RECEIVE from (0,1)  (its y-range is {2,3}, so ny_q = 2, y0_q = 2):
 *    KEEP, destination [2][4][2]:
 *      per z-plane the block is ny_q * nx_loc = 4 CONTIGUOUS doubles (Y_q is a
 *      contiguous y-range and I own all nx_loc columns); planes are
 *      Ny * nx_loc = 8 apart -> vector(2, 4, 8), offset y0_q*nx_loc*8 = 32 B.
 *    TRANSPOSE, destination [2][2][4]:
 *      the incoming stream is ordered (z, y, x) with x innermost, but x is now
 *      the MIDDLE axis of the destination, so consecutive elements land Ny = 4
 *      apart. That cannot be a 2-level vector; see the three-level type below.
 *      Target addresses: {2,6,3,7} for z=0 and {10,14,11,15} for z=1.
 *
 * ---------------------------------------------------------------------------
 *  Why the transpose sits on the RECEIVE side
 * ---------------------------------------------------------------------------
 *  heFFTe applies its reorder "during the unpacking stage of an MPI
 *  communication" (plan_options::use_reorder). Putting it on the receive side
 *  therefore measures the same work at the same place, with the datatype
 *  engine standing in for heFFTe's transpose_packer. The send side stays a
 *  plain 2-level vector in both modes, so the two modes differ in exactly one
 *  thing - which is what makes them comparable.
 */
#include "exp_pencil.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*  Grid                                                                     */
int pencil_grid_square(int P, int *Pr, int *Pc)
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

/* ========================================================================= */
/*  Geometry                                                                 */
/* ========================================================================= */

int pencilxy_init(Pencil *g, MPI_Comm world, long Nx, long Ny, long Nz,
                  int Pr, int Pc, PencilOrder order, GridMap map)
{
    int world_size = 0, rank = 0;
    MPI_Comm_size(world, &world_size);
    MPI_Comm_rank(world, &rank);

    if (Pr < 1 || Pc < 1 || (long)Pr * (long)Pc != (long)world_size) return 1;
    if (Nx < 1 || Ny < 1 || Nz < 1) return 1;

    memset(g, 0, sizeof *g);
    g->row  = MPI_COMM_NULL; /* memset(0) is not MPI_COMM_NULL on every MPI */
    g->P    = world_size;
    g->Pr   = Pr;
    g->Pc   = Pc;
    g->rank = rank;
    g->Nx   = Nx;
    g->Ny   = Ny;
    g->Nz   = Nz;
    g->order = order;
    g->map   = map;

    if (map == GRID_ROW_MAJOR) { g->r = rank / Pc; g->c = rank % Pc; }
    else                       { g->c = rank / Pr; g->r = rank % Pr; }

    block_range(Nz, Pr, g->r, &g->z0, &g->nz_loc); /* z: cut over the rows    */
    block_range(Ny, Pc, g->c, &g->y0, &g->ny_loc); /* source y: over columns  */
    block_range(Nx, Pc, g->c, &g->x0, &g->nx_loc); /* dest   x: over columns  */

    /* One communicator per grid row. key = c, so the rank inside `row` equals
     * the column index - the plan loop below relies on partner index == column.
     * MPI_Comm_split, not MPI_Cart_create with reorder=1: a renumbering by the
     * MPI would make the placement of P06 unreproducible. */
    MPI_Comm_split(world, g->r, g->c, &g->row);
    return 0;
}

void pencilxy_free(Pencil *g)
{
    if (g->row != MPI_COMM_NULL) MPI_Comm_free(&g->row);
}

size_t pencilxy_src_elems(const Pencil *g)
{
    return (size_t)g->nz_loc * (size_t)g->ny_loc * (size_t)g->Nx;
}

size_t pencilxy_dst_elems(const Pencil *g)
{
    /* Same count for both orders, only the index arithmetic differs. */
    return (size_t)g->nz_loc * (size_t)g->Ny * (size_t)g->nx_loc;
}

/* ========================================================================= */
/*  Exchange plan                                                            */
/* ========================================================================= */

/**
 * For every partner q (a column index of my own grid row), with
 * x0_q/nx_q = x-range q owns in the DESTINATION and
 * y0_q/ny_q = y-range q owns in the SOURCE:
 *
 *  SEND to q (identical in both orders - the source layout does not change):
 *    type   = vector( count    = nz_loc * ny_loc,  one piece per local (z,y)
 *                     blocklen = nx_q,             q's part of a row
 *                     stride   = Nx )              distance of two rows
 *    count  = 1
 *    offset = x0_q * sizeof(double)
 *
 *  RECEIVE from q, PENCIL_ORDER_KEEP:
 *    type   = vector( count    = nz_loc,
 *                     blocklen = ny_q * nx_loc,    contiguous per z-plane
 *                     stride   = Ny * nx_loc )
 *    count  = 1
 *    offset = y0_q * nx_loc * sizeof(double)
 *
 *  RECEIVE from q, PENCIL_ORDER_TRANSPOSE (three levels, innermost first):
 *    col    = vector ( nx_loc, 1, Ny )                 x: nx_loc apart by Ny
 *    plane  = hvector( ny_q,   1, 1 * sizeof(double) ) y: one double apart
 *    type   = hvector( nz_loc, 1, nx_loc*Ny*sizeof(double) )
 *    count  = 1
 *    offset = y0_q * sizeof(double)
 *
 *    hvector (byte stride) is required for the outer two levels: their stride
 *    is SMALLER than the extent of the type they repeat, which MPI_Type_vector
 *    cannot express because its stride counts whole extents.
 *
 *  Type signature: sender (r,c') emits nz_loc * ny_c' * nx_c doubles, receiver
 *  (r,c) expects nz_loc * ny_c' * nx_c, and both walk them as (z, y, x) with x
 *  innermost. nz_loc is shared by the whole row, which is why it is not
 *  indexed by q.
 */
int pencilxy_plan_create(const Pencil *g, PencilPlan *pp)
{
    memset(pp, 0, sizeof *pp);
    ExchangePlan *pl = &pp->ex;

    /* MPI_Alltoallw takes byte offsets as int, so neither a buffer nor any
     * displacement may reach 2 GiB. The displacement bounds are checked
     * separately because they are still computed on an empty rank, where the
     * buffer sizes are 0. */
    const size_t src_bytes = pencilxy_src_elems(g) * sizeof(double);
    const size_t dst_bytes = pencilxy_dst_elems(g) * sizeof(double);
    const size_t sdisp_max = (size_t)g->Nx * sizeof(double);
    const size_t rdisp_max = (g->order == PENCIL_ORDER_TRANSPOSE)
                           ? (size_t)g->Ny * sizeof(double)
                           : (size_t)g->Ny * (size_t)g->nx_loc * sizeof(double);
    if (src_bytes > (size_t)INT_MAX || dst_bytes > (size_t)INT_MAX ||
        sdisp_max > (size_t)INT_MAX || rdisp_max > (size_t)INT_MAX)
        return 1;

    const int Pc = g->Pc;
    pl->comm          = g->row;   /* NOT MPI_COMM_WORLD: only the grid row    */
    pl->P             = Pc;       /* therefore sqrt(P) entries, not P         */
    pl->sendcounts    = xmalloc((size_t)Pc * sizeof(int));
    pl->sdispls       = xmalloc((size_t)Pc * sizeof(int));
    pl->sendtypes     = xmalloc((size_t)Pc * sizeof(MPI_Datatype));
    pl->recvcounts    = xmalloc((size_t)Pc * sizeof(int));
    pl->rdispls       = xmalloc((size_t)Pc * sizeof(int));
    pl->recvtypes     = xmalloc((size_t)Pc * sizeof(MPI_Datatype));
    pl->owns_sendtype = calloc((size_t)Pc, sizeof(int));
    pp->owns_recvtype = calloc((size_t)Pc, sizeof(int));
    if (!pl->owns_sendtype || !pp->owns_recvtype) MPI_Abort(MPI_COMM_WORLD, 1);

    for (int q = 0; q < Pc; q++) {
        long x0_q, nx_q, y0_q, ny_q;
        block_range(g->Nx, Pc, q, &x0_q, &nx_q); /* q's x-range in the DEST   */
        block_range(g->Ny, Pc, q, &y0_q, &ny_q); /* q's y-range in the SOURCE */

        /* ---- send to q ---- */
        if (g->nz_loc > 0 && g->ny_loc > 0 && nx_q > 0) {
            MPI_Type_vector((int)(g->nz_loc * g->ny_loc), /* count            */
                            (int)nx_q,                    /* blocklen (elems) */
                            (int)g->Nx,                   /* stride (elems)   */
                            MPI_DOUBLE, &pl->sendtypes[q]);
            MPI_Type_commit(&pl->sendtypes[q]);
            pl->sendcounts[q]    = 1;
            pl->owns_sendtype[q] = 1;
        } else { /* empty source or empty destination range */
            pl->sendtypes[q]  = MPI_DOUBLE;
            pl->sendcounts[q] = 0;
        }
        pl->sdispls[q] = (int)(x0_q * (long)sizeof(double));

        /* ---- receive from q ---- */
        if (g->nz_loc > 0 && ny_q > 0 && g->nx_loc > 0) {
            if (g->order == PENCIL_ORDER_KEEP) {
                MPI_Type_vector((int)g->nz_loc,
                                (int)(ny_q * g->nx_loc),
                                (int)(g->Ny * g->nx_loc),
                                MPI_DOUBLE, &pl->recvtypes[q]);
            } else {
                MPI_Datatype col = MPI_DATATYPE_NULL, plane = MPI_DATATYPE_NULL;
                /* x within one (z,y): nx_loc elements, Ny apart */
                MPI_Type_vector((int)g->nx_loc, 1, (int)g->Ny, MPI_DOUBLE, &col);
                /* y: ny_q copies of that, one double apart */
                MPI_Type_create_hvector((int)ny_q, 1,
                                        (MPI_Aint)sizeof(double), col, &plane);
                MPI_Type_free(&col);
                /* z: nz_loc copies of a plane, nx_loc*Ny doubles apart */
                MPI_Type_create_hvector((int)g->nz_loc, 1,
                                        (MPI_Aint)((size_t)g->nx_loc *
                                                   (size_t)g->Ny * sizeof(double)),
                                        plane, &pl->recvtypes[q]);
                MPI_Type_free(&plane);
            }
            MPI_Type_commit(&pl->recvtypes[q]);
            pl->recvcounts[q]    = 1;
            pp->owns_recvtype[q] = 1;
        } else { /* nothing arrives from q */
            pl->recvtypes[q]  = MPI_DOUBLE;
            pl->recvcounts[q] = 0;
        }
        pl->rdispls[q] = (g->order == PENCIL_ORDER_TRANSPOSE)
                       ? (int)(y0_q * (long)sizeof(double))
                       : (int)(y0_q * g->nx_loc * (long)sizeof(double));
    }
    return 0;
}

void pencil_plan_destroy(PencilPlan *pp)
{
    /* Receive types first: plan_destroy() frees the arrays and clears ex. */
    if (pp->owns_recvtype) {
        for (int q = 0; q < pp->ex.P; q++)
            if (pp->owns_recvtype[q]) MPI_Type_free(&pp->ex.recvtypes[q]);
        free(pp->owns_recvtype);
        pp->owns_recvtype = NULL;
    }
    plan_destroy(&pp->ex);
}

void pencil_exchange(const PencilPlan *pp, const double *src, double *dst)
{
    slab_exchange(&pp->ex, src, dst); /* one MPI_Alltoallw on the row comm */
}

/* ========================================================================= */
/*  Stand-alone program (P05/P06): setup + exchange only                     */
/* ========================================================================= */
#ifndef EXP_AS_LIBRARY

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    long nx = 128, ny = 128, nz = 128;
    int  iters = 10;
    PencilOrder order = PENCIL_ORDER_TRANSPOSE; /* heFFTe use_reorder = true  */
    GridMap     map   = GRID_ROW_MAJOR;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shape") && i + 1 < argc &&
            sscanf(argv[++i], "%ldx%ldx%ld", &nx, &ny, &nz) == 3) continue;
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) {
            iters = atoi(argv[++i]); continue;
        }
        if (!strcmp(argv[i], "--order") && i + 1 < argc) {
            const char *v = argv[++i];
            if      (!strcmp(v, "keep"))      order = PENCIL_ORDER_KEEP;
            else if (!strcmp(v, "transpose")) order = PENCIL_ORDER_TRANSPOSE;
            else { if (!rank) fprintf(stderr, "--order keep|transpose\n");
                   MPI_Finalize(); return 2; }
            continue;
        }
        if (!strcmp(argv[i], "--grid-map") && i + 1 < argc) {
            const char *v = argv[++i];
            if      (!strcmp(v, "row")) map = GRID_ROW_MAJOR;
            else if (!strcmp(v, "col")) map = GRID_COL_MAJOR;
            else { if (!rank) fprintf(stderr, "--grid-map row|col\n");
                   MPI_Finalize(); return 2; }
            continue;
        }
        if (rank == 0)
            fprintf(stderr, "usage: %s [--shape NXxNYxNZ] [--iters N] "
                            "[--order keep|transpose] [--grid-map row|col]\n", argv[0]);
        MPI_Finalize();
        return 2;
    }
    if (nx < 1 || ny < 1 || nz < 1 || iters < 1) {
        if (rank == 0) fprintf(stderr, "invalid arguments (shape and iters must be >= 1)\n");
        MPI_Finalize();
        return 2;
    }

    int Pr, Pc;
    if (pencil_grid_square(P, &Pr, &Pc) != 0) {
        if (rank == 0)
            printf("[skip] P=%d is not a perfect square (pencil needs 1, 4, 9, 16, ...)\n", P);
        MPI_Finalize();
        return 0;
    }

    Pencil g;
    if (pencilxy_init(&g, MPI_COMM_WORLD, nx, ny, nz, Pr, Pc, order, map) != 0) {
        if (rank == 0) fprintf(stderr, "[ERROR] pencilxy_init failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    PencilPlan plan;
    if (pencilxy_plan_create(&g, &plan) != 0) {
        fprintf(stderr, "[ERROR, rank %d] local buffer > 2 GiB (int offsets in "
                        "MPI_Alltoallw): use more processes or a smaller tensor\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const size_t src_bytes = pencilxy_src_elems(&g) * sizeof(double);
    const size_t dst_bytes = pencilxy_dst_elems(&g) * sizeof(double);
    double *src = slab_alloc(src_bytes);
    double *dst = slab_alloc(dst_bytes);
    /* Touch the pages once (first touch): page faults do not belong in the exchange. */
    memset(src, 0, src_bytes);
    memset(dst, 0, dst_bytes);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
        printf("exp_p05_06: pencil x->y, M3 Alltoallw | P=%d, grid %dx%d | %ldx%ldx%ld"
               " | order=%s grid-map=%s | %d exchanges\n",
               P, Pr, Pc, nx, ny, nz,
               order == PENCIL_ORDER_KEEP ? "keep" : "transpose",
               map == GRID_ROW_MAJOR ? "row" : "col", iters);

    for (int i = 0; i < iters; i++) pencil_exchange(&plan, src, dst);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("exp_p05_06: done\n");

    pencil_plan_destroy(&plan);
    pencilxy_free(&g);
    free(src);
    free(dst);
    MPI_Finalize();
    return 0;
}

#endif /* EXP_AS_LIBRARY */
