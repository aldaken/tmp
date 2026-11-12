/**
 * exp_slab_zy_m3.c - core of S11/S12
 *
 *   Family      Slab (1D cut), grid 1 x P
 *   Transition  z-slabs -> x-slabs, all P ranks exchange with all others
 *   Method      M3 = derived MPI datatypes + MPI_Alltoallw
 *   S11 / S12 = whether it runs on one node or on several is decided
 *   only by how it is started (Makefile: mpirun/srun), not by this code.
 *
 * This file contains only
 *   (1) the communication (plan + exchange) and
 *   (2) the cache-line-aligned memory allocation.
 */

#include "exp_slab.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

size_t slabzx_src_elems(const Slab *g)
{
    return (size_t)g->nz_loc * (size_t)g->Ny * (size_t)g->Nx;
}


size_t slabzx_dst_elems(const Slab *g)
{
    return (size_t)g->Nz * (size_t)g->Ny * (size_t)g->ny_loc;
}

/**
 * For each partner q the following holds (nz_loc/z0 = own source,
 * nx_loc = own destination x-planes, x0_q/nx_q = x-range of q in the
 * destination, z0_q/nz_q = z-range of q in the source):
 *
 *  SEND to q:
 *    Type   = MPI_Type_vector( count    = nz_loc * Ny,
 *                              blocklen = nx_q,    contiguous piece
 *                              stride   = Nx * Ny,      distance between two z-planes
 *                              MPI_DOUBLE )
 *    Count  = 1
 *    Offset = x0_q * sizeof(double)    (in BYTES)
 *
 *  RECEIVE from q:
 *    Type   = MPI_DOUBLE
 *    Count  = nz_q * Ny * nx_loc            (the block from q is contiguous)
 *    Offset = z0_q * Ny * nx_loc * sizeof(double)
 */
int slabzx_plan_create(const Slab *g, MPI_Comm comm, ExchangePlan *pl)
{
    memset(pl, 0, sizeof *pl);
 
    /* MPI_Alltoallw takes byte offsets as int (MPI standard). Buffers > 2 GiB
     * are not addressable that way -> report it instead of producing garbage.
     * row_bytes covers the send offset x0_q*8 of an EMPTY rank, where
     * src_bytes is 0 but the offset is still computed. */
    const size_t src_bytes = slabzx_src_elems(g) * sizeof(double);
    const size_t dst_bytes = slabzx_dst_elems(g) * sizeof(double);
    const size_t row_bytes = (size_t)g->Nx * sizeof(double);
    if (src_bytes > (size_t)INT_MAX || dst_bytes > (size_t)INT_MAX ||
        row_bytes > (size_t)INT_MAX)
        return 1;
 
    const long nx_loc = g->ny_loc;   /* destination field of Slab: x-range */
    const int  P      = g->P;
 
    pl->comm          = comm;
    pl->P             = P;
    pl->sendcounts    = xmalloc((size_t)P * sizeof(int));
    pl->sdispls       = xmalloc((size_t)P * sizeof(int));
    pl->sendtypes     = xmalloc((size_t)P * sizeof(MPI_Datatype));
    pl->recvcounts    = xmalloc((size_t)P * sizeof(int));
    pl->rdispls       = xmalloc((size_t)P * sizeof(int));
    pl->recvtypes     = xmalloc((size_t)P * sizeof(MPI_Datatype));
    pl->owns_sendtype = calloc((size_t)P, sizeof(int));
    if (!pl->owns_sendtype) MPI_Abort(MPI_COMM_WORLD, 1);
 
    for (int q = 0; q < P; q++) {
        long x0_q, nx_q, z0_q, nz_q;
        block_range(g->Nx, P, q, &x0_q, &nx_q); /* x-range q owns in the DESTINATION */
        block_range(g->Nz, P, q, &z0_q, &nz_q); /* z-range q holds in the SOURCE     */
 
        /* ---- send to q ---- */
        if (g->nz_loc > 0 && nx_q > 0) {
            MPI_Type_vector((int)(g->nz_loc * g->Ny), /* count: all local (z,y) rows   */
                            (int)nx_q,                /* blocklen (elements)           */
                            (int)g->Nx,               /* stride (elements, not bytes)  */
                            MPI_DOUBLE, &pl->sendtypes[q]);
            MPI_Type_commit(&pl->sendtypes[q]);       /* usable only after commit      */
            pl->sendcounts[q]    = 1;
            pl->owns_sendtype[q] = 1;
        } else { /* nothing to send (empty rank or empty destination range) */
            pl->sendtypes[q]  = MPI_DOUBLE;
            pl->sendcounts[q] = 0;
        }
        pl->sdispls[q] = (int)(x0_q * (long)sizeof(double));
 
        /* ---- receive from q ---- */
        pl->recvtypes[q]  = MPI_DOUBLE;
        pl->recvcounts[q] = (int)(nz_q * g->Ny * nx_loc);
        pl->rdispls[q]    = (int)(z0_q * g->Ny * nx_loc * (long)sizeof(double));
    }
    return 0;
}
 
/* ========================================================================= */
/*  main(): only communication                                               */
/* ========================================================================= */
#ifndef EXP_AS_LIBRARY
 
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
 
    long nx = 128, ny = 128, nz = 128;
    int iters = 10;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shape") && i + 1 < argc &&
            sscanf(argv[++i], "%ldx%ldx%ld", &nx, &ny, &nz) == 3) continue;
        if (!strcmp(argv[i], "--iters") && i + 1 < argc) { iters = atoi(argv[++i]); continue; }
        if (rank == 0)
            fprintf(stderr, "usage: %s [--shape NXxNYxNZ] [--iters N]\n", argv[0]);
        MPI_Finalize();
        return 2;
    }
    if (nx < 1 || ny < 1 || nz < 1 || iters < 1) {
        if (rank == 0) fprintf(stderr, "invalid arguments (shape and iters must be >= 1)\n");
        MPI_Finalize();
        return 2;
    }
 
    Slab g;
    slabzy_init(&g, nx, ny, nz, P, rank);
 
    ExchangePlan plan;
    if (slabzx_plan_create(&g, MPI_COMM_WORLD, &plan) != 0) {
        fprintf(stderr, "[ERROR, rank %d] local buffer > 2 GiB (int offsets in "
                        "MPI_Alltoallw): use more processes or a smaller tensor\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
 
    const size_t src_bytes = slabzx_src_elems(&g) * sizeof(double);
    const size_t dst_bytes = slabzx_dst_elems(&g) * sizeof(double);
    double *src = slab_alloc(src_bytes);
    double *dst = slab_alloc(dst_bytes);
    /* Touch the pages once (first touch): page faults do not belong in the exchange. */
    memset(src, 0, src_bytes);
    memset(dst, 0, dst_bytes);
 
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
        printf("exp_slab_zx_m3: slab z->x, M3 Alltoallw | P=%d | %ldx%ldx%ld | %d exchanges\n",
               P, nx, ny, nz, iters);
 
    for (int i = 0; i < iters; i++) slab_exchange(&plan, src, dst);
 
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("exp_slab_zx_m3: done\n");
 
    plan_destroy(&plan);
    free(src);
    free(dst);
    MPI_Finalize();
    return 0;
}
 
#endif /* EXP_AS_LIBRARY */
