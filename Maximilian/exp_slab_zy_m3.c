/**
 * exp_slab_zy_m3.c - core of E01/E02
 *
 *   Family      Slab (1D cut), grid 1 x P
 *   Transition  z-slabs -> y-slabs, all P ranks exchange with all others
 *   Method      M3 = derived MPI datatypes + MPI_Alltoallw
 *   E01 / E02 = whether it runs on one node or on several is decided
 *   only by how it is started (Makefile: mpirun/srun), not by this code.
 *
 * This file contains only
 *   (1) the communication (plan + exchange) and
 *   (2) the cache-line-aligned memory allocation.
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L /* posix_memalign */
#endif

#include "exp_slab_zy_m3.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * 64-byte alignment: buffers start at a cache-line boundary. This means no
 * accesses straddle a cache line at the start of a buffer, and the copy
 * loops inside MPI (datatype engine, shared-memory transport) can work
 * at full vector width. For empty ranks (0 bytes) a valid pointer is
 * still returned.
 */
void *slabzy_alloc(size_t bytes)
{
    void *p = NULL;
    if (bytes == 0) bytes = SLABZY_ALIGN;
    if (posix_memalign(&p, SLABZY_ALIGN, bytes) != 0 || p == NULL) {
        fprintf(stderr, "[FEHLER] Speicher fuer %zu Byte nicht verfuegbar\n", bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "[FEHLER] malloc(%zu) fehlgeschlagen\n", n);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

/**
 * For each partner q the following holds (nz_loc/z0 = own source,
 * ny_loc = own destination y-planes, y0_q/ny_q = y-range of q in the
 * destination, z0_q/nz_q = z-range of q in the source):
 *
 *  SEND to q:
 *    Type   = MPI_Type_vector( count    = nz_loc,
 *                              blocklen = ny_q * Nx,    contiguous piece
 *                              stride   = Ny * Nx,      distance between two z-planes
 *                              MPI_DOUBLE )
 *    Count  = 1
 *    Offset = y0_q * Nx * sizeof(double)    (in BYTES)
 *
 *  RECEIVE from q:
 *    Type   = MPI_DOUBLE
 *    Count  = nz_q * ny_loc * Nx            (the block from q is contiguous)
 *    Offset = z0_q * ny_loc * Nx * sizeof(double)
 */
int slabzy_plan_create(const SlabZY *g, MPI_Comm comm, SlabZYPlan *pl)
{
    memset(pl, 0, sizeof *pl);

    /* MPI_Alltoallw takes byte offsets as int (MPI standard). Buffers > 2 GiB
     * therefore cannot be addressed -> report it clearly instead of producing
     * wrong data. */
    const size_t src_bytes   = slabzy_src_elems(g) * sizeof(double);
    const size_t dst_bytes   = slabzy_dst_elems(g) * sizeof(double);
    const size_t plane_bytes = (size_t)g->Ny * (size_t)g->Nx * sizeof(double);
    if (src_bytes > (size_t)INT_MAX || dst_bytes > (size_t)INT_MAX ||
        plane_bytes > (size_t)INT_MAX)
        return 1;

    const int P = g->P;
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
        long y0_q, ny_q, z0_q, nz_q;
        block_range(g->Ny, P, q, &y0_q, &ny_q); /* y-Bereich, den q im ZIEL besitzt   */
        block_range(g->Nz, P, q, &z0_q, &nz_q); /* z-Bereich, den q in der QUELLE hat */

        if (g->nz_loc > 0 && ny_q > 0) {
            MPI_Type_vector((int)g->nz_loc,        /* count                          */
                            (int)(ny_q * g->Nx),   /* blocklen (Elemente)            */
                            (int)(g->Ny * g->Nx),  /* stride (Elemente, nicht Byte)  */
                            MPI_DOUBLE, &pl->sendtypes[q]);
            MPI_Type_commit(&pl->sendtypes[q]);    /* erst danach benutzbar          */
            pl->sendcounts[q]    = 1;
            pl->owns_sendtype[q] = 1;
        } else { /* nichts zu senden (leerer Rang oder leerer Zielbereich) */
            pl->sendtypes[q]  = MPI_DOUBLE;
            pl->sendcounts[q] = 0;
        }
        pl->sdispls[q] = (int)(y0_q * g->Nx * (long)sizeof(double));

        pl->recvtypes[q]  = MPI_DOUBLE;
        pl->recvcounts[q] = (int)(nz_q * g->ny_loc * g->Nx);
        pl->rdispls[q]    = (int)(z0_q * g->ny_loc * g->Nx * (long)sizeof(double));
    }
    return 0;
}

void slabzy_plan_destroy(SlabZYPlan *pl)
{
    if (pl->owns_sendtype)
        for (int q = 0; q < pl->P; q++)
            if (pl->owns_sendtype[q]) MPI_Type_free(&pl->sendtypes[q]);
    free(pl->sendcounts);
    free(pl->sdispls);
    free(pl->sendtypes);
    free(pl->recvcounts);
    free(pl->rdispls);
    free(pl->recvtypes);
    free(pl->owns_sendtype);
    memset(pl, 0, sizeof *pl);
}

/** The actual exchange: a single collective call, no manual packing. */
void slabzy_exchange(const SlabZYPlan *pl, const double *src, double *dst)
{
    MPI_Alltoallw(src, pl->sendcounts, pl->sdispls, pl->sendtypes,
                  dst, pl->recvcounts, pl->rdispls, pl->recvtypes, pl->comm);
}

/** main(): only setup and exchange **/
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
            fprintf(stderr, "Aufruf: %s [--shape NXxNYxNZ] [--iters N]\n", argv[0]);
        MPI_Finalize();
        return 2;
    }
    if (nx < 1 || ny < 1 || nz < 1 || iters < 1) {
        if (rank == 0) fprintf(stderr, "Ungueltige Argumente (Form und iters muessen >= 1 sein)\n");
        MPI_Finalize();
        return 2;
    }

    SlabZY g;
    slabzy_init(&g, nx, ny, nz, P, rank);

    SlabZYPlan plan;
    if (slabzy_plan_create(&g, MPI_COMM_WORLD, &plan) != 0) {
        fprintf(stderr, "[FEHLER, Rank %d] lokaler Puffer > 2 GiB (int-Offsets in "
                        "MPI_Alltoallw): mehr Prozesse oder kleinerer Tensor\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const size_t src_bytes = slabzy_src_elems(&g) * sizeof(double);
    const size_t dst_bytes = slabzy_dst_elems(&g) * sizeof(double);
    double *src = slabzy_alloc(src_bytes);
    double *dst = slabzy_alloc(dst_bytes);
    /* Seiten einmal beruehren (First Touch): Seitenfehler gehoeren nicht in den Austausch. */
    memset(src, 0, src_bytes);
    memset(dst, 0, dst_bytes);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
        printf("exp_slab_zy_m3: Slab z->y, M3 Alltoallw | P=%d | %ldx%ldx%ld | %d Austausche\n",
               P, nx, ny, nz, iters);

    for (int i = 0; i < iters; i++) slabzy_exchange(&plan, src, dst);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) printf("exp_slab_zy_m3: fertig\n");

    slabzy_plan_destroy(&plan);
    free(src);
    free(dst);
    MPI_Finalize();
    return 0;
}

#endif /* EXP_AS_LIBRARY */
