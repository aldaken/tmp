/**
 * Definitions to some functions form common.h
 */

#include <mpi.h>
#include <string.h>

#include "common.h"

void plan_destroy(ExchangePlan *pl)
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
void slab_exchange(const ExchangePlan *pl, const double *src, double *dst)
{
    MPI_Alltoallw(src, pl->sendcounts, pl->sdispls, pl->sendtypes,
                  dst, pl->recvcounts, pl->rdispls, pl->recvtypes, pl->comm);
}

void *slab_alloc(size_t bytes)
{
    void *p = NULL;
    if (bytes == 0) bytes = SLAB_ALIGN;
    if (posix_memalign(&p, SLAB_ALIGN, bytes) != 0 || p == NULL) {
        fprintf(stderr, "[FEHLER] Speicher fuer %zu Byte nicht verfuegbar\n", bytes);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}

void *xmalloc(size_t n)
{
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "[FEHLER] malloc(%zu) fehlgeschlagen\n", n);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return p;
}