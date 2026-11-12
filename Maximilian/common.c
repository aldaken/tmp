/**
 * Definitions to some functions form common.h
 */

#include <mpi.h>
#include <common.h>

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