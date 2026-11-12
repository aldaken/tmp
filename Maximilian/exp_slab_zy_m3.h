/**
 * exp_slab_zy_m3.h - API of the core for E01/E02
 *
 * Slab z -> y, method M3: derived MPI datatypes + MPI_Alltoallw,
 * no manual packing. The same source file provides
 *   - the standalone program bin/exp_slab_zy_m3 (E01/E02), and
 *   - when compiled with -DEXP_AS_LIBRARY, the functions below for
 *     the test (test/), without its own main().
 */
#ifndef EXP_SLAB_ZY_M3_H
#define EXP_SLAB_ZY_M3_H

#include <mpi.h>
#include <stddef.h>

#include "common.h"

/** Alignment of all data buffers: one cache line (64 bytes). */
#define SLABZY_ALIGN 64

/** All arguments for exactly one MPI_Alltoallw call. */
typedef struct {
    MPI_Comm comm;
    int P;
    int *sendcounts;           /* pro Partner: Anzahl Elemente vom Typ sendtypes[q] */
    int *sdispls;              /* pro Partner: Offset im Sendepuffer in BYTE        */
    MPI_Datatype *sendtypes;   /* pro Partner: strided Muster (MPI_Type_vector)     */
    int *recvcounts;
    int *rdispls;              /* in BYTE */
    MPI_Datatype *recvtypes;
    int *owns_sendtype;        /* 1 = selbst erzeugt, muss freigegeben werden       */
} SlabZYPlan;

void *slabzy_alloc(size_t bytes);

/**
 * Builds the exchange plan (datatypes, counts, byte offsets).
 * Returns: 0 = ok, 1 = local buffer too large for the int byte offsets
 * of MPI_Alltoallw (> 2 GiB); the plan is then empty and unusable.
 */
int  slabzy_plan_create(const SlabZY *g, MPI_Comm comm, SlabZYPlan *plan);

/** Frees datatypes and arrays (also allowed for an empty plan). */
void slabzy_plan_destroy(SlabZYPlan *plan);

/** The exchange z-slab (src) -> y-slab (dst): a single MPI_Alltoallw. */
void slabzy_exchange(const SlabZYPlan *plan, const double *src, double *dst);

#endif /* EXP_SLAB_ZY_M3_H */
