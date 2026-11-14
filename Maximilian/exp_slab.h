/**
 * exp_slab_zy_m3.h - API of the core for S05/S06
 *
 * Slab z -> y, method M3: derived MPI datatypes + MPI_Alltoallw,
 * no manual packing. The same source file provides
 *   - the standalone program bin/exp_slab_zy_m3 (S05/S06), and
 *   - when compiled with -DEXP_AS_LIBRARY, the functions below for
 *     the test (test/), without its own main().
 */
#ifndef EXP_SLAB_ZY_M3_H
#define EXP_SLAB_ZY_M3_H

#include <mpi.h>
#include <stddef.h>

#include "common.h"

size_t slabzy_src_elems(const Slab *g);
size_t slabzy_dst_elems(const Slab *g);

/**
 * Builds the exchange plan (datatypes, counts, byte offsets).
 * Returns: 0 = ok, 1 = local buffer too large for the int byte offsets
 * of MPI_Alltoallw (> 2 GiB); the plan is then empty and unusable.
 */
int  slabzy_plan_create(const Slab *g, MPI_Comm comm, ExchangePlan *plan);

size_t slabzx_src_elems(const Slab *g);
size_t slabzx_dst_elems(const Slab *g);

int  slabzx_plan_create(const Slab *g, MPI_Comm comm, ExchangePlan *plan);

#endif /* EXP_SLAB_ZY_M3_H */
