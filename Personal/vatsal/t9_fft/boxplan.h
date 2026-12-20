/* T9: transposes that Source/ does not offer as a case, built by the engine from custom boxes.
 *
 *   box_plan_create     a plan from any source and destination boxes (one per rank of base_comm)
 *   reverse_plan_create the reverse of an existing plan: its source and destination boxes swapped,
 *                       on the same exchange communicator (the pencil subcommunicators included)
 *
 * The engine (redist_build_exchange_plan) then does the packing, the MPI calls and the unpacking
 * exactly as for its own cases. Modelled on shared_plan_create in
 * Personal/saksham/t12_replication/replication.h. The new plan never owns its communicator: destroy it
 * before the plan whose communicator it borrows.
 */
#ifndef T9_BOXPLAN_H
#define T9_BOXPLAN_H

#include <stdlib.h>
#include <string.h>

#include "../../../Source/redist_internal.h"

static int box_equal(redistribution_box a, redistribution_box b)
{
    return a.x0 == b.x0 && a.x1 == b.x1 && a.y0 == b.y0 && a.y1 == b.y1 && a.z0 == b.z0 &&
           a.z1 == b.z1;
}

static long box_count(redistribution_box b)
{
    if (b.x1 <= b.x0 || b.y1 <= b.y0 || b.z1 <= b.z0) return 0;
    return (b.x1 - b.x0) * (b.y1 - b.y0) * (b.z1 - b.z0);
}

/* src and dst hold the boxes of all ranks of base_comm, indexed by their rank there. exchange_comm is
 * base_comm or a subcommunicator of it that contains every partner of this rank. method is taken from
 * an existing plan (M1-M3 only). Collective over base_comm. NULL on error. */
static redistribution_plan *box_plan_create(MPI_Comm base_comm, MPI_Comm exchange_comm,
                                            redist_method method, const long dims[3],
                                            const redistribution_box *src,
                                            const redistribution_box *dst, int rotation_sets)
{
    redistribution_plan *p = calloc(1, sizeof(*p));
    if (redist_any_rank_failed(base_comm, p == NULL || method == METHOD_LIBRARY)) {
        free(p);
        return NULL;
    }
    p->shm_comm = MPI_COMM_NULL;   /* T8 fields, freed by redist_free_exchange_plan; not 0 in Open MPI */
    p->shm_window = MPI_WIN_NULL;
    p->base_comm = base_comm;
    p->comm = exchange_comm;   /* owns_comm stays false */
    MPI_Comm_rank(base_comm, &p->rank);
    MPI_Comm_size(base_comm, &p->size);
    MPI_Comm_rank(exchange_comm, &p->comm_rank);
    MPI_Comm_size(exchange_comm, &p->comm_size);
    memcpy(p->dims, dims, sizeof p->dims);
    p->case_id = CASE_SLAB_ZY;   /* only read by M4, which is not allowed here */
    p->method = method;
    p->grid[0] = p->grid[1] = p->grid[2] = 1;
    p->pgrid[0] = 1;
    p->pgrid[1] = p->size;
    p->rotation_sets = method == METHOD_ALLTOALLW || rotation_sets < 1 ? 1 : rotation_sets;
    p->source_boxes = malloc((size_t)p->size * sizeof(*p->source_boxes));
    p->destination_boxes = malloc((size_t)p->size * sizeof(*p->destination_boxes));
    if (redist_any_rank_failed(base_comm, !p->source_boxes || !p->destination_boxes)) {
        redistribution_plan_destroy(p);
        return NULL;
    }
    memcpy(p->source_boxes, src, (size_t)p->size * sizeof(*src));
    memcpy(p->destination_boxes, dst, (size_t)p->size * sizeof(*dst));
    if (redist_build_exchange_plan(p) != 0) {
        redistribution_plan_destroy(p);
        return NULL;
    }
    return p;
}

static redistribution_plan *reverse_plan_create(const redistribution_plan *fwd, int rotation_sets)
{
    return box_plan_create(fwd->base_comm, fwd->comm, fwd->method, fwd->dims,
                           fwd->destination_boxes, fwd->source_boxes, rotation_sets);
}

#endif
