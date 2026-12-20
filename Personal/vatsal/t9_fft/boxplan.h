/* T9: transposes that Source/ does not offer as a case, built by the engine from custom boxes.
 *
 *   box_plan_create     a plan from any source and destination boxes (one per rank of base_comm)
 *   reverse_plan_create the reverse of an existing plan: its source and destination boxes swapped,
 *                       on the same exchange communicator (the pencil subcommunicators included)
 *   shm_plan_create     T8's shm method (Source/shm.c) between rank 0's whole tensor and any layout,
 *                       optionally in the shared window of another shm plan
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

/* rank 0 holds the whole tensor, every other rank nothing */
static int is_root_layout(const redistribution_box *b, int P, const long dims[3])
{
    if (!box_equal(b[0], (redistribution_box){0, dims[0], 0, dims[1], 0, dims[2]})) return 0;
    for (int r = 1; r < P; r++)
        if (box_count(b[r]) > 0) return 0;
    return 1;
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
    if (redist_any_rank_failed(base_comm, p == NULL || method == METHOD_LIBRARY || method == METHOD_SHM)) {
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

/* T8's shm method between rank 0's whole tensor and any layout: scatter (src is the root layout) or gather
 * (dst is; given, since at P = 1 both are), as Source's root cases. src and dst: the boxes of all ranks of
 * comm. Rank 0's
 * tensor must then be in the window (redistribution_plan_shared_buffer). With share == NULL the plan
 * makes its own window of rotation_sets tensors; otherwise it uses share's window, so that one buffer can
 * be the output of share and the input of this plan (or the reverse). Such a plan must be passed to
 * shm_plan_unshare before it is destroyed, and destroyed before share. Collective. NULL on error. */
static redistribution_plan *shm_plan_create(MPI_Comm comm, const long dims[3], const redistribution_box *src,
                                            const redistribution_box *dst, int scatter, int rotation_sets,
                                            const redistribution_plan *share)
{
    int P;
    MPI_Comm_size(comm, &P);
    if (redist_any_rank_failed(comm, !is_root_layout(scatter ? src : dst, P, dims))) return NULL;
    /* the box intersections are built for M3 (no staging buffers), then the plan becomes an shm plan */
    redistribution_plan *p = box_plan_create(comm, comm, METHOD_ALLTOALLW, dims, src, dst, 1);
    if (!p) return NULL;
    p->case_id = scatter ? CASE_ROOT_ZSLAB : CASE_ZSLAB_ROOT;   /* only the direction is read */
    p->method = METHOD_SHM;
    int failed;
    if (share) {
        failed = share->method != METHOD_SHM || share->shm_set_size != (size_t)dims[0] * dims[1] * dims[2];
        if (!failed) {
            p->shm_comm = share->shm_comm;
            p->shm_window = share->shm_window;
            p->shm_base = share->shm_base;
            p->shm_set_size = share->shm_set_size;
            p->rotation_sets = share->rotation_sets;
        }
    } else {
        p->rotation_sets = rotation_sets < 1 ? 1 : rotation_sets;
        failed = redist_build_shm_plan(p) != 0;
    }
    if (redist_any_rank_failed(comm, failed)) {
        if (share) {
            p->shm_comm = MPI_COMM_NULL;
            p->shm_window = MPI_WIN_NULL;
        }
        redistribution_plan_destroy(p);
        return NULL;
    }
    return p;
}

/* before destroying a plan made by shm_plan_create with share: the window is share's to free */
static void shm_plan_unshare(redistribution_plan *p)
{
    p->shm_comm = MPI_COMM_NULL;
    p->shm_window = MPI_WIN_NULL;
    p->shm_base = NULL;
}

/* The reverse of fwd. For an shm plan, share as in shm_plan_create (NULL: a window of its own). */
static redistribution_plan *reverse_plan_create(const redistribution_plan *fwd, int rotation_sets,
                                                const redistribution_plan *share)
{
    if (fwd->method == METHOD_SHM)
        return shm_plan_create(fwd->base_comm, fwd->dims, fwd->destination_boxes, fwd->source_boxes,
                               !redist_case_root_is_source(fwd->case_id), rotation_sets, share);
    return box_plan_create(fwd->base_comm, fwd->comm, fwd->method, fwd->dims,
                           fwd->destination_boxes, fwd->source_boxes, rotation_sets);
}

#endif
