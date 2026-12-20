/* T8: the shared-memory method ("shm") for the root cases.
 *
 * Rank 0's whole tensor lives in an MPI-3 shared-memory window (MPI_Win_allocate_shared), so every
 * rank of the node can read or write it directly:
 *   root_*  (scatter): every rank copies its own box out of rank 0's tensor, all at the same time;
 *   *_root  (gather):  every rank copies its own box into rank 0's tensor.
 * M1-M3 are limited by how fast rank 0 alone can copy; here all ranks copy in parallel. Possible only
 * when all ranks share one node's memory.
 *
 * Window layout on rank 0: SHM_HEADER bytes (the offset of the set used in the current run), then
 * rotation_sets whole tensors (buffer rotation, as the inputs of the other methods). The benchmark
 * gets rank 0's tensors from redistribution_plan_shared_buffer() and passes one of them as input
 * (scatter) or output (gather); rank 0 tells the others which one through the header.
 *
 * Synchronisation (unified memory model): the window stays in a passive-target epoch (lock_all) for
 * its whole life; MPI_Win_sync + MPI_Barrier make rank 0's data (and header) visible before the copy
 * and every rank's copy complete before the call returns. */
#include "redist_internal.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define SHM_HEADER 64   /* bytes; keeps the tensors 64-byte aligned */

static volatile long *shm_header(const redistribution_plan *plan)
{
    return (volatile long *)((char *)plan->shm_base - SHM_HEADER);
}

int redist_build_shm_plan(redistribution_plan *plan)
{
    MPI_Comm_split_type(plan->comm, MPI_COMM_TYPE_SHARED, plan->comm_rank, MPI_INFO_NULL,
                        &plan->shm_comm);
    int shm_size = 0;
    MPI_Comm_size(plan->shm_comm, &shm_size);
    if (redist_any_rank_failed(plan->base_comm, shm_size != plan->comm_size)) {
        if (plan->rank == 0)
            fprintf(stderr, "shm: all ranks must be on one node (%d of %d share rank 0's memory)\n",
                    shm_size, plan->comm_size);
        return -1;
    }

    plan->shm_set_size = (size_t)plan->dims[0] * (size_t)plan->dims[1] * (size_t)plan->dims[2];
    MPI_Aint bytes = plan->comm_rank == 0
        ? (MPI_Aint)SHM_HEADER +
          (MPI_Aint)plan->rotation_sets * (MPI_Aint)plan->shm_set_size * (MPI_Aint)sizeof(elem_t)
        : 0;
    void *mine = NULL;
    MPI_Win_allocate_shared(bytes, 1, MPI_INFO_NULL, plan->shm_comm, &mine, &plan->shm_window);
    MPI_Win_lock_all(MPI_MODE_NOCHECK, plan->shm_window);

    MPI_Aint root_bytes = 0;
    int root_unit = 0;
    char *root = NULL;
    MPI_Win_shared_query(plan->shm_window, 0, &root_bytes, &root_unit, &root);
    if (redist_any_rank_failed(plan->base_comm, root == NULL || root_bytes < bytes)) return -1;
    plan->shm_base = (elem_t *)(root + SHM_HEADER);

    if (plan->comm_rank == 0) *shm_header(plan) = 0;
    MPI_Win_sync(plan->shm_window);
    MPI_Barrier(plan->shm_comm);
    return 0;
}

void redist_free_shm_plan(redistribution_plan *plan)
{
    if (plan->shm_window != MPI_WIN_NULL) {
        MPI_Win_unlock_all(plan->shm_window);
        MPI_Win_free(&plan->shm_window);
    }
    if (plan->shm_comm != MPI_COMM_NULL) MPI_Comm_free(&plan->shm_comm);
    plan->shm_base = NULL;
}

elem_t *redist_shm_root_set(const redistribution_plan *plan, int set)
{
    if (plan->method != METHOD_SHM || !plan->shm_base) return NULL;
    int sets = plan->rotation_sets > 0 ? plan->rotation_sets : 1;
    set = ((set % sets) + sets) % sets;
    return plan->shm_base + (size_t)set * plan->shm_set_size;
}

int redist_execute_shm(redistribution_plan *plan, const elem_t *input, elem_t *output,
                       double phase_seconds[3])
{
    double t0 = MPI_Wtime();
    const bool scatter = redist_case_root_is_source(plan->case_id);
    const long total = (long)plan->rotation_sets * (long)plan->shm_set_size;

    /* Rank 0 publishes which of its tensor sets this run uses; -1 if it is not one of the window's
     * (then every rank fails the same way instead of hanging in a barrier). */
    if (plan->comm_rank == 0) {
        const elem_t *root_tensor = scatter ? input : output;
        ptrdiff_t offset = root_tensor - plan->shm_base;
        int valid = offset >= 0 && offset < total &&
                    offset % (ptrdiff_t)plan->shm_set_size == 0;
        *shm_header(plan) = valid ? (long)offset : -1;
    }
    MPI_Win_sync(plan->shm_window);
    MPI_Barrier(plan->shm_comm);
    MPI_Win_sync(plan->shm_window);
    long offset = *shm_header(plan);
    if (offset < 0) {
        if (plan->rank == 0)
            fprintf(stderr, "shm: rank 0's %s is not in the shared window "
                    "(use redistribution_plan_shared_buffer)\n", scatter ? "input" : "output");
        return -1;
    }

    elem_t *tensor = plan->shm_base + offset;
    redistribution_box whole = {0, plan->dims[0], 0, plan->dims[1], 0, plan->dims[2]};
    if (scatter) {
        redistribution_box mine = plan->destination_boxes[plan->rank];
        if (redist_box_elements(mine) > 0) redist_pack_box(tensor, whole, mine, output);
    } else {
        redistribution_box mine = plan->source_boxes[plan->rank];
        if (redist_box_elements(mine) > 0) redist_unpack_box(tensor, whole, mine, input);
    }

    /* Scatter: rank 0 may change its tensor only after everyone has read it.
     * Gather: rank 0's tensor is complete only after everyone has written it. */
    MPI_Win_sync(plan->shm_window);
    MPI_Barrier(plan->shm_comm);
    MPI_Win_sync(plan->shm_window);
    double t1 = MPI_Wtime();

    /* All ranks copy at the same time, so there is no separate pack/unpack: like M4, the whole call
     * counts as exchange. */
    if (phase_seconds) {
        phase_seconds[0] = 0.0;
        phase_seconds[1] = t1 - t0;
        phase_seconds[2] = 0.0;
    }
    return 0;
}
