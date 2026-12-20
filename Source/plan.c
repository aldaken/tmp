#include "redist_internal.h"

#include <stdlib.h>
#include <string.h>

static void release_plan(redistribution_plan *plan)
{
    if (!plan) return;

    redist_free_exchange_plan(plan);
    free(plan->source_boxes);
    free(plan->destination_boxes);
    if (plan->owns_comm && plan->comm != MPI_COMM_NULL)
        MPI_Comm_free(&plan->comm);
    free(plan);
}

int redistribution_plan_create(MPI_Comm comm, const char *case_name,
                               const char *method_name, const long dims[3],
                               const int grid[3], const int pgrid[2],
                               int rotation_sets, redistribution_plan **out)
{
    if (redist_any_rank_failed(comm, !out || !dims)) return -1;
    *out = NULL;

    redistribution_plan *plan = calloc(1, sizeof(*plan));
    if (redist_any_rank_failed(comm, plan == NULL)) {
        free(plan);
        return -1;
    }

    plan->base_comm = comm;
    plan->comm = MPI_COMM_NULL;
    plan->shm_comm = MPI_COMM_NULL;
    plan->shm_window = MPI_WIN_NULL;
    MPI_Comm_rank(comm, &plan->rank);
    MPI_Comm_size(comm, &plan->size);

    int invalid_dims = dims[0] <= 0 || dims[1] <= 0 || dims[2] <= 0;
    if (redist_any_rank_failed(comm, invalid_dims)) {
        release_plan(plan);
        return -1;
    }

    if (redist_configure_layout(plan, case_name, method_name, dims, grid, pgrid)) {
        release_plan(plan);
        return -1;
    }
    plan->rotation_sets = plan->method == METHOD_ALLTOALLW || plan->method == METHOD_LIBRARY ? 1 :
                          (rotation_sets > 0 ? rotation_sets : 1);

    plan->source_boxes = malloc((size_t)plan->size * sizeof(*plan->source_boxes));
    plan->destination_boxes = malloc((size_t)plan->size *
                                     sizeof(*plan->destination_boxes));
    int allocation_failed = !plan->source_boxes || !plan->destination_boxes;
    if (redist_any_rank_failed(comm, allocation_failed)) {
        release_plan(plan);
        return -1;
    }

    redist_build_rank_boxes(plan);
    if (redist_build_exchange_plan(plan) != 0) {
        release_plan(plan);
        return -1;
    }

    *out = plan;
    return 0;
}

void redistribution_plan_destroy(redistribution_plan *plan)
{
    release_plan(plan);
}
