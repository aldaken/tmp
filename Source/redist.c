#include "redist_internal.h"

#include <stdio.h>
#include <string.h>

/* ----------------------------- Execution API ----------------------------- */

int redistribution_plan_exec(redistribution_plan *plan, const elem_t *input,
                             elem_t *output, double phase_seconds[3])
{
    if (!plan || !input || !output) return -1;
    return redist_execute_exchange(plan, input, output, phase_seconds);
}

void redistribution_plan_local_boxes(const redistribution_plan *plan,
                                     redistribution_box *source,
                                     redistribution_box *destination)
{
    if (!plan) return;
    if (source) *source = plan->source_boxes[plan->rank];
    if (destination) *destination = plan->destination_boxes[plan->rank];
}

void redistribution_plan_local_counts(const redistribution_plan *plan,
                                      size_t *source_elements,
                                      size_t *destination_elements)
{
    if (!plan) return;
    if (source_elements)
        *source_elements = (size_t)redist_box_elements(
            plan->source_boxes[plan->rank]);
    if (destination_elements)
        *destination_elements = (size_t)redist_box_elements(
            plan->destination_boxes[plan->rank]);
}

void redistribution_plan_get_grids(const redistribution_plan *plan,
                                   int grid[3], int pgrid[2])
{
    if (!plan) return;
    if (grid) memcpy(grid, plan->grid, sizeof(plan->grid));
    if (pgrid) memcpy(pgrid, plan->pgrid, sizeof(plan->pgrid));
}

void redistribution_plan_layout_names(const redistribution_plan *plan,
                                      char *from, size_t from_size,
                                      char *to, size_t to_size)
{
    if (!plan) return;
    if (from && from_size)
        snprintf(from, from_size, "%s", plan->from_grid);
    if (to && to_size)
        snprintf(to, to_size, "%s", plan->to_grid);
}

void redistribution_plan_remote_stats(const redistribution_plan *plan,
                                      long *bytes, long *messages)
{
    if (!plan) return;
    if (bytes) *bytes = plan->remote_bytes;
    if (messages) *messages = plan->remote_messages;
}

elem_t *redistribution_plan_shared_buffer(const redistribution_plan *plan, int set,
                                          int input_side)
{
    if (!plan || plan->method != METHOD_SHM || plan->rank != 0) return NULL;
    if ((input_side != 0) != redist_case_root_is_source(plan->case_id)) return NULL;
    return redist_shm_root_set(plan, set);
}

/* ------------------------- Deterministic test data ------------------------ */

static elem_t value_at(const long dims[3], long x, long y, long z)
{
    long long linear = (long long)x + (long long)dims[0] *
                       ((long long)y + (long long)dims[1] * (long long)z);
    return (double)linear + I * (double)(x - 2 * y + 3 * z);
}

void redistribution_fill_test_data(const redistribution_plan *plan,
                                   elem_t *input)
{
    if (!plan || !input) return;

    redistribution_box box = plan->source_boxes[plan->rank];
    size_t index = 0;
    for (long z = box.z0; z < box.z1; z++)
        for (long y = box.y0; y < box.y1; y++)
            for (long x = box.x0; x < box.x1; x++)
                input[index++] = value_at(plan->dims, x, y, z);
}

long redistribution_check_test_data(const redistribution_plan *plan,
                                    const elem_t *output)
{
    if (!plan || !output) return -1;

    redistribution_box box = plan->destination_boxes[plan->rank];
    long errors = 0;
    size_t index = 0;
    for (long z = box.z0; z < box.z1; z++) {
        for (long y = box.y0; y < box.y1; y++) {
            for (long x = box.x0; x < box.x1; x++) {
                if (output[index++] != value_at(plan->dims, x, y, z))
                    errors++;
            }
        }
    }
    return errors;
}
