#include "redist.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REDIST_MPI_ELEMENT MPI_C_DOUBLE_COMPLEX

typedef enum {
    CASE_SLAB_ZY,
    CASE_SLAB_ZX,
    CASE_PENCIL_XY,
    CASE_YPENCIL_ZPENCIL,
    CASE_BLOCK_XPENCIL,
    CASE_BLOCK_ZSLAB,
    CASE_SLAB_XPENCIL
} redist_case;

typedef enum { METHOD_ALLTOALLV, METHOD_P2P, METHOD_ALLTOALLW } redist_method;

struct redistribution_plan {
    MPI_Comm base_comm;
    MPI_Comm comm;
    int owns_comm;
    int rank, size, comm_rank, comm_size;
    long dims[3];
    redist_case case_id;
    redist_method method;
    int grid[3];
    int pgrid[2];
    int rotation_sets;
    unsigned long run_index;

    redistribution_box *source_boxes;
    redistribution_box *destination_boxes;
    redistribution_box *send_boxes;
    redistribution_box *receive_boxes;
    int *peer_world;

    int *send_counts, *send_displacements;
    int *receive_counts, *receive_displacements;
    int *alltoallw_send_counts, *alltoallw_receive_counts;
    int *alltoallw_displacements;
    MPI_Datatype *send_types, *receive_types;

    long send_elements, receive_elements;
    long remote_bytes, remote_messages;
    size_t send_set_size, receive_set_size;
    elem_t *send_buffer, *receive_buffer;
    MPI_Request *requests;
    char from_grid[48], to_grid[48];
};

static long max_long(long a, long b) { return a > b ? a : b; }
static long min_long(long a, long b) { return a < b ? a : b; }

static long box_elements(redistribution_box box)
{
    if (box.x1 <= box.x0 || box.y1 <= box.y0 || box.z1 <= box.z0)
        return 0;
    return (box.x1 - box.x0) * (box.y1 - box.y0) * (box.z1 - box.z0);
}

static redistribution_box intersect_boxes(redistribution_box a,
                                            redistribution_box b)
{
    redistribution_box result = {
        max_long(a.x0, b.x0), min_long(a.x1, b.x1),
        max_long(a.y0, b.y0), min_long(a.y1, b.y1),
        max_long(a.z0, b.z0), min_long(a.z1, b.z1)
    };
    return result;
}

static redistribution_box slab_box(const long dims[3], int count, int rank,
                                   int axis)
{
    redistribution_box box = {0, dims[0], 0, dims[1], 0, dims[2]};
    long chunk = dims[axis] / count;
    long start = rank * chunk;
    if (axis == 0) { box.x0 = start; box.x1 = start + chunk; }
    if (axis == 1) { box.y0 = start; box.y1 = start + chunk; }
    if (axis == 2) { box.z0 = start; box.z1 = start + chunk; }
    return box;
}

static redistribution_box block_box(const long dims[3], const int grid[3],
                                    int rank)
{
    int ix = rank % grid[0];
    int iy = (rank / grid[0]) % grid[1];
    int iz = rank / (grid[0] * grid[1]);
    long sx = dims[0] / grid[0], sy = dims[1] / grid[1], sz = dims[2] / grid[2];
    redistribution_box box = {
        ix * sx, (ix + 1) * sx,
        iy * sy, (iy + 1) * sy,
        iz * sz, (iz + 1) * sz
    };
    return box;
}

/* x-pencils: x is whole, y and z are split over pgrid[0] x pgrid[1]. */
static redistribution_box x_pencil_box(const long dims[3], const int pgrid[2],
                                        int rank)
{
    int iy = rank % pgrid[0], iz = rank / pgrid[0];
    long sy = dims[1] / pgrid[0], sz = dims[2] / pgrid[1];
    redistribution_box box = {
        0, dims[0], iy * sy, (iy + 1) * sy,
        iz * sz, (iz + 1) * sz
    };
    return box;
}

/* y-pencils: x and z are split; y is whole. */
static redistribution_box y_pencil_box(const long dims[3], const int pgrid[2],
                                        int rank)
{
    int ix = rank % pgrid[0], iz = rank / pgrid[0];
    long sx = dims[0] / pgrid[0], sz = dims[2] / pgrid[1];
    redistribution_box box = {
        ix * sx, (ix + 1) * sx, 0, dims[1],
        iz * sz, (iz + 1) * sz
    };
    return box;
}

/* z-pencils: x and y are split; z is whole. */
static redistribution_box z_pencil_box(const long dims[3], const int pgrid[2],
                                        int rank)
{
    int ix = rank % pgrid[0], iy = rank / pgrid[0];
    long sx = dims[0] / pgrid[0], sy = dims[1] / pgrid[1];
    redistribution_box box = {
        ix * sx, (ix + 1) * sx, iy * sy, (iy + 1) * sy,
        0, dims[2]
    };
    return box;
}

static int parse_case(const char *name, redist_case *case_id)
{
    if (!name) return -1;
    if (!strcmp(name, "slab_zy")) *case_id = CASE_SLAB_ZY;
    else if (!strcmp(name, "slab_zx")) *case_id = CASE_SLAB_ZX;
    else if (!strcmp(name, "pencil_xy")) *case_id = CASE_PENCIL_XY;
    else if (!strcmp(name, "ypencil_zpencil")) *case_id = CASE_YPENCIL_ZPENCIL;
    else if (!strcmp(name, "block_xpencil")) *case_id = CASE_BLOCK_XPENCIL;
    else if (!strcmp(name, "block_zslab")) *case_id = CASE_BLOCK_ZSLAB;
    else if (!strcmp(name, "slab_xpencil")) *case_id = CASE_SLAB_XPENCIL;
    else return -1;
    return 0;
}

static int parse_method(const char *name, redist_method *method)
{
    if (!name) return -1;
    if (!strcmp(name, "alltoallv")) *method = METHOD_ALLTOALLV;
    else if (!strcmp(name, "p2p")) *method = METHOD_P2P;
    else if (!strcmp(name, "alltoallw")) *method = METHOD_ALLTOALLW;
    else return -1;
    return 0;
}

static void default_grid3(int size, int grid[3])
{
    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    grid[0] = dims[2];
    grid[1] = dims[1];
    grid[2] = dims[0];
}

static void default_grid2(int size, int grid[2])
{
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    grid[0] = dims[0];
    grid[1] = dims[1];
}

static int all_zero3(const int values[3])
{
    return values[0] == 0 && values[1] == 0 && values[2] == 0;
}

static int all_zero2(const int values[2])
{
    return values[0] == 0 && values[1] == 0;
}

static int any_rank_failed(MPI_Comm comm, int local_failure)
{
    int global_failure = 0;
    MPI_Allreduce(&local_failure, &global_failure, 1, MPI_INT, MPI_MAX, comm);
    return global_failure;
}

static int validate_and_normalize_grids(redistribution_plan *plan,
                                        const int grid[3], const int pgrid[2])
{
    int needs_block_grid = plan->case_id == CASE_BLOCK_XPENCIL ||
                           plan->case_id == CASE_BLOCK_ZSLAB;
    int needs_pencil_grid = plan->case_id == CASE_PENCIL_XY ||
                            plan->case_id == CASE_YPENCIL_ZPENCIL ||
                            plan->case_id == CASE_BLOCK_XPENCIL ||
                            plan->case_id == CASE_SLAB_XPENCIL;

    if (needs_block_grid) {
        if (!grid || all_zero3(grid))
            default_grid3(plan->size, plan->grid);
        else if (grid[0] > 0 && grid[1] > 0 && grid[2] > 0)
            memcpy(plan->grid, grid, sizeof(plan->grid));
        else
            return -1;
        if (plan->grid[0] * plan->grid[1] * plan->grid[2] != plan->size)
            return -1;
    } else {
        plan->grid[0] = plan->grid[1] = plan->grid[2] = 1;
    }

    if (needs_pencil_grid) {
        if (!pgrid || all_zero2(pgrid)) {
            if (plan->case_id == CASE_BLOCK_XPENCIL) {
                plan->pgrid[0] = plan->grid[0] * plan->grid[1];
                plan->pgrid[1] = plan->grid[2];
            } else if (plan->case_id == CASE_YPENCIL_ZPENCIL) {
                int dims[2] = {0, 0};
                MPI_Dims_create(plan->size, 2, dims);
                plan->pgrid[0] = dims[1];
                plan->pgrid[1] = dims[0];
            } else {
                default_grid2(plan->size, plan->pgrid);
            }
        } else if (pgrid[0] > 0 && pgrid[1] > 0) {
            memcpy(plan->pgrid, pgrid, sizeof(plan->pgrid));
        } else {
            return -1;
        }
        if (plan->pgrid[0] * plan->pgrid[1] != plan->size)
            return -1;
    } else {
        plan->pgrid[0] = 1;
        plan->pgrid[1] = plan->size;
    }

    const long *d = plan->dims;
    const int *g = plan->grid;
    const int *p = plan->pgrid;
    switch (plan->case_id) {
    case CASE_SLAB_ZY: return d[1] % plan->size == 0 ? 0 : -1;
    case CASE_SLAB_ZX: return d[0] % plan->size == 0 ? 0 : -1;
    case CASE_PENCIL_XY:
        return d[1] % p[0] == 0 && d[2] % p[1] == 0 &&
               d[0] % p[0] == 0 ? 0 : -1;
    case CASE_YPENCIL_ZPENCIL:
        return d[0] % p[0] == 0 && d[1] % p[1] == 0 &&
               d[2] % p[1] == 0 ? 0 : -1;
    case CASE_BLOCK_XPENCIL:
        return d[0] % g[0] == 0 && d[1] % g[1] == 0 &&
               d[2] % g[2] == 0 && d[1] % p[0] == 0 &&
               d[2] % p[1] == 0 ? 0 : -1;
    case CASE_BLOCK_ZSLAB:
        return d[0] % g[0] == 0 && d[1] % g[1] == 0 &&
               d[2] % g[2] == 0 && d[2] % plan->size == 0 ? 0 : -1;
    case CASE_SLAB_XPENCIL:
        return d[2] % plan->size == 0 && d[1] % p[0] == 0 &&
               d[2] % p[1] == 0 ? 0 : -1;
    }
    return -1;
}

static void describe_layouts(redistribution_plan *plan)
{
    int P = plan->size;
    switch (plan->case_id) {
    case CASE_SLAB_ZY:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "1x%d", P);
        snprintf(plan->to_grid, sizeof(plan->to_grid), "1x%d", P);
        break;
    case CASE_SLAB_ZX:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "1x%d", P);
        snprintf(plan->to_grid, sizeof(plan->to_grid), "1x%d", P);
        break;
    case CASE_PENCIL_XY:
    case CASE_YPENCIL_ZPENCIL:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "%dx%d",
                 plan->pgrid[0], plan->pgrid[1]);
        snprintf(plan->to_grid, sizeof(plan->to_grid), "%dx%d",
                 plan->pgrid[0], plan->pgrid[1]);
        break;
    case CASE_BLOCK_XPENCIL:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "%dx%dx%d",
                 plan->grid[0], plan->grid[1], plan->grid[2]);
        snprintf(plan->to_grid, sizeof(plan->to_grid), "%dx%d",
                 plan->pgrid[0], plan->pgrid[1]);
        break;
    case CASE_BLOCK_ZSLAB:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "%dx%dx%d",
                 plan->grid[0], plan->grid[1], plan->grid[2]);
        snprintf(plan->to_grid, sizeof(plan->to_grid), "1x%d", P);
        break;
    case CASE_SLAB_XPENCIL:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "1x%d", P);
        snprintf(plan->to_grid, sizeof(plan->to_grid), "%dx%d",
                 plan->pgrid[0], plan->pgrid[1]);
        break;
    }
}

static void make_layouts(redistribution_plan *plan)
{
    for (int r = 0; r < plan->size; r++) {
        switch (plan->case_id) {
        case CASE_SLAB_ZY:
            plan->source_boxes[r] = slab_box(plan->dims, plan->size, r, 2);
            plan->destination_boxes[r] = slab_box(plan->dims, plan->size, r, 1);
            break;
        case CASE_SLAB_ZX:
            plan->source_boxes[r] = slab_box(plan->dims, plan->size, r, 2);
            plan->destination_boxes[r] = slab_box(plan->dims, plan->size, r, 0);
            break;
        case CASE_PENCIL_XY:
            plan->source_boxes[r] = x_pencil_box(plan->dims, plan->pgrid, r);
            plan->destination_boxes[r] = y_pencil_box(plan->dims, plan->pgrid, r);
            break;
        case CASE_YPENCIL_ZPENCIL:
            plan->source_boxes[r] = y_pencil_box(plan->dims, plan->pgrid, r);
            plan->destination_boxes[r] = z_pencil_box(plan->dims, plan->pgrid, r);
            break;
        case CASE_BLOCK_XPENCIL:
            plan->source_boxes[r] = block_box(plan->dims, plan->grid, r);
            plan->destination_boxes[r] = x_pencil_box(plan->dims, plan->pgrid, r);
            break;
        case CASE_BLOCK_ZSLAB:
            plan->source_boxes[r] = block_box(plan->dims, plan->grid, r);
            plan->destination_boxes[r] = slab_box(plan->dims, plan->size, r, 2);
            break;
        case CASE_SLAB_XPENCIL:
            plan->source_boxes[r] = slab_box(plan->dims, plan->size, r, 2);
            plan->destination_boxes[r] = x_pencil_box(plan->dims, plan->pgrid, r);
            break;
        }
    }
}

static MPI_Datatype make_subarray_type(redistribution_box own,
                                       redistribution_box sub)
{
    int sizes[3] = {(int)(own.z1 - own.z0), (int)(own.y1 - own.y0),
                    (int)(own.x1 - own.x0)};
    int subsizes[3] = {(int)(sub.z1 - sub.z0), (int)(sub.y1 - sub.y0),
                       (int)(sub.x1 - sub.x0)};
    int starts[3] = {(int)(sub.z0 - own.z0), (int)(sub.y0 - own.y0),
                     (int)(sub.x0 - own.x0)};
    MPI_Datatype type;
    MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C,
                             REDIST_MPI_ELEMENT, &type);
    MPI_Type_commit(&type);
    return type;
}

static elem_t *pack_box(const elem_t *local,
                                        redistribution_box own,
                                        redistribution_box sub,
                                        elem_t *buffer)
{
    long nx = own.x1 - own.x0, ny = own.y1 - own.y0;
    long run = sub.x1 - sub.x0;
    for (long z = sub.z0; z < sub.z1; z++) {
        for (long y = sub.y0; y < sub.y1; y++) {
            long offset = (sub.x0 - own.x0) + nx * ((y - own.y0) + ny * (z - own.z0));
            memcpy(buffer, local + offset, (size_t)run * sizeof(*buffer));
            buffer += run;
        }
    }
    return buffer;
}

static const elem_t *unpack_box(elem_t *local,
                                                  redistribution_box own,
                                                  redistribution_box sub,
                                                  const elem_t *buffer)
{
    long nx = own.x1 - own.x0, ny = own.y1 - own.y0;
    long run = sub.x1 - sub.x0;
    for (long z = sub.z0; z < sub.z1; z++) {
        for (long y = sub.y0; y < sub.y1; y++) {
            long offset = (sub.x0 - own.x0) + nx * ((y - own.y0) + ny * (z - own.z0));
            memcpy(local + offset, buffer, (size_t)run * sizeof(*buffer));
            buffer += run;
        }
    }
    return buffer;
}

static void destroy_partial_plan(redistribution_plan *plan)
{
    if (!plan) return;
    if (plan->send_types) {
        for (int i = 0; i < plan->comm_size; i++)
            if (plan->send_types[i] != MPI_DATATYPE_NULL &&
                plan->send_types[i] != MPI_BYTE)
                MPI_Type_free(&plan->send_types[i]);
    }
    if (plan->receive_types) {
        for (int i = 0; i < plan->comm_size; i++)
            if (plan->receive_types[i] != MPI_DATATYPE_NULL &&
                plan->receive_types[i] != MPI_BYTE)
                MPI_Type_free(&plan->receive_types[i]);
    }
    if (plan->owns_comm && plan->comm != MPI_COMM_NULL)
        MPI_Comm_free(&plan->comm);
    free(plan->source_boxes);
    free(plan->destination_boxes);
    free(plan->send_boxes);
    free(plan->receive_boxes);
    free(plan->peer_world);
    free(plan->send_counts);
    free(plan->send_displacements);
    free(plan->receive_counts);
    free(plan->receive_displacements);
    free(plan->alltoallw_send_counts);
    free(plan->alltoallw_receive_counts);
    free(plan->alltoallw_displacements);
    free(plan->send_types);
    free(plan->receive_types);
    free(plan->send_buffer);
    free(plan->receive_buffer);
    free(plan->requests);
    free(plan);
}

int redistribution_plan_create(MPI_Comm comm, const char *case_name,
                               const char *method_name, const long dims[3],
                               const int grid[3], const int pgrid[2],
                               int rotation_sets, redistribution_plan **out)
{
    if (any_rank_failed(comm, !out || !dims)) return -1;
    *out = NULL;
    redistribution_plan *plan = calloc(1, sizeof(*plan));
    if (any_rank_failed(comm, plan == NULL)) {
        free(plan);
        return -1;
    }
    plan->base_comm = comm;
    plan->comm = MPI_COMM_NULL;
    MPI_Comm_rank(comm, &plan->rank);
    MPI_Comm_size(comm, &plan->size);
    if (parse_case(case_name, &plan->case_id) ||
        parse_method(method_name, &plan->method)) {
        destroy_partial_plan(plan);
        return -1;
    }
    for (int axis = 0; axis < 3; axis++) {
        plan->dims[axis] = dims[axis];
        if (dims[axis] <= 0) {
            destroy_partial_plan(plan);
            return -1;
        }
    }
    if (validate_and_normalize_grids(plan, grid, pgrid)) {
        destroy_partial_plan(plan);
        return -1;
    }

    int color = 0;
    if (plan->case_id == CASE_PENCIL_XY)
        color = plan->rank / plan->pgrid[0]; /* same z index */
    else if (plan->case_id == CASE_YPENCIL_ZPENCIL)
        color = plan->rank % plan->pgrid[0]; /* same x index */

    if (color == 0 && plan->case_id != CASE_PENCIL_XY &&
        plan->case_id != CASE_YPENCIL_ZPENCIL) {
        plan->comm = comm;
        plan->owns_comm = 0;
    } else {
        MPI_Comm_split(comm, color, plan->rank, &plan->comm);
        plan->owns_comm = 1;
    }
    MPI_Comm_rank(plan->comm, &plan->comm_rank);
    MPI_Comm_size(plan->comm, &plan->comm_size);
    plan->rotation_sets = plan->method == METHOD_ALLTOALLW ? 1 :
                          (rotation_sets > 0 ? rotation_sets : 1);

    plan->source_boxes = malloc((size_t)plan->size * sizeof(*plan->source_boxes));
    plan->destination_boxes = malloc((size_t)plan->size * sizeof(*plan->destination_boxes));
    plan->send_boxes = malloc((size_t)plan->comm_size * sizeof(*plan->send_boxes));
    plan->receive_boxes = malloc((size_t)plan->comm_size * sizeof(*plan->receive_boxes));
    plan->peer_world = malloc((size_t)plan->comm_size * sizeof(*plan->peer_world));
    plan->send_counts = calloc((size_t)plan->comm_size, sizeof(*plan->send_counts));
    plan->send_displacements = calloc((size_t)plan->comm_size, sizeof(*plan->send_displacements));
    plan->receive_counts = calloc((size_t)plan->comm_size, sizeof(*plan->receive_counts));
    plan->receive_displacements = calloc((size_t)plan->comm_size, sizeof(*plan->receive_displacements));
    int allocation_failed = !plan->source_boxes || !plan->destination_boxes ||
        !plan->send_boxes || !plan->receive_boxes || !plan->peer_world ||
        !plan->send_counts || !plan->send_displacements ||
        !plan->receive_counts || !plan->receive_displacements;
    if (any_rank_failed(comm, allocation_failed)) {
        destroy_partial_plan(plan);
        return -1;
    }
    make_layouts(plan);
    MPI_Allgather(&plan->rank, 1, MPI_INT, plan->peer_world, 1, MPI_INT, plan->comm);

    long send_total = 0, receive_total = 0;
    for (int i = 0; i < plan->comm_size; i++) {
        int peer = plan->peer_world[i];
        plan->send_boxes[i] = intersect_boxes(plan->source_boxes[plan->rank],
                                               plan->destination_boxes[peer]);
        plan->receive_boxes[i] = intersect_boxes(plan->source_boxes[peer],
                                                  plan->destination_boxes[plan->rank]);
        long send_count = box_elements(plan->send_boxes[i]);
        long receive_count = box_elements(plan->receive_boxes[i]);
        if (send_total + send_count > INT_MAX ||
            receive_total + receive_count > INT_MAX) {
            destroy_partial_plan(plan);
            return -1;
        }
        plan->send_counts[i] = (int)send_count;
        plan->send_displacements[i] = (int)send_total;
        plan->receive_counts[i] = (int)receive_count;
        plan->receive_displacements[i] = (int)receive_total;
        send_total += send_count;
        receive_total += receive_count;
        if (peer != plan->rank && send_count > 0) {
            plan->remote_messages++;
            plan->remote_bytes += send_count * (long)sizeof(elem_t);
        }
    }
    plan->send_elements = send_total;
    plan->receive_elements = receive_total;
    plan->send_set_size = (size_t)(send_total ? send_total : 1);
    plan->receive_set_size = (size_t)(receive_total ? receive_total : 1);

    if (plan->method == METHOD_ALLTOALLW) {
        plan->alltoallw_send_counts = calloc((size_t)plan->comm_size, sizeof(int));
        plan->alltoallw_receive_counts = calloc((size_t)plan->comm_size, sizeof(int));
        plan->alltoallw_displacements = calloc((size_t)plan->comm_size, sizeof(int));
        plan->send_types = malloc((size_t)plan->comm_size * sizeof(*plan->send_types));
        plan->receive_types = malloc((size_t)plan->comm_size * sizeof(*plan->receive_types));
        if (plan->send_types)
            for (int i = 0; i < plan->comm_size; i++) plan->send_types[i] = MPI_BYTE;
        if (plan->receive_types)
            for (int i = 0; i < plan->comm_size; i++) plan->receive_types[i] = MPI_BYTE;
        allocation_failed = !plan->alltoallw_send_counts ||
            !plan->alltoallw_receive_counts || !plan->alltoallw_displacements ||
            !plan->send_types || !plan->receive_types;
        if (any_rank_failed(comm, allocation_failed)) {
            destroy_partial_plan(plan);
            return -1;
        }
        for (int i = 0; i < plan->comm_size; i++) {
            plan->send_types[i] = MPI_BYTE;
            plan->receive_types[i] = MPI_BYTE;
            if (plan->send_counts[i] > 0) {
                plan->send_types[i] = make_subarray_type(
                    plan->source_boxes[plan->rank], plan->send_boxes[i]);
                plan->alltoallw_send_counts[i] = 1;
            }
            if (plan->receive_counts[i] > 0) {
                plan->receive_types[i] = make_subarray_type(
                    plan->destination_boxes[plan->rank], plan->receive_boxes[i]);
                plan->alltoallw_receive_counts[i] = 1;
            }
        }
    } else {
        plan->send_buffer = malloc((size_t)plan->rotation_sets * plan->send_set_size *
                                   sizeof(*plan->send_buffer));
        plan->receive_buffer = malloc((size_t)plan->rotation_sets * plan->receive_set_size *
                                       sizeof(*plan->receive_buffer));
        plan->requests = malloc((size_t)2 * (size_t)plan->comm_size * sizeof(*plan->requests));
        allocation_failed = !plan->send_buffer || !plan->receive_buffer ||
                            !plan->requests;
        if (any_rank_failed(comm, allocation_failed)) {
            destroy_partial_plan(plan);
            return -1;
        }
        memset(plan->send_buffer, 0, (size_t)plan->rotation_sets * plan->send_set_size *
               sizeof(*plan->send_buffer));
        memset(plan->receive_buffer, 0, (size_t)plan->rotation_sets * plan->receive_set_size *
               sizeof(*plan->receive_buffer));
    }

    describe_layouts(plan);
    *out = plan;
    return 0;
}

int redistribution_plan_exec(redistribution_plan *plan,
                             const elem_t *input,
                             elem_t *output,
                             double phase_seconds[3])
{
    if (!plan || !input || !output) return -1;
    double t0 = MPI_Wtime();
    int set = (int)(plan->run_index++ % (unsigned long)plan->rotation_sets);
    elem_t *send_base = NULL;
    elem_t *receive_base = NULL;

    if (plan->method != METHOD_ALLTOALLW) {
        send_base = plan->send_buffer + (size_t)set * plan->send_set_size;
        receive_base = plan->receive_buffer + (size_t)set * plan->receive_set_size;
        for (int i = 0; i < plan->comm_size; i++) {
            if (plan->send_counts[i] > 0)
                pack_box(input, plan->source_boxes[plan->rank],
                         plan->send_boxes[i], send_base + plan->send_displacements[i]);
        }
    }
    double t1 = MPI_Wtime();

    if (plan->method == METHOD_ALLTOALLW) {
        MPI_Alltoallw(input, plan->alltoallw_send_counts,
                      plan->alltoallw_displacements, plan->send_types,
                      output, plan->alltoallw_receive_counts,
                      plan->alltoallw_displacements, plan->receive_types,
                      plan->comm);
    } else if (plan->method == METHOD_ALLTOALLV) {
        MPI_Alltoallv(send_base, plan->send_counts, plan->send_displacements,
                      REDIST_MPI_ELEMENT, receive_base, plan->receive_counts,
                      plan->receive_displacements, REDIST_MPI_ELEMENT, plan->comm);
    } else {
        int request_count = 0;
        for (int i = 0; i < plan->comm_size; i++) {
            if (plan->receive_counts[i] > 0)
                MPI_Irecv(receive_base + plan->receive_displacements[i],
                          plan->receive_counts[i], REDIST_MPI_ELEMENT,
                          i, 0, plan->comm, &plan->requests[request_count++]);
        }
        for (int i = 0; i < plan->comm_size; i++) {
            if (plan->send_counts[i] > 0)
                MPI_Isend(send_base + plan->send_displacements[i],
                          plan->send_counts[i], REDIST_MPI_ELEMENT,
                          i, 0, plan->comm, &plan->requests[request_count++]);
        }
        MPI_Waitall(request_count, plan->requests, MPI_STATUSES_IGNORE);
    }
    double t2 = MPI_Wtime();

    if (plan->method != METHOD_ALLTOALLW) {
        for (int i = 0; i < plan->comm_size; i++) {
            if (plan->receive_counts[i] > 0)
                unpack_box(output, plan->destination_boxes[plan->rank],
                           plan->receive_boxes[i],
                           receive_base + plan->receive_displacements[i]);
        }
    }
    double t3 = MPI_Wtime();

    if (phase_seconds) {
        phase_seconds[0] = t1 - t0;
        phase_seconds[1] = t2 - t1;
        phase_seconds[2] = t3 - t2;
    }
    return 0;
}

void redistribution_plan_destroy(redistribution_plan *plan)
{
    destroy_partial_plan(plan);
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
        *source_elements = (size_t)box_elements(plan->source_boxes[plan->rank]);
    if (destination_elements)
        *destination_elements = (size_t)box_elements(plan->destination_boxes[plan->rank]);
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
