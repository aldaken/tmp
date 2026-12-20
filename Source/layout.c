#include "redist_internal.h"
#include "m4.h"

#include <limits.h>
#include <stdio.h>
#include <string.h>

static long max_long(long a, long b) { return a > b ? a : b; }
static long min_long(long a, long b) { return a < b ? a : b; }

long redist_box_elements(redistribution_box box)
{
    return max_long(0, box.x1 - box.x0) * max_long(0, box.y1 - box.y0) *
           max_long(0, box.z1 - box.z0);
}

redistribution_box redist_intersect_boxes(redistribution_box a,
                                           redistribution_box b)
{
    redistribution_box result = {
        max_long(a.x0, b.x0), min_long(a.x1, b.x1),
        max_long(a.y0, b.y0), min_long(a.y1, b.y1),
        max_long(a.z0, b.z0), min_long(a.z1, b.z1)
    };
    return result;
}

static redistribution_box make_slab_box(const long dims[3], int count,
                                         int rank, int axis)
{
    long extent = dims[axis] / count;
    redistribution_box box = {0, dims[0], 0, dims[1], 0, dims[2]};
    long *bounds[3][2] = {
        {&box.x0, &box.x1}, {&box.y0, &box.y1}, {&box.z0, &box.z1}
    };
    *bounds[axis][0] = rank * extent;
    *bounds[axis][1] = (rank + 1) * extent;
    return box;
}

static redistribution_box make_block_box(const long dims[3],
                                          const int grid[3], int rank)
{
    int rx = rank % grid[0];
    int ry = (rank / grid[0]) % grid[1];
    int rz = rank / (grid[0] * grid[1]);
    long nx = dims[0] / grid[0], ny = dims[1] / grid[1];
    long nz = dims[2] / grid[2];
    redistribution_box box = {
        rx * nx, (rx + 1) * nx,
        ry * ny, (ry + 1) * ny,
        rz * nz, (rz + 1) * nz
    };
    return box;
}

static redistribution_box make_pencil_box(const long dims[3],
                                           const int pgrid[2], int rank,
                                           int layout)
{
    int a = rank % pgrid[0];
    int b = rank / pgrid[0];
    long na = dims[0] / pgrid[0];
    long ny_first = dims[1] / pgrid[0];
    long ny_second = dims[1] / pgrid[1];
    long nc = dims[2] / pgrid[1];

    switch (layout) {
    case 0: /* x-pencil: split y and z, keep x whole. */
        return (redistribution_box){0, dims[0], a * ny_first, (a + 1) * ny_first,
                                    b * nc, (b + 1) * nc};
    case 1: /* y-pencil: split x and z, keep y whole. */
        return (redistribution_box){a * na, (a + 1) * na, 0, dims[1],
                                    b * nc, (b + 1) * nc};
    default: /* z-pencil: split x and y, keep z whole. */
        return (redistribution_box){a * na, (a + 1) * na,
                                    b * ny_second, (b + 1) * ny_second,
                                    0, dims[2]};
    }
}

/* T8: rank 0 holds the whole tensor, every other rank an empty box. */
static redistribution_box make_root_box(const long dims[3], int rank)
{
    if (rank == 0)
        return (redistribution_box){0, dims[0], 0, dims[1], 0, dims[2]};
    return (redistribution_box){0, 0, 0, 0, 0, 0};
}

bool redist_case_is_root(redist_case c)
{
    return c == CASE_ROOT_ZSLAB || c == CASE_ROOT_XPENCIL || c == CASE_ROOT_BLOCK ||
           c == CASE_ZSLAB_ROOT || c == CASE_XPENCIL_ROOT || c == CASE_BLOCK_ROOT;
}

/* root_*: rank 0 distributes (scatter); *_root: rank 0 collects (gather). */
bool redist_case_root_is_source(redist_case c)
{
    return c == CASE_ROOT_ZSLAB || c == CASE_ROOT_XPENCIL || c == CASE_ROOT_BLOCK;
}

static int parse_case_name(const char *name, redist_case *case_id)
{
    static const char *names[] = {
        "slab_zy", "slab_zx", "pencil_xy", "ypencil_zpencil",
        "block_xpencil", "block_zslab", "slab_xpencil",
        /* T8, same order as redist_case */
        "root_zslab", "root_xpencil", "root_block",
        "zslab_root", "xpencil_root", "block_root"
    };
    if (!name) return -1;
    for (int i = 0; i < (int)(sizeof(names) / sizeof(names[0])); i++) {
        if (strcmp(name, names[i]) == 0) {
            *case_id = (redist_case)i;
            return 0;
        }
    }
    return -1;
}

static int parse_method_name(const char *name, redist_method *method,
                             int *m4_library, int *m4_algorithm)
{
    /* M4: heffte (alltoallv), heffte_alltoall, heffte_p2p, heffte_p2p_plined, costa, 2decomp */
    static const char *heffte[] = {"heffte", "heffte_alltoall", "heffte_p2p", "heffte_p2p_plined"};
    if (!name) return -1;
    *m4_library = 0;
    *m4_algorithm = 0;
    if (strcmp(name, "alltoallv") == 0) *method = METHOD_ALLTOALLV;
    else if (strcmp(name, "p2p") == 0) *method = METHOD_P2P;
    else if (strcmp(name, "alltoallw") == 0) *method = METHOD_ALLTOALLW;
    else if (strcmp(name, "shm") == 0) *method = METHOD_SHM;
    else if (strcmp(name, "costa") == 0) { *method = METHOD_LIBRARY; *m4_library = M4_COSTA; }
    else if (strcmp(name, "2decomp") == 0) { *method = METHOD_LIBRARY; *m4_library = M4_2DECOMP; }
    else {
        for (int i = 0; i < 4; i++) {
            if (strcmp(name, heffte[i]) == 0) {
                *method = METHOD_LIBRARY;
                *m4_library = M4_HEFFTE;
                *m4_algorithm = i;
                return 0;
            }
        }
        return -1;
    }
    return 0;
}

static void default_grid_2d(int size, int grid[2])
{
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);
    grid[0] = dims[0];
    grid[1] = dims[1];
}

static void default_grid_3d(int size, int grid[3])
{
    int dims[3] = {0, 0, 0};
    MPI_Dims_create(size, 3, dims);
    grid[0] = dims[2];
    grid[1] = dims[1];
    grid[2] = dims[0];
}

static int all_zero_2d(const int values[2])
{
    return values[0] == 0 && values[1] == 0;
}

static int all_zero_3d(const int values[3])
{
    return values[0] == 0 && values[1] == 0 && values[2] == 0;
}

int redist_any_rank_failed(MPI_Comm comm, int local_failure)
{
    int any_failure = 0;
    MPI_Allreduce(&local_failure, &any_failure, 1, MPI_INT, MPI_MAX, comm);
    return any_failure;
}

static int normalize_grids(redistribution_plan *plan, const int requested_grid[3],
                           const int requested_pgrid[2])
{
    int size = plan->size;
    int needs_block_grid = plan->case_id == CASE_BLOCK_XPENCIL ||
                           plan->case_id == CASE_BLOCK_ZSLAB ||
                           plan->case_id == CASE_ROOT_BLOCK ||
                           plan->case_id == CASE_BLOCK_ROOT;
    int needs_pencil_grid = plan->case_id == CASE_PENCIL_XY ||
                            plan->case_id == CASE_YPENCIL_ZPENCIL ||
                            plan->case_id == CASE_BLOCK_XPENCIL ||
                            plan->case_id == CASE_SLAB_XPENCIL ||
                            plan->case_id == CASE_ROOT_XPENCIL ||
                            plan->case_id == CASE_XPENCIL_ROOT;

    if (needs_block_grid) {
        if (!requested_grid || all_zero_3d(requested_grid))
            default_grid_3d(size, plan->grid);
        else if (requested_grid[0] > 0 && requested_grid[1] > 0 &&
                 requested_grid[2] > 0)
            memcpy(plan->grid, requested_grid, sizeof(plan->grid));
        else
            return -1;
        if (plan->grid[0] * plan->grid[1] * plan->grid[2] != size)
            return -1;
    } else {
        plan->grid[0] = plan->grid[1] = plan->grid[2] = 1;
    }

    if (needs_pencil_grid) {
        if (!requested_pgrid || all_zero_2d(requested_pgrid)) {
            if (plan->case_id == CASE_BLOCK_XPENCIL) {
                plan->pgrid[0] = plan->grid[0] * plan->grid[1];
                plan->pgrid[1] = plan->grid[2];
            } else if (plan->case_id == CASE_YPENCIL_ZPENCIL) {
                int dims[2] = {0, 0};
                MPI_Dims_create(size, 2, dims);
                plan->pgrid[0] = dims[1];
                plan->pgrid[1] = dims[0];
            } else {
                default_grid_2d(size, plan->pgrid);
            }
        } else if (requested_pgrid[0] > 0 && requested_pgrid[1] > 0) {
            memcpy(plan->pgrid, requested_pgrid, sizeof(plan->pgrid));
        } else {
            return -1;
        }
        if (plan->pgrid[0] * plan->pgrid[1] != size) return -1;
    } else {
        plan->pgrid[0] = 1;
        plan->pgrid[1] = size;
    }

    const long *d = plan->dims;
    const int *g = plan->grid;
    const int *p = plan->pgrid;
    switch (plan->case_id) {
    case CASE_SLAB_ZY: return d[1] % size == 0 ? 0 : -1;
    case CASE_SLAB_ZX: return d[0] % size == 0 ? 0 : -1;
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
               d[2] % g[2] == 0 && d[2] % size == 0 ? 0 : -1;
    case CASE_SLAB_XPENCIL:
        return d[2] % size == 0 && d[1] % p[0] == 0 &&
               d[2] % p[1] == 0 ? 0 : -1;
    case CASE_ROOT_ZSLAB:
    case CASE_ZSLAB_ROOT:
        return d[2] % size == 0 ? 0 : -1;
    case CASE_ROOT_XPENCIL:
    case CASE_XPENCIL_ROOT:
        return d[1] % p[0] == 0 && d[2] % p[1] == 0 ? 0 : -1;
    case CASE_ROOT_BLOCK:
    case CASE_BLOCK_ROOT:
        return d[0] % g[0] == 0 && d[1] % g[1] == 0 &&
               d[2] % g[2] == 0 ? 0 : -1;
    }
    return -1;
}

static void describe_layouts(redistribution_plan *plan)
{
    int P = plan->size;
    switch (plan->case_id) {
    case CASE_SLAB_ZY:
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
    case CASE_ROOT_ZSLAB:
    case CASE_ZSLAB_ROOT:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "1x%d", P);
        break;
    case CASE_ROOT_XPENCIL:
    case CASE_XPENCIL_ROOT:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "%dx%d",
                 plan->pgrid[0], plan->pgrid[1]);
        break;
    case CASE_ROOT_BLOCK:
    case CASE_BLOCK_ROOT:
        snprintf(plan->from_grid, sizeof(plan->from_grid), "%dx%dx%d",
                 plan->grid[0], plan->grid[1], plan->grid[2]);
        break;
    }
    /* T8: the distributed layout was written into from_grid above; rank 0's side is "root" */
    if (redist_case_is_root(plan->case_id)) {
        if (redist_case_root_is_source(plan->case_id)) {
            snprintf(plan->to_grid, sizeof(plan->to_grid), "%s", plan->from_grid);
            snprintf(plan->from_grid, sizeof(plan->from_grid), "root");
        } else {
            snprintf(plan->to_grid, sizeof(plan->to_grid), "root");
        }
    }
}

int redist_configure_layout(redistribution_plan *plan, const char *case_name,
                            const char *method_name, const long dims[3],
                            const int grid[3], const int pgrid[2])
{
    int local_error = parse_case_name(case_name, &plan->case_id) != 0;
    local_error |= parse_method_name(method_name, &plan->method, &plan->m4_library,
                                     &plan->m4_algorithm) != 0;
    if (redist_any_rank_failed(plan->base_comm, local_error)) return -1;

    memcpy(plan->dims, dims, sizeof(plan->dims));
    if (normalize_grids(plan, grid, pgrid) != 0) local_error = 1;
    /* shm needs rank 0 to hold one side whole; M4 is not defined for the root cases */
    if (plan->method == METHOD_SHM && !redist_case_is_root(plan->case_id)) local_error = 1;
    if (plan->method == METHOD_LIBRARY && redist_case_is_root(plan->case_id)) local_error = 1;

    /* Fail together before any rank enters communicator creation. */
    if (redist_any_rank_failed(plan->base_comm, local_error)) return -1;

    int color = MPI_UNDEFINED;
    if (plan->case_id == CASE_PENCIL_XY)
        color = plan->rank / plan->pgrid[0];
    else if (plan->case_id == CASE_YPENCIL_ZPENCIL)
        color = plan->rank % plan->pgrid[0];

    if (color == MPI_UNDEFINED) {
        plan->comm = plan->base_comm;
    } else {
        MPI_Comm_split(plan->base_comm, color, plan->rank, &plan->comm);
        plan->owns_comm = true;
    }
    MPI_Comm_rank(plan->comm, &plan->comm_rank);
    MPI_Comm_size(plan->comm, &plan->comm_size);
    describe_layouts(plan);
    return 0;
}

void redist_build_rank_boxes(redistribution_plan *plan)
{
    for (int rank = 0; rank < plan->size; rank++) {
        switch (plan->case_id) {
        case CASE_SLAB_ZY:
            plan->source_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 2);
            plan->destination_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 1);
            break;
        case CASE_SLAB_ZX:
            plan->source_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 2);
            plan->destination_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 0);
            break;
        case CASE_PENCIL_XY:
            plan->source_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 0);
            plan->destination_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 1);
            break;
        case CASE_YPENCIL_ZPENCIL:
            plan->source_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 1);
            plan->destination_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 2);
            break;
        case CASE_BLOCK_XPENCIL:
            plan->source_boxes[rank] = make_block_box(plan->dims, plan->grid, rank);
            plan->destination_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 0);
            break;
        case CASE_BLOCK_ZSLAB:
            plan->source_boxes[rank] = make_block_box(plan->dims, plan->grid, rank);
            plan->destination_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 2);
            break;
        case CASE_SLAB_XPENCIL:
            plan->source_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 2);
            plan->destination_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 0);
            break;
        case CASE_ROOT_ZSLAB:
            plan->source_boxes[rank] = make_root_box(plan->dims, rank);
            plan->destination_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 2);
            break;
        case CASE_ROOT_XPENCIL:
            plan->source_boxes[rank] = make_root_box(plan->dims, rank);
            plan->destination_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 0);
            break;
        case CASE_ROOT_BLOCK:
            plan->source_boxes[rank] = make_root_box(plan->dims, rank);
            plan->destination_boxes[rank] = make_block_box(plan->dims, plan->grid, rank);
            break;
        case CASE_ZSLAB_ROOT:
            plan->source_boxes[rank] = make_slab_box(plan->dims, plan->size, rank, 2);
            plan->destination_boxes[rank] = make_root_box(plan->dims, rank);
            break;
        case CASE_XPENCIL_ROOT:
            plan->source_boxes[rank] = make_pencil_box(plan->dims, plan->pgrid, rank, 0);
            plan->destination_boxes[rank] = make_root_box(plan->dims, rank);
            break;
        case CASE_BLOCK_ROOT:
            plan->source_boxes[rank] = make_block_box(plan->dims, plan->grid, rank);
            plan->destination_boxes[rank] = make_root_box(plan->dims, rank);
            break;
        }
    }
}
