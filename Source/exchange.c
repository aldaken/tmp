#include "redist_internal.h"
#include "m4.h"

#include <limits.h>
#include <stdlib.h>
#include <string.h>

#define REDIST_MPI_ELEMENT MPI_C_DOUBLE_COMPLEX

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

static elem_t *pack_box(const elem_t *local, redistribution_box own,
                        redistribution_box sub, elem_t *buffer)
{
    long nx = own.x1 - own.x0;
    long ny = own.y1 - own.y0;
    long run = sub.x1 - sub.x0;

    for (long z = sub.z0; z < sub.z1; z++) {
        for (long y = sub.y0; y < sub.y1; y++) {
            long offset = (sub.x0 - own.x0) +
                          nx * ((y - own.y0) + ny * (z - own.z0));
            memcpy(buffer, local + offset, (size_t)run * sizeof(*buffer));
            buffer += run;
        }
    }
    return buffer;
}

static const elem_t *unpack_box(elem_t *local, redistribution_box own,
                                redistribution_box sub, const elem_t *buffer)
{
    long nx = own.x1 - own.x0;
    long ny = own.y1 - own.y0;
    long run = sub.x1 - sub.x0;

    for (long z = sub.z0; z < sub.z1; z++) {
        for (long y = sub.y0; y < sub.y1; y++) {
            long offset = (sub.x0 - own.x0) +
                          nx * ((y - own.y0) + ny * (z - own.z0));
            memcpy(local + offset, buffer, (size_t)run * sizeof(*buffer));
            buffer += run;
        }
    }
    return buffer;
}

static int allocate_method_storage(redistribution_plan *plan)
{
    int peers = plan->comm_size;

    if (plan->method == METHOD_ALLTOALLW) {
        plan->alltoallw_send_counts = calloc((size_t)peers, sizeof(int));
        plan->alltoallw_receive_counts = calloc((size_t)peers, sizeof(int));
        plan->alltoallw_displacements = calloc((size_t)peers, sizeof(int));
        plan->send_types = malloc((size_t)peers * sizeof(*plan->send_types));
        plan->receive_types = malloc((size_t)peers * sizeof(*plan->receive_types));
        if (plan->send_types)
            for (int i = 0; i < peers; i++) plan->send_types[i] = MPI_BYTE;
        if (plan->receive_types)
            for (int i = 0; i < peers; i++) plan->receive_types[i] = MPI_BYTE;

        return !plan->alltoallw_send_counts ||
               !plan->alltoallw_receive_counts ||
               !plan->alltoallw_displacements ||
               !plan->send_types || !plan->receive_types;
    }

    plan->send_buffer = malloc((size_t)plan->rotation_sets * plan->send_set_size *
                               sizeof(*plan->send_buffer));
    plan->receive_buffer = malloc((size_t)plan->rotation_sets * plan->receive_set_size *
                                  sizeof(*plan->receive_buffer));
    plan->requests = malloc((size_t)2 * (size_t)peers * sizeof(*plan->requests));
    if (!plan->send_buffer || !plan->receive_buffer || !plan->requests) return 1;

    memset(plan->send_buffer, 0, (size_t)plan->rotation_sets * plan->send_set_size *
           sizeof(*plan->send_buffer));
    memset(plan->receive_buffer, 0,
           (size_t)plan->rotation_sets * plan->receive_set_size *
           sizeof(*plan->receive_buffer));
    return 0;
}

/* M4: the library gets the boxes of every rank of the exchange communicator, indexed by its rank
 * there (the same peers as M1-M3), and moves the data itself: no staging buffers here.
 * COSTA gets all ranks instead: it describes the tensor as one matrix, which the boxes must cover
 * completely, and the ranks of a pencil subcommunicator hold only part of it (ypencil_zpencil: one
 * x range). It sends only non-empty overlaps, so it still moves the same data. */
static int build_library_plan(redistribution_plan *plan)
{
    int all = plan->m4_library == M4_COSTA;
    MPI_Comm comm = all ? plan->base_comm : plan->comm;
    int peers = all ? plan->size : plan->comm_size;
    m4_box *src = malloc((size_t)peers * sizeof(*src));
    m4_box *dst = malloc((size_t)peers * sizeof(*dst));
    if (redist_any_rank_failed(plan->base_comm, !src || !dst)) {
        free(src);
        free(dst);
        return -1;
    }
    for (int i = 0; i < peers; i++) {
        int peer = all ? i : plan->peer_world[i];
        redistribution_box s = plan->source_boxes[peer];
        redistribution_box d = plan->destination_boxes[peer];
        src[i] = (m4_box){s.x0, s.x1, s.y0, s.y1, s.z0, s.z1};
        dst[i] = (m4_box){d.x0, d.x1, d.y0, d.y1, d.z0, d.z1};
    }
    int pencil_case = plan->case_id == CASE_PENCIL_XY ? M4_PENCIL_XY :
                      plan->case_id == CASE_YPENCIL_ZPENCIL ? M4_YPENCIL_ZPENCIL : M4_OTHER;
    int error = m4_create(plan->m4_library, plan->m4_algorithm, pencil_case, plan->base_comm,
                          comm, plan->dims, plan->pgrid, src, dst, &plan->m4);
    free(src);
    free(dst);
    return redist_any_rank_failed(plan->base_comm, error != 0) ? -1 : 0;
}

int redist_build_exchange_plan(redistribution_plan *plan)
{
    int peers = plan->comm_size;
    plan->send_boxes = malloc((size_t)peers * sizeof(*plan->send_boxes));
    plan->receive_boxes = malloc((size_t)peers * sizeof(*plan->receive_boxes));
    plan->peer_world = malloc((size_t)peers * sizeof(*plan->peer_world));
    plan->send_counts = calloc((size_t)peers, sizeof(*plan->send_counts));
    plan->send_displacements = calloc((size_t)peers,
                                     sizeof(*plan->send_displacements));
    plan->receive_counts = calloc((size_t)peers, sizeof(*plan->receive_counts));
    plan->receive_displacements = calloc((size_t)peers,
                                         sizeof(*plan->receive_displacements));
    int allocation_failed = !plan->send_boxes || !plan->receive_boxes ||
        !plan->peer_world || !plan->send_counts || !plan->send_displacements ||
        !plan->receive_counts || !plan->receive_displacements;
    if (redist_any_rank_failed(plan->base_comm, allocation_failed)) return -1;

    MPI_Allgather(&plan->rank, 1, MPI_INT, plan->peer_world, 1, MPI_INT,
                  plan->comm);

    long send_total = 0;
    long receive_total = 0;
    for (int i = 0; i < peers; i++) {
        int peer = plan->peer_world[i];
        plan->send_boxes[i] = redist_intersect_boxes(
            plan->source_boxes[plan->rank], plan->destination_boxes[peer]);
        plan->receive_boxes[i] = redist_intersect_boxes(
            plan->source_boxes[peer], plan->destination_boxes[plan->rank]);

        long send_count = redist_box_elements(plan->send_boxes[i]);
        long receive_count = redist_box_elements(plan->receive_boxes[i]);
        if (send_total + send_count > INT_MAX ||
            receive_total + receive_count > INT_MAX)
            allocation_failed = 1;
        if (allocation_failed) continue;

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
    if (redist_any_rank_failed(plan->base_comm, allocation_failed)) return -1;

    plan->send_elements = send_total;
    plan->receive_elements = receive_total;
    plan->send_set_size = (size_t)(send_total ? send_total : 1);
    plan->receive_set_size = (size_t)(receive_total ? receive_total : 1);

    if (plan->method == METHOD_LIBRARY) return build_library_plan(plan);

    allocation_failed = allocate_method_storage(plan);
    if (redist_any_rank_failed(plan->base_comm, allocation_failed)) return -1;

    if (plan->method == METHOD_ALLTOALLW) {
        for (int i = 0; i < peers; i++) {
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
    }
    return 0;
}

void redist_free_exchange_plan(redistribution_plan *plan)
{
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
    if (plan->m4) {
        m4_destroy(plan->m4);
        plan->m4 = NULL;
    }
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
}

int redist_execute_exchange(redistribution_plan *plan, const elem_t *input,
                            elem_t *output, double phase_seconds[3])
{
    double t0 = MPI_Wtime();
    if (plan->method == METHOD_LIBRARY) {
        /* M4: the library packs, exchanges and unpacks inside one call; all of it counts as exchange */
        int error = m4_exec(plan->m4, input, output);
        double t1 = MPI_Wtime();
        if (phase_seconds) {
            phase_seconds[0] = 0.0;
            phase_seconds[1] = t1 - t0;
            phase_seconds[2] = 0.0;
        }
        return error;
    }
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
