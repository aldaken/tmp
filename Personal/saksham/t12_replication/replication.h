/* Shared by replicate.c (T12, redistribution part) and slab_fft.c (T12, FFT part): making one copy of
 * the tensor per socket, the transpose that reads from the copy, and the check that the two halves of
 * the ranks really are on two sockets. Include it first: it defines _GNU_SOURCE. */
#ifndef T12_REPLICATION_H
#define T12_REPLICATION_H
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <limits.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../../Source/redist_internal.h"   /* includes redist.h; for shared_plan_create */
#include "../../../common.h"

/* ------------------------------------------------------------------ boxes */

static long box_elements(redistribution_box b)
{
    if (b.x1 <= b.x0 || b.y1 <= b.y0 || b.z1 <= b.z0) return 0;
    return (b.x1 - b.x0) * (b.y1 - b.y0) * (b.z1 - b.z0);
}

static redistribution_box box_intersect(redistribution_box a, redistribution_box b)
{
    redistribution_box r;
    r.x0 = a.x0 > b.x0 ? a.x0 : b.x0;  r.x1 = a.x1 < b.x1 ? a.x1 : b.x1;
    r.y0 = a.y0 > b.y0 ? a.y0 : b.y0;  r.y1 = a.y1 < b.y1 ? a.y1 : b.y1;
    r.z0 = a.z0 > b.z0 ? a.z0 : b.z0;  r.z1 = a.z1 < b.z1 ? a.z1 : b.z1;
    return r;
}

/* Copy the part `sub` of a rank-local box `own` (x fastest, then y, then z) to or from a
 * contiguous buffer. to_buffer = 1: pack, 0: unpack. */
static void copy_sub_box(elem_t *local, redistribution_box own, redistribution_box sub,
                         elem_t *buffer, int to_buffer)
{
    const long nx = own.x1 - own.x0, ny = own.y1 - own.y0;
    const long row = sub.x1 - sub.x0;
    size_t k = 0;
    for (long z = sub.z0; z < sub.z1; z++)
        for (long y = sub.y0; y < sub.y1; y++) {
            elem_t *p = local + ((z - own.z0) * ny + (y - own.y0)) * nx + (sub.x0 - own.x0);
            if (to_buffer) memcpy(buffer + k, p, (size_t)row * sizeof(elem_t));
            else           memcpy(p, buffer + k, (size_t)row * sizeof(elem_t));
            k += (size_t)row;
        }
}

/* ------------------------------------------------------ creating the copy */

/* From the partitioned source layout (my box: part[rank]) to the replicated source layout
 * (my box: rep[rank]; both sockets hold the same boxes). Rank r sends part[r] ∩ rep[d] to every
 * rank d, so each socket receives the whole tensor. Pack, MPI_Alltoallv, unpack (method M1). */
typedef struct {
    MPI_Comm comm;
    int P, rank;
    redistribution_box mine_part, mine_rep;
    redistribution_box *send_box, *recv_box;   /* per partner */
    int *send_count, *recv_count, *send_displ, *recv_displ;
    elem_t *send_buf, *recv_buf;
    long remote_bytes, remote_messages;        /* without the rank itself */
} copy_plan;

static int copy_plan_create(MPI_Comm comm, redistribution_box part_box,
                            redistribution_box rep_box, copy_plan *c)
{
    memset(c, 0, sizeof(*c));
    c->comm = comm;
    MPI_Comm_size(comm, &c->P);
    MPI_Comm_rank(comm, &c->rank);
    c->mine_part = part_box;
    c->mine_rep = rep_box;

    redistribution_box *part = malloc((size_t)c->P * sizeof(*part));
    redistribution_box *rep = malloc((size_t)c->P * sizeof(*rep));
    c->send_box = malloc((size_t)c->P * sizeof(*c->send_box));
    c->recv_box = malloc((size_t)c->P * sizeof(*c->recv_box));
    c->send_count = calloc((size_t)c->P, sizeof(int));
    c->recv_count = calloc((size_t)c->P, sizeof(int));
    c->send_displ = calloc((size_t)c->P, sizeof(int));
    c->recv_displ = calloc((size_t)c->P, sizeof(int));
    if (!part || !rep || !c->send_box || !c->recv_box || !c->send_count || !c->recv_count ||
        !c->send_displ || !c->recv_displ)
        return -1;
    MPI_Allgather(&part_box, 6, MPI_LONG, part, 6, MPI_LONG, comm);
    MPI_Allgather(&rep_box, 6, MPI_LONG, rep, 6, MPI_LONG, comm);

    long send_total = 0, recv_total = 0;
    for (int d = 0; d < c->P; d++) {
        c->send_box[d] = box_intersect(part_box, rep[d]);
        c->recv_box[d] = box_intersect(part[d], rep_box);
        long s = box_elements(c->send_box[d]), r = box_elements(c->recv_box[d]);
        /* MPI_Alltoallv takes int counts and displacements */
        if (send_total + s > INT_MAX || recv_total + r > INT_MAX) return -2;
        c->send_count[d] = (int)s;  c->send_displ[d] = (int)send_total;  send_total += s;
        c->recv_count[d] = (int)r;  c->recv_displ[d] = (int)recv_total;  recv_total += r;
        if (d != c->rank && s > 0) {
            c->remote_bytes += s * (long)sizeof(elem_t);
            c->remote_messages++;
        }
    }
    free(part);
    free(rep);
    c->send_buf = malloc((size_t)(send_total ? send_total : 1) * sizeof(elem_t));
    c->recv_buf = malloc((size_t)(recv_total ? recv_total : 1) * sizeof(elem_t));
    if (!c->send_buf || !c->recv_buf) return -1;
    memset(c->send_buf, 0, (size_t)send_total * sizeof(elem_t));   /* touch the pages */
    memset(c->recv_buf, 0, (size_t)recv_total * sizeof(elem_t));
    return 0;
}

static void copy_plan_exec(copy_plan *c, const elem_t *in, elem_t *out, double sec[3])
{
    double t0 = MPI_Wtime();
    for (int d = 0; d < c->P; d++)
        if (c->send_count[d])
            copy_sub_box((elem_t *)in, c->mine_part, c->send_box[d],
                         c->send_buf + c->send_displ[d], 1);
    double t1 = MPI_Wtime();
    MPI_Alltoallv(c->send_buf, c->send_count, c->send_displ, MPI_C_DOUBLE_COMPLEX,
                  c->recv_buf, c->recv_count, c->recv_displ, MPI_C_DOUBLE_COMPLEX, c->comm);
    double t2 = MPI_Wtime();
    for (int d = 0; d < c->P; d++)
        if (c->recv_count[d])
            copy_sub_box(out, c->mine_rep, c->recv_box[d], c->recv_buf + c->recv_displ[d], 0);
    double t3 = MPI_Wtime();
    if (sec) { sec[0] = t1 - t0; sec[1] = t2 - t1; sec[2] = t3 - t2; }
}

static void copy_plan_destroy(copy_plan *c)
{
    free(c->send_box);   free(c->recv_box);
    free(c->send_count); free(c->recv_count);
    free(c->send_displ); free(c->recv_displ);
    free(c->send_buf);   free(c->recv_buf);
}

/* -------------------------------------------------- transpose from a copy */

/* Plan for <method>-shared: from the socket's copy (source boxes of `rep`, split over the socket's
 * ranks) to this rank's part of the partitioned result (destination box of `part`). The engine builds
 * and runs the exchange, so packing, MPI calls and unpacking are the code of the normal transpose.
 * Collective over `socket`. NULL on error. */
static redistribution_plan *shared_plan_create(MPI_Comm socket, const redistribution_plan *part,
                                               const redistribution_plan *rep, int rotation_sets)
{
    redistribution_plan *p = calloc(1, sizeof(*p));
    if (redist_any_rank_failed(socket, p == NULL)) { free(p); return NULL; }
    p->base_comm = p->comm = socket;   /* owns_comm stays false: the caller frees it */
    MPI_Comm_rank(socket, &p->rank);
    MPI_Comm_size(socket, &p->size);
    p->comm_rank = p->rank;
    p->comm_size = p->size;
    memcpy(p->dims, part->dims, sizeof p->dims);
    p->case_id = part->case_id;
    p->method = part->method;
    p->rotation_sets = part->method == METHOD_ALLTOALLW || rotation_sets < 1 ? 1 : rotation_sets;
    p->source_boxes = malloc((size_t)p->size * sizeof(*p->source_boxes));
    p->destination_boxes = malloc((size_t)p->size * sizeof(*p->destination_boxes));
    if (redist_any_rank_failed(socket, !p->source_boxes || !p->destination_boxes)) {
        redistribution_plan_destroy(p);
        return NULL;
    }
    memcpy(p->source_boxes, rep->source_boxes, (size_t)p->size * sizeof(*p->source_boxes));
    MPI_Allgather(&part->destination_boxes[part->rank], 6, MPI_LONG, p->destination_boxes, 6,
                  MPI_LONG, socket);
    if (redist_build_exchange_plan(p) != 0) {
        redistribution_plan_destroy(p);
        return NULL;
    }
    return p;
}

/* ---------------------------------------------------------------- sockets */

/* Package (socket) id of the core this rank runs on, or -1 if unknown. */
static int my_package(void)
{
    int cpu = sched_getcpu();
    if (cpu < 0) return -1;
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    FILE *f = fopen(path, "r");
    int id = -1;
    if (f) {
        if (fscanf(f, "%d", &id) != 1) id = -1;
        fclose(f);
    }
    return id;
}

/* 1 if every rank of group 0 is on one package, every rank of group 1 on one other package. */
static int sockets_match(MPI_Comm world, int group)
{
    int pkg = my_package(), P;
    MPI_Comm_size(world, &P);
    int *all = malloc((size_t)P * sizeof(int));
    MPI_Allgather(&pkg, 1, MPI_INT, all, 1, MPI_INT, world);
    int ok = 1, first[2] = {-2, -2};
    for (int r = 0; r < P; r++) {
        int g = r < P / 2 ? 0 : 1;
        if (all[r] < 0) ok = 0;
        if (first[g] == -2) first[g] = all[r];
        else if (all[r] != first[g]) ok = 0;
    }
    if (first[0] == first[1]) ok = 0;
    (void)group;
    free(all);
    return ok;
}

#endif
