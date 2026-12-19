/*
 * T12, redistribution part: replication with c = 2 (one full copy of the tensor per socket).
 *
 *   mpirun -np P replicate --case CASE --method alltoallv|p2p|alltoallw -N n [options]
 *
 * One run measures six things for the same case, method, N and P, each with the protocol of
 * ../../../common.h (warm-up runs, then timed runs; median over the slowest rank per run):
 *
 *   <method>-partitioned      the normal transpose: the tensor is split over all P ranks
 *                             (the baseline; the same as Source/redist)
 *   copy-alltoallv            creating the copy: from the partitioned layout over P ranks to a full
 *                             copy on each socket, split over that socket's P/2 ranks
 *   <method>-replicated       the transpose on the copies: each socket transposes its own full copy
 *                             with its P/2 ranks, so no data crosses between the sockets. Both
 *                             sockets run at the same time; the time is the slower one.
 *   <method>-copy+replicated  both, back to back: the cost when the copy must be made first
 *   <method>-shared           the sockets share the work: every rank builds only its own 1/P of the
 *                             normal (partitioned) result, reading from its socket's copy. Nothing
 *                             crosses between the sockets and no work is done twice.
 *   <method>-copy+shared      copy, then shared, back to back: same start and same result as
 *                             <method>-partitioned
 *
 * Sockets: ranks 0 .. P/2-1 form socket 0 and ranks P/2 .. P-1 socket 1. That is what the
 * "halves" placement of jobs/run_list.sbatch gives (--map-by ppr:P/2:socket). Before measuring,
 * every rank reads the package (socket) of the core it runs on, and the run stops if the two
 * groups are not on two different sockets. --no-socket-check skips this (laptops, WSL).
 *
 * Correctness: before timing, the copy is compared element by element with the expected data, and
 * all transposes are checked with redistribution_check_test_data. A wrong run is reported with
 * correct=NO and not timed.
 */
#define _GNU_SOURCE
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

/* ------------------------------------------------------------------- main */

static void usage(FILE *s)
{
    fprintf(s,
            "usage: replicate --case CASE --method alltoallv|p2p|alltoallw -N n [options]\n"
            "  P must be even (one half of the ranks per socket).\n"
            "cases: slab_zy slab_zx pencil_xy ypencil_zpencil block_xpencil block_zslab slab_xpencil\n"
            "options: --Nx n --Ny n --Nz n --pgrid px,pz (partitioned) --rep-pgrid px,pz (per socket)\n"
            "         --warmup 20 --iters 100 --rot-k k --id T12 --csv FILE --raw FILE --placement NAME\n"
            "         --only partitioned,copy,replicated,copy+replicated,shared,copy+shared   (default: all)\n"
            "         --no-socket-check   do not require the two halves to be on two sockets\n");
}

enum { OP_PART, OP_COPY, OP_REP, OP_BOTH, OP_SHARED, OP_COPY_SHARED, NOPS };
static const char *op_names[NOPS] = {"partitioned", "copy", "replicated", "copy+replicated",
                                      "shared", "copy+shared"};

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    struct RunConfig config = parse_input(argc, argv);
    const char *case_name = NULL, *method = NULL, *only = NULL;
    int pgrid[2] = {0, 0}, rep_pgrid[2] = {0, 0}, socket_check = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--case") && i + 1 < argc) case_name = argv[++i];
        else if (!strcmp(argv[i], "--method") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "--pgrid") && i + 1 < argc) sscanf(argv[++i], "%d,%d", &pgrid[0], &pgrid[1]);
        else if (!strcmp(argv[i], "--rep-pgrid") && i + 1 < argc) sscanf(argv[++i], "%d,%d", &rep_pgrid[0], &rep_pgrid[1]);
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--no-socket-check")) socket_check = 0;
    }
    if (config.help) {
        if (rank == 0) usage(stdout);
        MPI_Finalize();
        return 0;
    }
    if (!case_name || !method || P < 2 || P % 2 || config.Nx <= 0 || config.Ny <= 0 ||
        config.Nz <= 0 || config.iterations < 1 || config.warmup < 0) {
        if (rank == 0) usage(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int run_op[NOPS] = {1, 1, 1, 1, 1, 1};
    if (only) {
        for (int k = 0; k < NOPS; k++) {
            /* match whole comma-separated words, so "replicated" does not match "copy+replicated" */
            run_op[k] = 0;
            const char *p = only;
            size_t len = strlen(op_names[k]);
            while ((p = strstr(p, op_names[k]))) {
                int start = (p == only || p[-1] == ','), end = (p[len] == ',' || p[len] == 0);
                if (start && end) { run_op[k] = 1; break; }
                p += len;
            }
        }
    }

    const int group = rank < P / 2 ? 0 : 1;
    if (socket_check && !sockets_match(MPI_COMM_WORLD, group)) {
        if (rank == 0)
            fprintf(stderr, "ranks 0..%d and %d..%d are not on two different sockets: use the halves "
                            "placement (--map-by ppr:%d:socket), or --no-socket-check for a local test\n",
                    P / 2 - 1, P / 2, P - 1, P / 2);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm socket_comm;
    MPI_Comm_split(MPI_COMM_WORLD, group, rank, &socket_comm);

    const long dims[3] = {config.Nx, config.Ny, config.Nz};
    int grid[3] = {0, 0, 0}, rep_grid[3] = {0, 0, 0};
    redistribution_plan *part = NULL, *rep = NULL;
    int err = redistribution_plan_create(MPI_COMM_WORLD, case_name, method, dims, grid, pgrid,
                                         config.rot_k, &part);
    int err2 = redistribution_plan_create(socket_comm, case_name, method, dims, rep_grid,
                                          rep_pgrid, config.rot_k, &rep);
    int bad = (err != 0) | ((err2 != 0) << 1), any_bad = 0;
    MPI_Allreduce(&bad, &any_bad, 1, MPI_INT, MPI_BOR, MPI_COMM_WORLD);
    if (any_bad) {
        if (rank == 0) {
            if (any_bad & 1)
                fprintf(stderr, "invalid case, method or --pgrid for the partitioned layout (P = %d)\n", P);
            if (any_bad & 2)
                fprintf(stderr, "invalid case, method or --rep-pgrid for one socket's copy (P/2 = %d)\n", P / 2);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    redistribution_plan_get_grids(part, grid, pgrid);
    redistribution_plan_get_grids(rep, rep_grid, rep_pgrid);

    if (part->method == METHOD_LIBRARY) {
        if (rank == 0) fprintf(stderr, "M4 is not supported here: use alltoallv, p2p or alltoallw\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    redistribution_plan *shared = shared_plan_create(socket_comm, part, rep, config.rot_k);
    if (redist_any_rank_failed(MPI_COMM_WORLD, shared == NULL)) {
        if (rank == 0) fprintf(stderr, "could not create the shared plan\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    redistribution_box part_src, rep_src;
    redistribution_plan_local_boxes(part, &part_src, NULL);
    redistribution_plan_local_boxes(rep, &rep_src, NULL);
    copy_plan cp;
    int cerr = copy_plan_create(MPI_COMM_WORLD, part_src, rep_src, &cp), any_cerr = 0;
    MPI_Allreduce(&cerr, &any_cerr, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (any_cerr) {
        if (rank == 0)
            fprintf(stderr, any_cerr == -2 ? "the copy needs more than INT_MAX elements per rank\n"
                                           : "out of memory creating the copy plan\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Buffers, rotated as in Source/bench.c: set i mod rot_k for run i. */
    const int sets = config.rot_k > 0 ? config.rot_k : 1;
    size_t part_in_n, part_out_n, rep_in_n, rep_out_n;
    redistribution_plan_local_counts(part, &part_in_n, &part_out_n);
    redistribution_plan_local_counts(rep, &rep_in_n, &rep_out_n);
    elem_t **part_in = calloc((size_t)sets, sizeof(elem_t *)), **part_out = calloc((size_t)sets, sizeof(elem_t *));
    elem_t **rep_in = calloc((size_t)sets, sizeof(elem_t *)), **rep_out = calloc((size_t)sets, sizeof(elem_t *));
    int mem_err = !part_in || !part_out || !rep_in || !rep_out;
    for (int s = 0; !mem_err && s < sets; s++) {
        part_in[s] = malloc((part_in_n ? part_in_n : 1) * sizeof(elem_t));
        part_out[s] = malloc((part_out_n ? part_out_n : 1) * sizeof(elem_t));
        rep_in[s] = malloc((rep_in_n ? rep_in_n : 1) * sizeof(elem_t));
        rep_out[s] = malloc((rep_out_n ? rep_out_n : 1) * sizeof(elem_t));
        mem_err = !part_in[s] || !part_out[s] || !rep_in[s] || !rep_out[s];
    }
    int any_mem_err = 0;
    MPI_Allreduce(&mem_err, &any_mem_err, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (any_mem_err) {
        if (rank == 0) fprintf(stderr, "out of memory for %d buffer sets (lower --rot-k)\n", sets);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int s = 0; s < sets; s++) {
        redistribution_fill_test_data(part, part_in[s]);
        redistribution_fill_test_data(rep, rep_in[s]);
        memset(part_out[s], 0, part_out_n * sizeof(elem_t));
        memset(rep_out[s], 0, rep_out_n * sizeof(elem_t));
    }

    /* ---- correctness, before timing */
    long errors[NOPS] = {0};
    redistribution_plan_exec(part, part_in[0], part_out[0], NULL);
    errors[OP_PART] = redistribution_check_test_data(part, part_out[0]);
    {
        elem_t *made = malloc((rep_in_n ? rep_in_n : 1) * sizeof(elem_t));
        memset(made, 0, rep_in_n * sizeof(elem_t));
        copy_plan_exec(&cp, part_in[0], made, NULL);
        for (size_t i = 0; i < rep_in_n; i++)   /* rep_in[0] holds the expected copy */
            if (made[i] != rep_in[0][i]) errors[OP_COPY]++;
        redistribution_plan_exec(rep, made, rep_out[0], NULL);   /* transpose the copy just made */
        errors[OP_REP] = redistribution_check_test_data(rep, rep_out[0]);
        errors[OP_BOTH] = errors[OP_COPY] + errors[OP_REP];
        memset(part_out[0], 0, part_out_n * sizeof(elem_t));   /* not the normal transpose's result */
        redistribution_plan_exec(shared, made, part_out[0], NULL);
        errors[OP_SHARED] = redistribution_check_test_data(part, part_out[0]);
        errors[OP_COPY_SHARED] = errors[OP_COPY] + errors[OP_SHARED];
        free(made);
    }
    long total_errors[NOPS];
    MPI_Allreduce(errors, total_errors, NOPS, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    /* ---- timing */
    double *times[4];
    for (int k = 0; k < 4; k++) times[k] = malloc((size_t)config.iterations * sizeof(double));

    long part_bytes, part_msgs, rep_bytes, rep_msgs, shared_bytes, shared_msgs;
    redistribution_plan_remote_stats(part, &part_bytes, &part_msgs);
    redistribution_plan_remote_stats(rep, &rep_bytes, &rep_msgs);
    redistribution_plan_remote_stats(shared, &shared_bytes, &shared_msgs);
    const int nodes = count_nodes(MPI_COMM_WORLD);
    char part_from[48], part_to[48], rep_from[48], rep_to[48];
    redistribution_plan_layout_names(part, part_from, sizeof part_from, part_to, sizeof part_to);
    redistribution_plan_layout_names(rep, rep_from, sizeof rep_from, rep_to, sizeof rep_to);

    for (int op = 0; op < NOPS; op++) {
        if (!run_op[op]) continue;
        for (int k = 0; k < 4; k++) memset(times[k], 0, (size_t)config.iterations * sizeof(double));
        const int ok = total_errors[op] == 0;
        for (int it = -config.warmup; ok && it < config.iterations; it++) {
            const int s = buffer_rotation_index(it, sets);
            double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
            MPI_Barrier(MPI_COMM_WORLD);
            switch (op) {
            case OP_PART: redistribution_plan_exec(part, part_in[s], part_out[s], a); break;
            case OP_COPY: copy_plan_exec(&cp, part_in[s], rep_in[s], a); break;
            case OP_REP:  redistribution_plan_exec(rep, rep_in[s], rep_out[s], a); break;
            case OP_BOTH:
                copy_plan_exec(&cp, part_in[s], rep_in[s], a);
                redistribution_plan_exec(rep, rep_in[s], rep_out[s], b);
                break;
            case OP_SHARED: redistribution_plan_exec(shared, rep_in[s], part_out[s], a); break;
            case OP_COPY_SHARED:
                copy_plan_exec(&cp, part_in[s], rep_in[s], a);
                redistribution_plan_exec(shared, rep_in[s], part_out[s], b);
                break;
            }
            if (it >= 0) {
                /* copy+...: the phases are the sums of both steps' phases */
                for (int k = 0; k < 3; k++) times[k][it] = 1.0e6 * (a[k] + b[k]);
                times[3][it] = times[0][it] + times[1][it] + times[2][it];
            }
        }

        char method_name[96], from[64], to[64];
        long bytes = 0, msgs = 0;
        config.pr = op == OP_PART ? pgrid[0] : rep_pgrid[0];
        config.pc = op == OP_PART ? pgrid[1] : rep_pgrid[1];
        switch (op) {
        case OP_PART:
            snprintf(method_name, sizeof method_name, "%s-partitioned", method);
            snprintf(from, sizeof from, "%s", part_from); snprintf(to, sizeof to, "%s", part_to);
            bytes = part_bytes; msgs = part_msgs; break;
        case OP_COPY:
            snprintf(method_name, sizeof method_name, "copy-alltoallv");
            snprintf(from, sizeof from, "%s", part_from); snprintf(to, sizeof to, "2x%s", rep_from);
            bytes = cp.remote_bytes; msgs = cp.remote_messages; break;
        case OP_REP:
            snprintf(method_name, sizeof method_name, "%s-replicated", method);
            snprintf(from, sizeof from, "2x%s", rep_from); snprintf(to, sizeof to, "2x%s", rep_to);
            bytes = rep_bytes; msgs = rep_msgs; break;
        case OP_BOTH:
            snprintf(method_name, sizeof method_name, "%s-copy+replicated", method);
            snprintf(from, sizeof from, "%s", part_from); snprintf(to, sizeof to, "2x%s", rep_to);
            bytes = cp.remote_bytes + rep_bytes; msgs = cp.remote_messages + rep_msgs; break;
        case OP_SHARED:
            snprintf(method_name, sizeof method_name, "%s-shared", method);
            snprintf(from, sizeof from, "2x%s", rep_from); snprintf(to, sizeof to, "%s", part_to);
            bytes = shared_bytes; msgs = shared_msgs; break;
        case OP_COPY_SHARED:
            snprintf(method_name, sizeof method_name, "%s-copy+shared", method);
            snprintf(from, sizeof from, "%s", part_from); snprintf(to, sizeof to, "%s", part_to);
            bytes = cp.remote_bytes + shared_bytes; msgs = cp.remote_messages + shared_msgs; break;
        }
        long max_bytes = 0, max_msgs = 0;
        MPI_Reduce(&bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

        double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
        const double *t[4] = {times[0], times[1], times[2], times[3]};
        finalize_timing(&config, case_name, method_name, P, config.N, t, MPI_COMM_WORLD, med, lo, hi);
        if (rank == 0) {
            emit_csv(&config, case_name, method_name, P, config.N, from, to, config.placement, nodes,
                     med, lo, hi, max_bytes, max_msgs, ok);
            if (!ok)
                fprintf(stderr, "verification failed for %s: %ld incorrect elements\n",
                        method_name, total_errors[op]);
        }
    }

    for (int k = 0; k < 4; k++) free(times[k]);
    for (int s = 0; s < sets; s++) {
        free(part_in[s]); free(part_out[s]); free(rep_in[s]); free(rep_out[s]);
    }
    free(part_in); free(part_out); free(rep_in); free(rep_out);
    copy_plan_destroy(&cp);
    redistribution_plan_destroy(part);
    redistribution_plan_destroy(rep);
    redistribution_plan_destroy(shared);
    MPI_Comm_free(&socket_comm);
    long all = 0;
    for (int op = 0; op < NOPS; op++) all += run_op[op] ? total_errors[op] : 0;
    MPI_Finalize();
    return all ? 2 : 0;
}
