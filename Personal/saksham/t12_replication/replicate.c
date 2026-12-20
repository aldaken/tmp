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
#include "replication.h"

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
