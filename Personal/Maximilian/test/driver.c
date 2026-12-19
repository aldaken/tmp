/**
 * driver.c - one main() for every experiment (see test_helpers.h)
 *
 *   --mode check   exchange once, compare every destination element with its
 *                  reference value; prints "[check] ok" or "[check] FAIL".
 *   --mode bench   the same check first (a wrong exchange is never timed),
 *                  then --warmup untimed and --iters timed exchanges. Rank 0
 *                  appends one row to --csv and one row per iteration to --raw,
 *                  both in the project format of ../../common.h (emit_csv,
 *                  finalize_timing).
 *
 * Elements are complex doubles (elem_t from Personal/Maximilian/common.h, 16 bytes).
 *
 * Measurement (identical for all experiments):
 *   - source filled and destination poisoned before anything is timed, so all
 *     pages are touched (first touch) by the rank that owns them
 *   - optional cache flush (outside the timing), then MPI_Barrier on the WORLD,
 *     then MPI_Wtime around one exchange
 *   - per iteration the SLOWEST rank counts; over the iterations the median
 *     and its 95 % confidence interval (median_ci, Hoefler & Belli 2015)
 *   - M3 and heFFTe have no separate pack/unpack phase visible to the caller:
 *     pack_us = unpack_us = 0, exchange_us = total_us = the whole call
 *   - plan/datatype setup is not timed
 *
 * Exit code: 0 ok or skipped, 1 check failed, 2 bad arguments.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_helpers.h"
#include "../../../common.h" /* project-wide: parse_input, median_ci, finalize_timing, emit_csv */

static volatile double g_sink; /* keeps the flush loop from being optimised away */

static void flush_cache(double *buf, size_t n)
{
    for (size_t i = 0; i < n; i += 8) buf[i] += 1.0; /* one write per cache line */
    g_sink = buf[0];
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const ExpOps *ops = &EXP_OPS;

    struct RunConfig rc = parse_input(argc, argv); /* -N --iters --warmup --id --csv --raw --placement */
    TestConfig cfg;
    if (rc.help) {
        if (rank == 0) tcfg_usage(argv[0]);
        MPI_Finalize();
        return 0;
    }
    if (tcfg_parse(&cfg, argc, argv, rank) != 0 || rc.iterations < 1 || rc.warmup < 0) {
        MPI_Finalize();
        return 2;
    }

    /* ---- placement guards: a wrong placement is a silent measurement error */
    if (cfg.expect_procs > 0 && P != cfg.expect_procs)
        test_fatal("expected %d ranks in one MPI world, got %d (mpicc and mpirun "
                   "from different MPI installations?)", cfg.expect_procs, P);
    const int nodes = count_nodes(MPI_COMM_WORLD); /* valid on rank 0 only */
    if (rank == 0 && cfg.expect_nodes > 0 && nodes != cfg.expect_nodes)
        test_fatal("expected %d node(s), the ranks span %d - check hostfile / allocation",
                   cfg.expect_nodes, nodes);

    /* ---- setup ------------------------------------------------------------ */
    ExpCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.cfg = &cfg;
    ctx.P = P;
    ctx.rank = rank;

    int rc_setup = ops->setup(&ctx), rc_any = 0;
    MPI_Allreduce(&rc_setup, &rc_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (rc_any != 0) {
        if (rank == 0)
            printf("[skip] %s %ldx%ldx%ld P=%d: %s\n", ops->case_name, cfg.nx, cfg.ny, cfg.nz, P,
                   rc_any == 2 ? "no pencil grid of this kind for this P"
                   : ctx.skip_reason ? ctx.skip_reason : "plan rejected on another rank");
        ops->teardown(&ctx);
        MPI_Finalize();
        return 0;
    }

    elem_t *src = slab_alloc(ctx.src_elems * sizeof(elem_t)); /* complex double, 16 B */
    elem_t *dst = slab_alloc(ctx.dst_elems * sizeof(elem_t));
    ops->fill_src(&ctx, src);
    for (size_t i = 0; i < ctx.dst_elems; i++) dst[i] = CMPLX(-1.0, -1.0); /* poison */

    /* ---- correctness (both modes) ------------------------------------------ */
    ops->exchange(&ctx, src, dst);
    long wrong = ops->verify_dst(&ctx, dst), wrong_all = 0;
    MPI_Allreduce(&wrong, &wrong_all, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    if (cfg.mode == MODE_CHECK) {
        if (rank == 0) {
            if (wrong_all) printf("[check] FAIL: %ld wrong elements\n", wrong_all);
            else           printf("[check] ok\n");
        }
    } else if (wrong_all) {
        if (rank == 0)
            fprintf(stderr, "[bench] %s N=%ld P=%d: exchange is WRONG (%ld elements), "
                    "nothing recorded\n", ops->case_name, cfg.nx, P, wrong_all);
    } else {
        /* ---- bench ----------------------------------------------------------- */
        char pin[256] = "";
        pinning_check(MPI_COMM_WORLD, pin, sizeof pin);

        double *fbuf = NULL;
        size_t fn = 0;
        if (cfg.flush_mb > 0) {
            fn = (size_t)cfg.flush_mb * 1024 * 1024 / sizeof(double);
            fbuf = slab_alloc(fn * sizeof(double));
            memset(fbuf, 0, fn * sizeof(double));
        }

        for (int i = 0; i < rc.warmup; i++) ops->exchange(&ctx, src, dst);

        const int it_n = rc.iterations;
        double *t_zero = calloc((size_t)it_n, sizeof(double)); /* pack, unpack */
        double *t_ex   = xmalloc((size_t)it_n * sizeof(double));
        if (!t_zero) test_fatal("calloc failed");
        for (int i = 0; i < it_n; i++) {
            if (fbuf) flush_cache(fbuf, fn);
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            ops->exchange(&ctx, src, dst);
            t_ex[i] = (MPI_Wtime() - t0) * 1e6; /* microseconds, as in ../../common.h */
        }

        /* id / case / method / placement as the project CSV expects them */
        char method[64], placement[320], from[64], to[64];
        if (ops->is_heffte) snprintf(method, sizeof method, "heffte_%s", heffte_algorithm_name(cfg.algorithm));
        else                snprintf(method, sizeof method, "alltoallw");
        ops->grids(&ctx, from, to, sizeof from);
        snprintf(placement, sizeof placement, "%s%s%s",
                 rc.placement && rc.placement[0] ? rc.placement : "", pin[0] ? ":" : "", pin);

        const double *t[4] = { t_zero, t_ex, t_zero, t_ex }; /* pack, exchange, unpack, total */
        double med[4], lo[4], hi[4];
        finalize_timing(&rc, ops->case_name, method, P, cfg.nx, t, MPI_COMM_WORLD, med, lo, hi);

        long bytes = ops->bytes_sent(&ctx), msgs = ops->msgs_sent(&ctx), max_bytes = 0, max_msgs = 0;
        MPI_Reduce(&bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

        if (rank == 0)
            emit_csv(&rc, ops->case_name, method, P, cfg.nx, from, to, placement, nodes,
                     med, lo, hi, max_bytes, max_msgs, true);

        free(t_zero);
        free(t_ex);
        free(fbuf);
    }

    ops->teardown(&ctx);
    free(src);
    free(dst);
    MPI_Finalize();
    return wrong_all ? 1 : 0;
}
