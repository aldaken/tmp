/**
 * driver.c - one main() for every experiment (see test_helpers.h)
 *
 *   --mode check   exchange once, compare every destination element with its
 *                  reference value; prints "[check] ok" or "[check] FAIL".
 *   --mode bench   the same check first (a wrong exchange is never timed),
 *                  then warm-up + `reps` timed exchanges; rank 0 appends ONE
 *                  CSV row. Nothing is printed on success.
 *
 * Measurement (identical for all experiments):
 *   - source filled and destination poisoned before anything is timed, so all
 *     pages are touched (first touch) by the rank that owns them
 *   - optional cache flush (outside the timing), then MPI_Barrier on the WORLD,
 *     then MPI_Wtime around one exchange
 *   - per repetition the time of the SLOWEST rank counts (an exchange is done
 *     when the last rank is done); over the repetitions min, lower quartile,
 *     median, upper quartile, max are stored
 *   - plan/datatype setup is timed separately and is not part of the exchange
 *
 * Exit code: 0 ok or skipped, 1 check failed, 2 bad arguments.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_helpers.h"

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

    TestConfig cfg;
    const int pr = tcfg_parse(&cfg, argc, argv, rank);
    if (pr != 0) { MPI_Finalize(); return pr > 0 ? 0 : 2; }

    /* ---- placement guards: a wrong placement is a silent measurement error */
    if (cfg.expect_procs > 0 && P != cfg.expect_procs)
        test_fatal("expected %d ranks in one MPI world, got %d (mpicc and mpirun "
                   "from different MPI installations?)", cfg.expect_procs, P);
    const int nodes = count_nodes(MPI_COMM_WORLD);
    if (cfg.expect_nodes > 0 && nodes != cfg.expect_nodes)
        test_fatal("expected %d node(s), the ranks span %d - check hostfile / allocation",
                   cfg.expect_nodes, nodes);

    /* ---- setup (timed separately) ---------------------------------------- */
    ExpCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.cfg = &cfg;
    ctx.P = P;
    ctx.rank = rank;

    MPI_Barrier(MPI_COMM_WORLD);
    const double ts0 = MPI_Wtime();
    int rc = ops->setup(&ctx), rc_any = 0;
    const double ts_local = MPI_Wtime() - ts0;
    MPI_Allreduce(&rc, &rc_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (rc_any != 0) {
        if (rank == 0)
            printf("[skip] %s %ldx%ldx%ld P=%d: %s\n", ops->family, cfg.nx, cfg.ny, cfg.nz, P,
                   rc_any == 1 ? "a local buffer exceeds 2 GiB (int offsets of MPI_Alltoallw)"
                               : "no pencil grid of this kind for this P");
        ops->teardown(&ctx);
        MPI_Finalize();
        return 0;
    }
    double t_setup = 0.0;
    MPI_Reduce(&ts_local, &t_setup, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double *src = slab_alloc(ctx.src_elems * sizeof(double));
    double *dst = slab_alloc(ctx.dst_elems * sizeof(double));
    ops->fill_src(&ctx, src);
    for (size_t i = 0; i < ctx.dst_elems; i++) dst[i] = -1.0; /* poison */

    /* ---- correctness (both modes) ---------------------------------------- */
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
            fprintf(stderr, "[bench] %s %ldx%ldx%ld P=%d: exchange is WRONG (%ld elements), "
                    "nothing recorded\n", ops->family, cfg.nx, cfg.ny, cfg.nz, P, wrong_all);
    } else {
        /* ---- bench ----------------------------------------------------- */
        char cpus[4096] = "";
        const char *pin = pinning_check(MPI_COMM_WORLD, cpus, sizeof cpus);
        const int rpn = max_ranks_per_node(MPI_COMM_WORLD);

        double *fbuf = NULL;
        size_t fn = 0;
        if (cfg.flush_mb > 0) {
            fn = (size_t)cfg.flush_mb * 1024 * 1024 / sizeof(double);
            fbuf = slab_alloc(fn * sizeof(double));
            memset(fbuf, 0, fn * sizeof(double));
        }

        for (int i = 0; i < cfg.warmup; i++) ops->exchange(&ctx, src, dst);

        double *t_loc = xmalloc((size_t)cfg.reps * sizeof(double));
        for (int i = 0; i < cfg.reps; i++) {
            if (fbuf) flush_cache(fbuf, fn);
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            ops->exchange(&ctx, src, dst);
            t_loc[i] = MPI_Wtime() - t0;
        }

        double *t_max = (rank == 0) ? xmalloc((size_t)cfg.reps * sizeof(double)) : NULL;
        MPI_Reduce(t_loc, t_max, cfg.reps, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        double moved = ops->moved_bytes(&ctx), moved_all = 0.0;
        MPI_Reduce(&moved, &moved_all, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            BenchRow row = {
                .P = P, .nodes = nodes, .ranks_per_node = rpn, .Pr = ctx.Pr, .Pc = ctx.Pc,
                .pinning = pin, .cpus = cpus, .moved_bytes = moved_all, .setup_s = t_setup,
                .t = summary_compute(t_max, cfg.reps),
            };
            csv_append(&cfg, ops, &row);
        }
        free(t_max);
        free(t_loc);
        free(fbuf);
    }

    ops->teardown(&ctx);
    free(src);
    free(dst);
    MPI_Finalize();
    return wrong_all ? 1 : 0;
}
