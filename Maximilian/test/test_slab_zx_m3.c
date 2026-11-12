/**
 * test_slab_zx_m3.c - correctness check and benchmark for exp_slab_zx_m3.c
 *
 * Same structure as test_slab_zy_m3.c, but for the z-slab -> x-slab exchange.
 * The four data helpers are defined here instead of in test_helpers.c, because
 * they depend on the destination layout: the destination of this experiment is
 * [Nz][Ny][nx_loc], not [Nz][ny_loc][Nx]. Everything that does not depend on
 * the layout (command line, statistics, node count, output) comes from
 * test_helpers.h unchanged.
 *
 *   1. CHECK : fill the source with reference values, poison the destination,
 *              exchange once, compare every destination element.
 *   2. BENCH : warm up, then `reps` measured exchanges.
 *
 * ---------------------------------------------------------------------------
 *  Measurement method
 * ---------------------------------------------------------------------------
 *  - MPI_Barrier before every measurement -> all ranks start at roughly the
 *    same time.
 *  - Every rank measures its own time; per repetition the MAXIMUM over all
 *    ranks counts (the exchange is finished when the last rank is finished).
 *  - Over the repetitions: min / median / mean / max / stddev. The median is
 *    the main figure (robust against outliers).
 *  - (max - min) over the ranks per repetition = rough measure of imbalance /
 *    synchronisation waiting time ("imb").
 *  - The one-time datatype creation is measured separately as "setup" and is
 *    NOT part of the exchange time.
 *
 * Exit code != 0 if the correctness check fails.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "exp_slab.h"
#include "test_helpers.h"

static volatile double g_sink; /* keeps the compiler from optimising the flush away */

/** Writes through the buffer (every cache line once) to evict the caches. */
static void flush_cache(double *buf, size_t n)
{
    for (size_t i = 0; i < n; i += 8) buf[i] += 1.0; /* 8 doubles = 64 bytes */
    g_sink = buf[0];
}

/* ========================================================================= */
/*  Reference data and verification (z -> x layout)                          */
/* ========================================================================= */

/**
 * Unique reference value for the element with global index (x, y, z):
 * linearised index + 1 (0.0 is never a valid value). A double represents
 * integers up to 2^53 exactly -> no rounding problem.
 */
static inline double ref_value(long x, long y, long z, long Nx, long Ny)
{
    return (double)((z * Ny + y) * Nx + x) + 1.0;
}

/** Source z-slab [nz_loc][Ny][Nx]. */
static void zx_fill_src(const Slab *g, double *src)
{
    for (long zl = 0; zl < g->nz_loc; zl++) {
        const long z = g->z0 + zl;
        for (long y = 0; y < g->Ny; y++) {
            double *row = src + ((size_t)zl * g->Ny + y) * g->Nx;
            for (long x = 0; x < g->Nx; x++) row[x] = ref_value(x, y, z, g->Nx, g->Ny);
        }
    }
}

static void zx_poison_dst(const Slab *g, double *dst)
{
    const size_t n = slabzx_dst_elems(g);
    for (size_t i = 0; i < n; i++) dst[i] = -1.0;
}

/** Destination x-slab [Nz][Ny][nx_loc]; x0/nx_loc are the Slab destination fields. */
static long zx_verify_dst(const Slab *g, const double *dst)
{
    const long x0 = g->y0, nx_loc = g->ny_loc;
    long errors = 0;
    for (long z = 0; z < g->Nz; z++) {
        for (long y = 0; y < g->Ny; y++) {
            const double *row = dst + ((size_t)z * g->Ny + y) * nx_loc;
            for (long xl = 0; xl < nx_loc; xl++)
                if (row[xl] != ref_value(x0 + xl, y, z, g->Nx, g->Ny)) errors++;
        }
    }
    return errors;
}

/** Bytes this rank sends to OTHER ranks. */
static double zx_bytes_sent_offrank(const Slab *g)
{
    /* Rank q (q != rank) receives nz_loc * Ny * nx_q elements; the sum of the
     * nx_q over all q != rank is Nx - nx_loc. */
    return (double)g->nz_loc * (double)g->Ny * (double)(g->Nx - g->ny_loc)
           * (double)sizeof(double);
}

/* ========================================================================= */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    /* ---- configuration --------------------------------------------------- */
    TestConfig cfg;
    tcfg_defaults(&cfg);
    const int pr = tcfg_parse(&cfg, argc, argv, rank);
    if (pr != 0) {
        MPI_Finalize();
        return pr > 0 ? 0 : 2;
    }

    /* ---- placement: a "multinode" run on a single machine would be a silent
     *      measurement error, so check it on request. ----------------------- */
    const int nodes = count_nodes(MPI_COMM_WORLD);
    if (cfg.expect_nodes > 0 && nodes != cfg.expect_nodes)
        test_fatal("Erwartet %d Knoten, tatsaechlich %d. Platzierung/Hostfile pruefen.",
                   cfg.expect_nodes, nodes);

    /* ---- geometry, plan, buffers (all from the core) --------------------- */
    Slab g;
    slabzy_init(&g, cfg.nx, cfg.ny, cfg.nz, P, rank);

    if (rank == 0) { /* header; run_tests.sh uses it to verify that P ranks run */
        printf("=== slab z->x | M3_alltoallw | P=%d, Knoten=%d, Gitter 1x%d | %ldx%ldx%ld ===\n",
               P, nodes, P, cfg.nx, cfg.ny, cfg.nz);
        if (P > cfg.nz || P > cfg.nx)
            printf("Hinweis: P > Nz oder P > Nx -> einige Raenge sind leer.\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double ts0 = MPI_Wtime();
    ExchangePlan plan;
    if (slabzx_plan_create(&g, MPI_COMM_WORLD, &plan) != 0)
        test_fatal("Lokaler Puffer > 2 GiB (int-Offsets in MPI_Alltoallw). "
                   "Mehr Prozesse verwenden oder Tensor verkleinern.");
    const double t_setup_local = MPI_Wtime() - ts0;
    double t_setup = 0.0;
    MPI_Reduce(&t_setup_local, &t_setup, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double *src = slab_alloc(slabzx_src_elems(&g) * sizeof(double));
    double *dst = slab_alloc(slabzx_dst_elems(&g) * sizeof(double));
    zx_fill_src(&g, src);
    zx_poison_dst(&g, dst);

    int check_failed = 0;

    /* ---- 1. CHECK -------------------------------------------------------- */
    if (cfg.do_check) {
        slab_exchange(&plan, src, dst);
        long err_local = zx_verify_dst(&g, dst), err_total = 0;
        MPI_Allreduce(&err_local, &err_total, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
        check_failed = (err_total != 0);
        if (rank == 0) {
            if (check_failed) printf("[check] FAIL: %ld falsche Elemente\n", err_total);
            else              printf("[check] ok\n");
            fflush(stdout);
        }
    }

    /* ---- 2. BENCH -------------------------------------------------------- */
    if (cfg.do_bench) {
        double *flush_buf = NULL;
        size_t flush_elems = 0;
        if (cfg.flush_mb > 0) {
            flush_elems = (size_t)cfg.flush_mb * 1024 * 1024 / sizeof(double);
            flush_buf = slab_alloc(flush_elems * sizeof(double));
            memset(flush_buf, 0, flush_elems * sizeof(double));
        }

        for (int i = 0; i < cfg.warmup; i++) slab_exchange(&plan, src, dst);

        double *t_loc = malloc((size_t)cfg.reps * sizeof(double));
        if (!t_loc) test_fatal("malloc fehlgeschlagen");
        for (int i = 0; i < cfg.reps; i++) {
            if (flush_buf) flush_cache(flush_buf, flush_elems); /* outside the timing */
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            slab_exchange(&plan, src, dst);
            t_loc[i] = MPI_Wtime() - t0;
        }

        /* Per repetition: slowest (MAX) and fastest (MIN) rank. */
        double *t_max = NULL, *t_min = NULL, *t_imb = NULL;
        if (rank == 0) {
            t_max = malloc((size_t)cfg.reps * sizeof(double));
            t_min = malloc((size_t)cfg.reps * sizeof(double));
            t_imb = malloc((size_t)cfg.reps * sizeof(double));
            if (!t_max || !t_min || !t_imb) test_fatal("malloc fehlgeschlagen");
        }
        MPI_Reduce(t_loc, t_max, cfg.reps, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(t_loc, t_min, cfg.reps, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

        double moved_local = zx_bytes_sent_offrank(&g), moved_total = 0.0;
        MPI_Reduce(&moved_local, &moved_total, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            for (int i = 0; i < cfg.reps; i++) t_imb[i] = t_max[i] - t_min[i];
            const Stats st = stats_compute(t_max, cfg.reps);
            const double imb = stats_compute(t_imb, cfg.reps).median;
            const double tensor_bytes = (double)cfg.nx * cfg.ny * cfg.nz * sizeof(double);
            print_bench(&cfg, P, nodes, &st, imb, t_setup, tensor_bytes, moved_total);
        }
        free(t_max); free(t_min); free(t_imb); free(t_loc); free(flush_buf);
    }

    plan_destroy(&plan);
    free(src);
    free(dst);
    MPI_Finalize();
    return check_failed ? 1 : 0;
}
