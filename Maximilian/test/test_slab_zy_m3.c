/**
 * test_slab_zy_m3.c - Korrektheitstest und Benchmark fuer exp_slab_zy_m3.c
 *
 * Dieses Programm ruft die Funktionen des Kerns auf (slabzy_plan_create,
 * slabzy_exchange, slabzy_alloc) und uebernimmt alles, was NICHT zum Kern
 * gehoert:
 *
 *   1. CHECK  : Quelle mit Referenzwerten fuellen, Ziel vergiften, einmal
 *               austauschen, jedes Zielelement vergleichen.
 *   2. BENCH  : Aufwaermen, dann `reps` gemessene Austausche.
 *
 * ---------------------------------------------------------------------------
 *  Messmethodik
 * ---------------------------------------------------------------------------
 *  - Vor jeder Messung MPI_Barrier -> alle starten naeherungsweise gleichzeitig.
 *  - Jeder Rang misst seine Zeit; pro Wiederholung zaehlt das MAXIMUM ueber alle
 *    Raenge (der Austausch ist erst fertig, wenn der letzte fertig ist).
 *  - Ueber die Wiederholungen: Min / Median / Mittel / Max / Stdabw. Der Median
 *    ist die Hauptkennzahl (robust gegen Ausreisser).
 *  - (max - min) ueber Raenge pro Wiederholung = grobes Mass fuer
 *    Ungleichgewicht / Synchronisationswartezeit ("imb").
 *  - Die einmalige Typ-Erzeugung wird getrennt als "setup" gemessen und NICHT in
 *    die Austauschzeit eingerechnet.
 *
 * Exit-Code != 0, wenn die Korrektheitspruefung fehlschlaegt.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "exp_slab_zy_m3.h"
#include "test_helpers.h"

static volatile double g_sink; /* verhindert, dass der Compiler den Flush wegoptimiert */

/** Schreibt den Puffer durch (jede Cache-Line einmal), um Caches zu leeren. */
static void flush_cache(double *buf, size_t n)
{
    for (size_t i = 0; i < n; i += 8) buf[i] += 1.0; /* 8 doubles = 64 Byte */
    g_sink = buf[0];
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    /* ---- Konfiguration --------------------------------------------------- */
    TestConfig cfg;
    tcfg_defaults(&cfg);
    const int pr = tcfg_parse(&cfg, argc, argv, rank);
    if (pr != 0) {
        MPI_Finalize();
        return pr > 0 ? 0 : 2;
    }

    /* ---- Platzierung: ein "multinode"-Lauf auf einer Maschine waere ein
     *      stiller Messfehler, daher optional hart pruefen. ----------------- */
    const int nodes = count_nodes(MPI_COMM_WORLD);
    if (cfg.expect_nodes > 0 && nodes != cfg.expect_nodes)
        test_fatal("Erwartet %d Knoten, tatsaechlich %d. Platzierung/Hostfile pruefen.",
                   cfg.expect_nodes, nodes);

    /* ---- Geometrie, Plan, Puffer (alles aus dem Kern) -------------------- */
    SlabZY g;
    slabzy_init(&g, cfg.nx, cfg.ny, cfg.nz, P, rank);

    if (rank == 0) { /* Kopfzeile; run_tests.sh prueft daran, dass P Raenge laufen */
        printf("=== slab z->y | M3_alltoallw | P=%d, Knoten=%d, Gitter 1x%d | %ldx%ldx%ld ===\n",
               P, nodes, P, cfg.nx, cfg.ny, cfg.nz);
        if (P > cfg.nz || P > cfg.ny)
            printf("Hinweis: P > Nz oder P > Ny -> einige Raenge sind leer.\n");
    }

    MPI_Barrier(MPI_COMM_WORLD);
    const double ts0 = MPI_Wtime();
    SlabZYPlan plan;
    if (slabzy_plan_create(&g, MPI_COMM_WORLD, &plan) != 0)
        test_fatal("Lokaler Puffer > 2 GiB (int-Offsets in MPI_Alltoallw). "
                   "Mehr Prozesse verwenden oder Tensor verkleinern.");
    const double t_setup_local = MPI_Wtime() - ts0;
    double t_setup = 0.0;
    MPI_Reduce(&t_setup_local, &t_setup, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    double *src = slabzy_alloc(slabzy_src_elems(&g) * sizeof(double));
    double *dst = slabzy_alloc(slabzy_dst_elems(&g) * sizeof(double));
    slabzy_fill_src(&g, src);
    slabzy_poison_dst(&g, dst);

    int check_failed = 0;

    /* ---- 1. CHECK -------------------------------------------------------- */
    if (cfg.do_check) {
        slabzy_exchange(&plan, src, dst);
        long err_local = slabzy_verify_dst(&g, dst), err_total = 0;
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
            flush_buf = slabzy_alloc(flush_elems * sizeof(double));
            memset(flush_buf, 0, flush_elems * sizeof(double));
        }

        for (int i = 0; i < cfg.warmup; i++) slabzy_exchange(&plan, src, dst);

        double *t_loc = malloc((size_t)cfg.reps * sizeof(double));
        if (!t_loc) test_fatal("malloc fehlgeschlagen");
        for (int i = 0; i < cfg.reps; i++) {
            if (flush_buf) flush_cache(flush_buf, flush_elems); /* ausserhalb der Zeitmessung */
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            slabzy_exchange(&plan, src, dst);
            t_loc[i] = MPI_Wtime() - t0;
        }

        /* Pro Wiederholung: langsamster (MAX) und schnellster (MIN) Rang. */
        double *t_max = NULL, *t_min = NULL, *t_imb = NULL;
        if (rank == 0) {
            t_max = malloc((size_t)cfg.reps * sizeof(double));
            t_min = malloc((size_t)cfg.reps * sizeof(double));
            t_imb = malloc((size_t)cfg.reps * sizeof(double));
            if (!t_max || !t_min || !t_imb) test_fatal("malloc fehlgeschlagen");
        }
        MPI_Reduce(t_loc, t_max, cfg.reps, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(t_loc, t_min, cfg.reps, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);

        double moved_local = slabzy_bytes_sent_offrank(&g), moved_total = 0.0;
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

    slabzy_plan_destroy(&plan);
    free(src);
    free(dst);
    MPI_Finalize();
    return check_failed ? 1 : 0;
}
