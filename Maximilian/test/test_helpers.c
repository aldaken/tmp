/**
 * test_helpers.c - Implementierung der Hilfsfunktionen fuer Test/Benchmark
 * (siehe test_helpers.h)
 */
#include "test_helpers.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void test_fatal(const char *fmt, ...)
{
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "[FEHLER, Rank %d] ", rank);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

void tcfg_defaults(TestConfig *c)
{
    c->nx = c->ny = c->nz = 64;
    c->reps = 20;
    c->warmup = 3;
    c->flush_mb = 0;
    c->expect_nodes = 0;
    c->do_check = 1;
    c->do_bench = 1;
}

static void print_usage(const char *prog)
{
    printf(
        "Aufruf: mpirun -n P %s [Optionen]\n"
        "\n"
        "  --shape NXxNYxNZ   globale Tensorform (x = schnellste Achse)\n"
        "  --check-only       nur Korrektheitspruefung, keine Zeitmessung\n"
        "  --bench-only       nur Zeitmessung, keine Korrektheitspruefung\n"
        "  --reps N           gemessene Wiederholungen            (Standard 20)\n"
        "  --warmup N         Aufwaermlaeufe                      (Standard 3)\n"
        "  --flush-mb N       vor jeder Messung N MiB durchschreiben (kalter Cache)\n"
        "  --expect-nodes N   Abbruch, falls nicht genau N Knoten beteiligt sind\n"
        "  -h, --help         diese Hilfe\n",
        prog);
}

static int arg_error(int rank, const char *msg, const char *what)
{
    if (rank == 0) fprintf(stderr, "[Argumentfehler] %s: %s\n", msg, what);
    return -1;
}

int tcfg_parse(TestConfig *c, int argc, char **argv, int rank)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const int has_val = (i + 1 < argc);

        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            if (rank == 0) print_usage(argv[0]);
            return 1;
        } else if (!strcmp(a, "--check-only")) {
            c->do_bench = 0;
        } else if (!strcmp(a, "--bench-only")) {
            c->do_check = 0;
        } else if (!strcmp(a, "--shape")) {
            if (!has_val || sscanf(argv[++i], "%ldx%ldx%ld", &c->nx, &c->ny, &c->nz) != 3)
                return arg_error(rank, "ungueltige Form (erwartet NXxNYxNZ)", a);
        } else if (!strcmp(a, "--reps")) {
            if (!has_val) return arg_error(rank, "Wert fehlt", a);
            c->reps = atoi(argv[++i]);
        } else if (!strcmp(a, "--warmup")) {
            if (!has_val) return arg_error(rank, "Wert fehlt", a);
            c->warmup = atoi(argv[++i]);
        } else if (!strcmp(a, "--flush-mb")) {
            if (!has_val) return arg_error(rank, "Wert fehlt", a);
            c->flush_mb = atoi(argv[++i]);
        } else if (!strcmp(a, "--expect-nodes")) {
            if (!has_val) return arg_error(rank, "Wert fehlt", a);
            c->expect_nodes = atoi(argv[++i]);
        } else {
            return arg_error(rank, "unbekannte Option", a);
        }
    }
    if (c->nx < 1 || c->ny < 1 || c->nz < 1)
        return arg_error(rank, "alle Achsenlaengen muessen >= 1 sein", "--shape");
    if (c->reps < 1 || c->warmup < 0 || c->flush_mb < 0 || c->expect_nodes < 0)
        return arg_error(rank, "ungueltiger Zahlenwert", "--reps/--warmup/--flush-mb/--expect-nodes");
    return 0;
}

/**
 * Unique reference value for the element with global index (x, y, z):
 * linearized index + 1 (0.0 is never a valid value). double represents
 * integers up to 2^53 exactly -> no rounding problem.
 */
static inline double ref_value(long x, long y, long z, long Nx, long Ny)
{
    return (double)((z * Ny + y) * Nx + x) + 1.0;
}

void slabzy_fill_src(const SlabZY *g, double *src)
{
    for (long zl = 0; zl < g->nz_loc; zl++) {
        const long z = g->z0 + zl;
        for (long y = 0; y < g->Ny; y++) {
            double *row = src + ((size_t)zl * g->Ny + y) * g->Nx;
            for (long x = 0; x < g->Nx; x++) row[x] = ref_value(x, y, z, g->Nx, g->Ny);
        }
    }
}

void slabzy_poison_dst(const SlabZY *g, double *dst)
{
    const size_t n = slabzy_dst_elems(g);
    for (size_t i = 0; i < n; i++) dst[i] = -1.0;
}

long slabzy_verify_dst(const SlabZY *g, const double *dst)
{
    long errors = 0;
    for (long z = 0; z < g->Nz; z++) {
        for (long yl = 0; yl < g->ny_loc; yl++) {
            const long y = g->y0 + yl;
            const double *row = dst + ((size_t)z * g->ny_loc + yl) * g->Nx;
            for (long x = 0; x < g->Nx; x++)
                if (row[x] != ref_value(x, y, z, g->Nx, g->Ny)) errors++;
        }
    }
    return errors;
}

double slabzy_bytes_sent_offrank(const SlabZY *g)
{
    /* An Rang q (q != rank) gehen nz_loc * ny_q * Nx Elemente; die Summe der
     * ny_q ueber alle q != rank ist Ny - ny_loc. */
    return (double)g->nz_loc * (double)(g->Ny - g->ny_loc) * (double)g->Nx * (double)sizeof(double);
}

/* statistics*/
static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

Stats stats_compute(const double *x, int n)
{
    Stats s = {0.0, 0.0, 0.0, 0.0, 0.0};
    if (n <= 0) return s;

    double *tmp = malloc((size_t)n * sizeof(double));
    if (!tmp) test_fatal("malloc in stats_compute fehlgeschlagen");
    memcpy(tmp, x, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);

    s.min    = tmp[0];
    s.max    = tmp[n - 1];
    s.median = (n % 2) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);

    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    s.mean = sum / n;

    double var = 0.0;
    for (int i = 0; i < n; i++) var += (x[i] - s.mean) * (x[i] - s.mean);
    s.stddev = (n > 1) ? sqrt(var / (n - 1)) : 0.0;

    free(tmp);
    return s;
}

int count_nodes(MPI_Comm comm)
{
    /* Ranks that share memory (= same node) end up in the same "node"
     * group; within each group, only its rank 0 is counted. */
    MPI_Comm node;
    int node_rank, is_leader, total;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &node_rank);
    is_leader = (node_rank == 0);
    MPI_Allreduce(&is_leader, &total, 1, MPI_INT, MPI_SUM, comm);
    MPI_Comm_free(&node);
    return total;
}

void print_bench(const TestConfig *c, int P, int nodes, const Stats *t,
                 double t_imb_median, double t_setup,
                 double tensor_bytes, double moved_bytes)
{
    /* Bandwidths aggregated over all ranks, based on the median:
     *  moved : only data that leaves its rank (actual communication)
     *  tensor: the whole tensor, including the block that stays local      */
    const double bw_moved  = (t->median > 0.0) ? moved_bytes  / t->median / 1e9 : 0.0;
    const double bw_tensor = (t->median > 0.0) ? tensor_bytes / t->median / 1e9 : 0.0;

    printf("[bench] P=%d Knoten=%d | %ldx%ldx%ld = %.1f MiB | "
           "median %.4f ms  min %.4f ms  stddev %.4f ms  imb %.4f ms | setup %.4f ms | "
           "%.2f GB/s (moved)  %.2f GB/s (tensor) | reps=%d warmup=%d flush=%dMiB\n",
           P, nodes, c->nx, c->ny, c->nz, tensor_bytes / (1024.0 * 1024.0),
           t->median * 1e3, t->min * 1e3, t->stddev * 1e3, t_imb_median * 1e3, t_setup * 1e3,
           bw_moved, bw_tensor, c->reps, c->warmup, c->flush_mb);
    fflush(stdout);
}
