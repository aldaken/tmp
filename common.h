#ifndef DPHPC_COMMON_H
#define DPHPC_COMMON_H

#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAG_DATA 100

// Common CLI + timing config
struct RunConfig {
    long N;
    int iterations;
    int warmup;
    bool verify;
    bool verbose;
    bool help;
    const char *id;
    const char *csv;
    const char *raw;
    const char *placement;
    const char *backend;
};

// run option parsing
static inline struct RunConfig parse_input(int argc, char **argv) {
    struct RunConfig c = {256, 50, 10, true, false, false, "", NULL, NULL, "", "cpu"};
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-N") && i + 1 < argc)
            c.N = atol(argv[++i]);
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc)
            c.iterations = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup") && i + 1 < argc)
            c.warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-check"))
            c.verify = true;
        else if (!strcmp(argv[i], "-no-check"))
            c.verify = false;
        else if (!strcmp(argv[i], "-v"))
            c.verbose = true;
        else if (!strcmp(argv[i], "--id") && i + 1 < argc)
            c.id = argv[++i];
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc)
            c.csv = argv[++i];
        else if (!strcmp(argv[i], "--raw") && i + 1 < argc)
            c.raw = argv[++i];
        else if (!strcmp(argv[i], "--placement") && i + 1 < argc)
            c.placement = argv[++i];
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help"))
            c.help = true;
    }
    return c;
}

static inline int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Median and 95% nonparametric CI of the median (Hoefler & Belli 2015). */
static inline void median_ci(double *v, int n, double *med, double *lo, double *hi) {
    qsort(v, n, sizeof(double), cmp_double);
    *med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    int l = (int)floor((n - 1.96 * sqrt(n)) / 2.0);
    int h = (int)ceil(1 + (n + 1.96 * sqrt(n)) / 2.0);
    if (l < 1)
        l = 1;
    if (h > n)
        h = n;
    *lo = v[l - 1];
    *hi = v[h - 1];
}

static inline int count_nodes(MPI_Comm comm) {
    MPI_Comm shm;
    int shm_rank, is_leader, n_nodes = 0;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
    MPI_Comm_rank(shm, &shm_rank);
    is_leader = (shm_rank == 0);
    MPI_Reduce(&is_leader, &n_nodes, 1, MPI_INT, MPI_SUM, 0, comm);
    MPI_Comm_free(&shm);
    return n_nodes;
}

/* Reduce every iteration across ranks (slowest rank per iteration) and on
 * rank 0 compute median + 95% CI per phase.  Appends to --raw on rank 0.
 * med/lo/hi are ordered [pack, exchange, unpack, total]. */
static inline void finalize_timing(const struct RunConfig *c,
                                   const char *case_name, const char *method_name,
                                   int P, long N,
                                   const double *t[4], MPI_Comm comm,
                                   double med[4], double lo[4], double hi[4]) {
    int iters = c->iterations;
    double *tmax[4];
    for (int k = 0; k < 4; k++) {
        tmax[k] = (double *)malloc((size_t)iters * sizeof(double));
        MPI_Reduce(t[k], tmax[k], iters, MPI_DOUBLE, MPI_MAX, 0, comm);
    }
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        double *col = (double *)malloc((size_t)iters * sizeof(double));
        for (int k = 0; k < 4; k++) {
            memcpy(col, tmax[k], (size_t)iters * sizeof(double));
            median_ci(col, iters, &med[k], &lo[k], &hi[k]);
        }
        free(col);
        if (c->raw && c->raw[0]) {
            FILE *f = fopen(c->raw, "a");
            if (f) {
                for (int it = 0; it < iters; it++)
                    fprintf(f, "%s,%s,%s,%ld,%d,%d,%.3f,%.3f,%.3f,%.3f\n",
                            c->id && c->id[0] ? c->id : "?",
                            case_name, method_name, N, P, it,
                            tmax[0][it], tmax[1][it], tmax[2][it], tmax[3][it]);
                fclose(f);
            }
        }
    }
    for (int k = 0; k < 4; k++)
        free(tmax[k]);
}

/* One CSV line, column-for-column identical to leo/redist.c's current output
 * so leo/plot.py reads every benchmark's CSV unchanged.  Rank 0 only. */
static inline void emit_csv(const struct RunConfig *c,
                            const char *case_name, const char *method_name,
                            int P, long N,
                            const char *from_grid, const char *to_grid,
                            const char *placement, int nodes,
                            const double med[4], const double lo[4], const double hi[4],
                            long max_bytes_per_rank, long max_msgs_per_rank,
                            bool correct) {
    char host[MPI_MAX_PROCESSOR_NAME + 1] = "";
    int hlen = 0;
    MPI_Get_processor_name(host, &hlen);
    host[strcspn(host, ".")] = 0;
    const char *job = getenv("SLURM_JOB_ID");

    char nodes_str[16];
    snprintf(nodes_str, sizeof nodes_str, "%d", nodes);

    static const char *header =
        "id,case,method,N,P,from_grid,to_grid,placement,nodes,iters,"
        "pack_us,exchange_us,unpack_us,total_us,total_ci_lo_us,total_ci_hi_us,"
        "exchange_ci_lo_us,exchange_ci_hi_us,max_bytes_per_rank,max_msgs_per_rank,"
        "correct,backend,host,job\n";

    char line[1024];
    snprintf(line, sizeof line,
             "%s,%s,%s,%ld,%d,%s,%s,%s,%s,%d,"
             "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%ld,%ld,%s,%s,%s,%s\n",
             c->id && c->id[0] ? c->id : "?",
             case_name, method_name, N, P,
             from_grid, to_grid, placement ? placement : "",
             nodes_str, c->iterations,
             med[0], med[1], med[2], med[3],
             lo[3], hi[3], lo[1], hi[1],
             max_bytes_per_rank, max_msgs_per_rank,
             correct ? "yes" : "NO", c->backend && c->backend[0] ? c->backend : "cpu",
             host, job ? job : "");

    if (c->csv && c->csv[0]) {
        FILE *f = fopen(c->csv, "r");
        int fresh = (f == NULL);
        if (f)
            fclose(f);
        f = fopen(c->csv, "a");
        if (f) {
            if (fresh)
                fputs(header, f);
            fputs(line, f);
            fclose(f);
        } else {
            fprintf(stderr, "warning: cannot open %s for append\n", c->csv);
        }
    }
    fputs(header, stdout);
    fputs(line, stdout);
}

/* Ground-truth value for position (z, y, x) in an NxNxN tensor.  Returns
 * double; callers assign to their own elem_t and let the conversion happen. */
static inline double expected_val(int z, int y, int x, int N) {
    return (double)((long long)z * N * N + (long long)y * N + x);
}

/* Sum local error counts, print PASS/FAIL on rank 0, return whether it passed.
 * The return value is only correct on rank 0 (only rank 0 gets `total`). */
static inline bool check_and_report(int local_errs, int rank, MPI_Comm comm) {
    int total = 0;
    MPI_Reduce(&local_errs, &total, 1, MPI_INT, MPI_SUM, 0, comm);
    if (rank == 0) {
        if (total == 0)
            printf("[Verification] PASSED: all redistributed values correct\n");
        else
            printf("[Verification] FAILED: %d mismatches across all ranks\n", total);
    }
    return total == 0;
}

#endif