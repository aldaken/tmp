#ifndef DJORDJE_COMMON_H
#define DJORDJE_COMMON_H

#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// TODO: vatsal uses complex double (16B), the google sheet says double (8B)
typedef double elem_t;
#define MPI_ELEM_TYPE MPI_DOUBLE
// MPI tag for point-to-point sends (used by M2)
#define TAG_DATA 100

// defaults from google sheet: 50 timed runs, 10 warm-up
struct RunConfig {
    int N;
    int iterations;
    int warmup;
    bool verify;
    bool verbose;
    const char *id;        /* row id, e.g. "P11" */
    const char *csv;       /* append one line per run */
    const char *raw;       /* append every iteration (optional) */
    const char *placement; /* free-form, e.g. "1node" (recorded in CSV) */
} defaultConfig = {256, 50, 10, true, false, "", NULL, NULL, ""};

static inline struct RunConfig parse_input(int argc, char **argv, bool may_print) {
    struct RunConfig config = defaultConfig;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-N") && i + 1 < argc)
            config.N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-iter") && i + 1 < argc)
            config.iterations = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-warmup") && i + 1 < argc)
            config.warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-check"))
            config.verify = true;
        else if (!strcmp(argv[i], "-no-check"))
            config.verify = false;
        else if (!strcmp(argv[i], "-v"))
            config.verbose = true;
        else if (!strcmp(argv[i], "--id") && i + 1 < argc)
            config.id = argv[++i];
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc)
            config.csv = argv[++i];
        else if (!strcmp(argv[i], "--raw") && i + 1 < argc)
            config.raw = argv[++i];
        else if (!strcmp(argv[i], "--placement") && i + 1 < argc)
            config.placement = argv[++i];
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            if (may_print)
                printf("Usage: %s [-N n] [-iter n] [-warmup n] [-check|-no-check] [-v]\n"
                       "       [--id row] [--csv path] [--raw path] [--placement str]\n",
                       argv[0]);
            MPI_Finalize();
            exit(1);
        }
    }
    return config;
}

// sorting comparator
static inline int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// compute median for doubles
static inline double compute_median(double *arr, int n) {
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    if (!tmp)
        return 0.0;
    memcpy(tmp, arr, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double med = (n % 2 == 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return med;
}

// Median and 95% nonparametric CI of the median (Le Boudec; Hoefler & Belli).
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

/* Number of distinct nodes touched by `comm`.  Collective: every rank must call.
 * The return value is only meaningful on rank 0. */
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

/* Reduce every iteration of every phase across ranks (slowest rank wins per
 * iteration, as Leo's redist.c does), then on rank 0 compute median + 95% CI
 * of the median per phase.  Also writes the optional --raw file.  med/lo/hi
 * are ordered [pack, exchange, unpack, total]. */
static inline void finalize_timing(const struct RunConfig *c,
                                   const char *case_name, const char *method_name,
                                   int P, int N,
                                   const double *t[4], MPI_Comm comm,
                                   double med[4], double lo[4], double hi[4]) {
    int iterations = c->iterations;
    double *tmax[4];
    for (int k = 0; k < 4; k++) {
        tmax[k] = (double *)malloc((size_t)iterations * sizeof(double));
        MPI_Reduce(t[k], tmax[k], iterations, MPI_DOUBLE, MPI_MAX, 0, comm);
    }

    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
        double *col = (double *)malloc((size_t)iterations * sizeof(double));
        for (int k = 0; k < 4; k++) {
            memcpy(col, tmax[k], (size_t)iterations * sizeof(double));
            median_ci(col, iterations, &med[k], &lo[k], &hi[k]);
        }
        free(col);

        if (c->raw && c->raw[0]) {
            FILE *f = fopen(c->raw, "a");
            if (f) {
                for (int it = 0; it < iterations; it++)
                    fprintf(f, "%s,%s,%s,%d,%d,%d,%.3f,%.3f,%.3f,%.3f\n",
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

/* One CSV line in exactly the schema of leo/redist.c, so leo/plot.py can read
 * the output unchanged.  Called on rank 0 only. */
static inline void emit_csv(const struct RunConfig *c,
                            const char *case_name, const char *method_name,
                            int P, int N,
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
             "%s,%s,%s,%d,%d,%s,%s,%s,%s,%d,"
             "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%ld,%ld,%s,%s,%s,%s\n",
             c->id && c->id[0] ? c->id : "?",
             case_name, method_name, N, P,
             from_grid, to_grid, placement ? placement : "",
             nodes_str, c->iterations,
             med[0], med[1], med[2], med[3],
             lo[3], hi[3], lo[1], hi[1],
             max_bytes_per_rank, max_msgs_per_rank,
             correct ? "yes" : "NO", "cpu", host, job ? job : "");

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

// ground-truth value for any position (z, y, x) in an NxNxN tensor
// -> each coordinate contains unique scalar (makes checking easier)
static inline elem_t expected_val(int z, int y, int x, int N) {
    return (elem_t)((long long)z * N * N + (long long)y * N + x);
}

/**
 * sqrt(P) x sqrt(P) process grid
 *
 * rank = row * Q + col,   row ∈ [0, Q),   col ∈ [0, Q)
 * L    = N / Q             local extent per cut dimension
 * @returns 0 on success, -1 if P is not a perfect square or Q does not divide N evenly
 */
static inline int grid_params(int rank, int size, int N, int *Q_out, int *L_out, int *row_out, int *col_out) {
    int Q = (int)round(sqrt((double)size));
    if (Q * Q != size || N % Q != 0)
        return -1;
    *Q_out = Q;
    *L_out = N / Q;
    *row_out = rank / Q;
    *col_out = rank % Q;
    return 0;
}

/**
 * Y-pencil & Z-pencil memory layouts
 * Both are [L][N][L] in memory with x innermost; only the middle axis differs:
 * - Y-pencil   buf[z_l][y][x_l]     z in [row*L, (row+1)*L),  y full
 * - Z-pencil   buf[y_l][z][x_l]     y in [row*L, (row+1)*L),  z full
 *
 * Flat index: first*N*L + second*L + x_l.
 * x is [col*L, (col+1)*L) on every rank in this column, so it never moves.
 */
static inline void init_y_pencil(elem_t *buf, int row, int col, int L, int N) {
    for (int z_l = 0; z_l < L; z_l++) {
        int gz = row * L + z_l;
        for (int gy = 0; gy < N; gy++) {
            for (int x_l = 0; x_l < L; x_l++) {
                buf[(size_t)z_l * N * L + gy * L + x_l] =
                    expected_val(gz, gy, col * L + x_l, N);
            }
        }
    }
}

// returns number of local mismatches
static inline int verify_z_pencil(const elem_t *buf, int row, int col, int L,
                                  int N, bool verbose) {
    int errs = 0;
    for (int y_l = 0; y_l < L; y_l++) {
        int gy = row * L + y_l;
        for (int gz = 0; gz < N; gz++) {
            for (int x_l = 0; x_l < L; x_l++) {
                elem_t got = buf[(size_t)y_l * N * L + gz * L + x_l];
                elem_t exp = expected_val(gz, gy, col * L + x_l, N);
                if (got != exp) {
                    errs++;
                    if (errs <= 5 && verbose)
                        fprintf(stderr,
                                "[row=%d col=%d] Mismatch at (z=%d, y=%d, x=%d): "
                                "got %.0f expected %.0f\n",
                                row, col, gz, gy, col * L + x_l, (double)got, (double)exp);
                }
            }
        }
    }
    return errs;
}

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

// block_params: get cube-root grid info
static inline int block_params(int rank, int size, int N,
                               int *Q_out, int *B_out, int *Sz_out,
                               int *rx_out, int *ry_out, int *rz_out) {
    int Q = (int)round(cbrt((double)size));
    if (Q * Q * Q != size || N % Q != 0 || N % size != 0)
        return -1;
    *Q_out = Q;
    *B_out = N / Q;     // block extent per dimension
    *Sz_out = N / size; // z-slab extent per rank
    int Q2 = Q * Q;
    *rx_out = rank / Q2;
    *ry_out = (rank / Q) % Q;
    *rz_out = rank % Q;
    return 0;
}

// Initialize 3D block source buffer
// Storage: [B][B][B], index z_l*B*B + y_l*B + x_l
static inline void init_block(elem_t *buf,
                              int rx, int ry, int rz, int B, int N) {
    for (int z_l = 0; z_l < B; z_l++) {
        int gz = rz * B + z_l;
        for (int y_l = 0; y_l < B; y_l++) {
            int gy = ry * B + y_l;
            for (int x_l = 0; x_l < B; x_l++) {
                buf[(size_t)z_l * B * B + y_l * B + x_l] =
                    expected_val(gz, gy, rx * B + x_l, N);
            }
        }
    }
}

// Verify Z-slab target buffer for rank r
// Storage: [Sz][N][N], index z_l*N*N + y*N + x
static inline int verify_z_slab(const elem_t *buf,
                                int rank, int Sz, int N, bool verbose) {
    int errs = 0;
    for (int z_l = 0; z_l < Sz; z_l++) {
        int gz = rank * Sz + z_l;
        for (int gy = 0; gy < N; gy++) {
            for (int gx = 0; gx < N; gx++) {
                elem_t got = buf[(size_t)z_l * N * N + gy * N + gx];
                elem_t exp = expected_val(gz, gy, gx, N);
                if (got != exp) {
                    errs++;
                    if (errs <= 5 && verbose)
                        fprintf(stderr,
                                "[Rank %d] Mismatch at (z=%d,y=%d,x=%d): got %.0f expected %.0f\n",
                                rank, gz, gy, gx, (double)got, (double)exp);
                }
            }
        }
    }
    return errs;
}

#endif