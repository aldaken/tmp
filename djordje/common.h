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
} defaultConfig = {256, 50, 10, true, false};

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
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            if (may_print)
                printf("Usage: %s [-N n] [-iter n] [-warmup n] [-check|-no-check] [-v]\n",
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