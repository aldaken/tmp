#ifndef COMMON_H
#define COMMON_H

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>
#include <math.h>

/* Data element type - double precision float (8 bytes) */
typedef double elem_t;
#define MPI_ELEM_TYPE MPI_DOUBLE

/* MPI communication tag */
#define TAG_DATA 100

/* Comparison function for sorting doubles (for median calculation) */
static inline int compare_doubles(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

/* Compute median of an array of doubles */
static inline double compute_median(double *arr, int n) {
    double *tmp = (double *)malloc(n * sizeof(double));
    if (!tmp) return 0.0;
    memcpy(tmp, arr, n * sizeof(double));
    qsort(tmp, n, sizeof(double), compare_doubles);
    double med;
    if (n % 2 == 1) {
        med = tmp[n / 2];
    } else {
        med = 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    }
    free(tmp);
    return med;
}

/* Expected test tensor value for verification: unique scalar at global (z, y, x) */
static inline elem_t expected_val(int z, int y, int x, int N) {
    return (elem_t)((long long)z * N * N + (long long)y * N + x);
}

/* Helper to initialize local source slab (z-slab) with expected coordinates */
static inline void init_source_slab_z(elem_t *src_slab, int rank, int Z_local, int N) {
    for (int zl = 0; zl < Z_local; zl++) {
        int gz = rank * Z_local + zl;
        for (int gy = 0; gy < N; gy++) {
            for (int gx = 0; gx < N; gx++) {
                size_t idx = (size_t)zl * N * N + gy * N + gx;
                src_slab[idx] = expected_val(gz, gy, gx, N);
            }
        }
    }
}

/* Helper to verify target y-slab coordinates against expected tensor values */
static inline int verify_target_slab_y(const elem_t *dst_slab, int rank, int Y_local, int N, bool verbose) {
    int local_errors = 0;
    int my_gy_base = rank * Y_local;
    for (int gz = 0; gz < N; gz++) {
        for (int yl = 0; yl < Y_local; yl++) {
            int gy = my_gy_base + yl;
            for (int gx = 0; gx < N; gx++) {
                size_t idx = ((size_t)gz * Y_local + yl) * N + gx;
                elem_t expected = expected_val(gz, gy, gx, N);
                if (dst_slab[idx] != expected) {
                    local_errors++;
                    if (local_errors <= 5 && verbose) {
                        fprintf(stderr, "[Rank %d] Mismatch at (z=%d, y=%d, x=%d): got %f, expected %f\n",
                                rank, gz, gy, gx, dst_slab[idx], expected);
                    }
                }
            }
        }
    }
    return local_errors;
}

/* Check and print verification result across all ranks */
static inline bool check_and_report_verification(int local_errors, int rank, MPI_Comm comm) {
    int global_errors = 0;
    MPI_Reduce(&local_errors, &global_errors, 1, MPI_INT, MPI_SUM, 0, comm);
    if (rank == 0) {
        if (global_errors == 0) {
            printf("[Verification] PASSED: All redistributed values match expected tensor coordinates!\n");
        } else {
            printf("[Verification] FAILED: Total mismatches across all ranks = %d\n", global_errors);
        }
    }
    return global_errors == 0;
}

#endif /* COMMON_H */
