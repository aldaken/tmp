#ifndef DJORDJE_PENCIL_Y_TO_Z_H
#define DJORDJE_PENCIL_Y_TO_Z_H
#include <math.h>
#include <mpi.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../common.h"

typedef double _Complex elem_t;
#define MPI_ELEM_TYPE MPI_C_DOUBLE_COMPLEX

// layout helpers
static inline int grid_params(int rank, int size, int N, int *Q_out, int *L_out,
                              int *row_out, int *col_out) {
    int Q = (int)round(sqrt((double)size));
    if (Q * Q != size || N % Q != 0)
        return -1;
    *Q_out = Q;
    *L_out = N / Q;
    *row_out = rank / Q;
    *col_out = rank % Q;
    return 0;
}

static inline void init_y_pencil(elem_t *buf, int row, int col, int L, int N) {
    for (int z_l = 0; z_l < L; z_l++) {
        int gz = row * L + z_l;
        for (int gy = 0; gy < N; gy++)
            for (int x_l = 0; x_l < L; x_l++)
                buf[(size_t)z_l * N * L + gy * L + x_l] =
                    (elem_t)expected_val(gz, gy, col * L + x_l, N);
    }
}

static inline int verify_z_pencil(const elem_t *buf, int row, int col, int L,
                                  int N, bool verbose) {
    int errs = 0;
    for (int y_l = 0; y_l < L; y_l++) {
        int gy = row * L + y_l;
        for (int gz = 0; gz < N; gz++)
            for (int x_l = 0; x_l < L; x_l++) {
                elem_t got = buf[(size_t)y_l * N * L + gz * L + x_l];
                elem_t exp = (elem_t)expected_val(gz, gy, col * L + x_l, N);
                if (got != exp) {
                    errs++; /* verbose print unchanged */
                }
            }
    }
    return errs;
}

/* Shared implementation for P11/P12 (M1) and P13/P14 (M2):
 * y-pencils -> z-pencils on a sqrt(P) x sqrt(P) grid, column sub-communicator.
 * Only the exchange step differs between the two methods. */

typedef enum { Y2Z_M1,
               Y2Z_M2 } y2z_method_t;

static inline void pencil_y2z_pack(const elem_t *src, elem_t *send_buf,
                                   int Q, int L, int N, size_t block_vol) {
    for (int d = 0; d < Q; d++) {
        elem_t *dst = send_buf + (size_t)d * block_vol;
        for (int z_l = 0; z_l < L; z_l++) {
            for (int y_l = 0; y_l < L; y_l++) {
                int gy = d * L + y_l;
                memcpy(dst, src + (size_t)z_l * N * L + gy * L, L * sizeof(elem_t));
                dst += L;
            }
        }
    }
}

static inline void pencil_y2z_unpack(const elem_t *recv_buf, elem_t *dst,
                                     int Q, int L, int N, size_t block_vol) {
    for (int s = 0; s < Q; s++) {
        const elem_t *src = recv_buf + (size_t)s * block_vol;
        for (int z_l = 0; z_l < L; z_l++) {
            int gz = s * L + z_l;
            for (int y_l = 0; y_l < L; y_l++) {
                memcpy(dst + (size_t)y_l * N * L + gz * L, src, L * sizeof(elem_t));
                src += L;
            }
        }
    }
}

static inline void pencil_y2z_exchange_m2(elem_t *send_buf, elem_t *recv_buf,
                                          int Q, size_t block_vol,
                                          int my_col_rank, MPI_Comm col_comm) {
    MPI_Request *reqs = (MPI_Request *)malloc((size_t)(2 * (Q - 1)) * sizeof(MPI_Request));
    int nreqs = 0;
    for (int s = 0; s < Q; s++) {
        if (s == my_col_rank)
            continue;
        MPI_Irecv(recv_buf + (size_t)s * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                  s, TAG_DATA, col_comm, &reqs[nreqs++]);
    }
    for (int d = 0; d < Q; d++) {
        if (d == my_col_rank)
            continue;
        MPI_Isend(send_buf + (size_t)d * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                  d, TAG_DATA, col_comm, &reqs[nreqs++]);
    }
    memcpy(recv_buf + (size_t)my_col_rank * block_vol,
           send_buf + (size_t)my_col_rank * block_vol,
           block_vol * sizeof(elem_t));
    MPI_Waitall(nreqs, reqs, MPI_STATUSES_IGNORE);
    free(reqs);
}

static inline void pencil_y2z_exchange(y2z_method_t method,
                                       elem_t *send_buf, elem_t *recv_buf,
                                       int Q, size_t block_vol,
                                       int my_col_rank, MPI_Comm col_comm) {
    if (method == Y2Z_M1)
        MPI_Alltoall(send_buf, (int)block_vol, MPI_ELEM_TYPE,
                     recv_buf, (int)block_vol, MPI_ELEM_TYPE, col_comm);
    else
        pencil_y2z_exchange_m2(send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
}

static inline int pencil_y2z_run(y2z_method_t method, int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    struct RunConfig c = parse_input(argc, argv);
    if (c.help) {
        if (rank == 0)
            printf("Usage: %s [-N n] [--iters n] [--warmup n] [-check|-no-check] [-v]\n"
                   "       [--id row] [--csv path] [--raw path] [--placement str]\n",
                   argv[0]);
        MPI_Finalize();
        return 0;
    }
    int N = (int)c.N;

    int Q = 0, L = 0, row = 0, col = 0;
    if (grid_params(rank, size, N, &Q, &L, &row, &col) != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "Error: P=%d must be a perfect square and N=%d must be divisible by sqrt(P)\n",
                    size, N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Comm col_comm;
    MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);
    int my_col_rank = row;

    size_t local_vol = (size_t)L * N * L;
    size_t block_vol = (size_t)L * L * L;

    elem_t *src_pencil = (elem_t *)malloc(local_vol * sizeof(elem_t));
    elem_t *dst_pencil = (elem_t *)malloc(local_vol * sizeof(elem_t));
    elem_t *send_buf = (elem_t *)malloc(local_vol * sizeof(elem_t));
    elem_t *recv_buf = (elem_t *)malloc(local_vol * sizeof(elem_t));

    if (!src_pencil || !dst_pencil || !send_buf || !recv_buf) {
        fprintf(stderr, "[Rank %d] malloc failed for N=%d P=%d\n", rank, N, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    init_y_pencil(src_pencil, row, col, L, N);
    bool correct = false;

    if (c.verify) {
        pencil_y2z_pack(src_pencil, send_buf, Q, L, N, block_vol);
        pencil_y2z_exchange(method, send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
        pencil_y2z_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
        int errs = verify_z_pencil(dst_pencil, row, col, L, N, c.verbose);
        correct = check_and_report(errs, rank, MPI_COMM_WORLD);
    }

    double *t_pack = (double *)malloc(c.iterations * sizeof(double));
    double *t_comm = (double *)malloc(c.iterations * sizeof(double));
    double *t_unpack = (double *)malloc(c.iterations * sizeof(double));
    double *t_total = (double *)malloc(c.iterations * sizeof(double));

    for (int it = 0; it < c.warmup; it++) {
        pencil_y2z_pack(src_pencil, send_buf, Q, L, N, block_vol);
        pencil_y2z_exchange(method, send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
        pencil_y2z_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
    }

    for (int it = 0; it < c.iterations; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        pencil_y2z_pack(src_pencil, send_buf, Q, L, N, block_vol);
        double t1 = MPI_Wtime();
        pencil_y2z_exchange(method, send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
        double t2 = MPI_Wtime();
        pencil_y2z_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
        double t3 = MPI_Wtime();
        t_pack[it] = (t1 - t0) * 1e6;
        t_comm[it] = (t2 - t1) * 1e6;
        t_unpack[it] = (t3 - t2) * 1e6;
        t_total[it] = (t3 - t0) * 1e6;
    }

    const char *method_name = (method == Y2Z_M1) ? "alltoallv" : "p2p";

    /* slowest rank per iteration, then median + 95% CI on rank 0. */
    const double *t_all[4] = {t_pack, t_comm, t_unpack, t_total};
    double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
    finalize_timing(&c, "pencil_y2z", method_name, size, N, t_all, MPI_COMM_WORLD, med, lo, hi);

    int nodes = count_nodes(MPI_COMM_WORLD);
    long max_bytes = (long)(Q - 1) * (long)block_vol * (long)sizeof(elem_t);
    long max_msgs = Q - 1;

    if (rank == 0) {
        const char *row_id = (method == Y2Z_M1) ? "P11/P12" : "P13/P14";
        double bytes_total = (double)local_vol * sizeof(elem_t) * size;
        double bw_gbps = (bytes_total / (1024.0 * 1024.0 * 1024.0)) / (med[1] * 1e-6);

        printf("\n============================================================================\n");
        printf(" Benchmark %s: Pencil Y \u2192 Z Redistribution (\u221aP\u00d7\u221aP grid, Method %s)\n", row_id, method_name);
        printf("============================================================================\n");
        printf("  Processes (P)             : %d  (grid %d \u00d7 %d)\n", size, Q, Q);
        printf("  Grid dimension (N)        : %d\n", N);
        printf("  Element size              : %zu B  (double complex)\n", sizeof(elem_t));
        printf("  Total tensor              : %.2f MB  (%lld elements)\n",
               bytes_total / (1024.0 * 1024.0), (long long)N * N * N);
        printf("  Volume per rank           : %.2f MB  (%zu elements)  [L=%d, L\u00b2N]\n",
               (double)local_vol * sizeof(elem_t) / (1024.0 * 1024.0), local_vol, L);
        printf("  Block per rank-pair       : %.2f KB  (%zu elements)  [L\u00b3]\n",
               (double)block_vol * sizeof(elem_t) / 1024.0, block_vol);
        printf("  Col-communicator size     : %d ranks\n", Q);
        printf("  Messages per rank         : %d\n", Q - 1);
        printf("  Bytes sent per rank       : %.2f MB\n", max_bytes / (1024.0 * 1024.0));
        printf("  Iterations                : %d  (warmup: %d)\n", c.iterations, c.warmup);
        printf("----------------------------------------------------------------------------\n");
        printf("  Median Pack time          : %10.2f \u00b5s\n", med[0]);
        printf("  Median Exchange time      : %10.2f \u00b5s  [95%% CI %.2f-%.2f]  <--- [%s target metric]\n",
               med[1], lo[1], hi[1], row_id);
        printf("  Median Unpack time        : %10.2f \u00b5s\n", med[2]);
        printf("  Median Total time         : %10.2f \u00b5s  [95%% CI %.2f-%.2f]\n",
               med[3], lo[3], hi[3]);
        printf("  Effective exchange BW     : %10.2f GB/s\n", bw_gbps);
        printf("============================================================================\n\n");

        emit_csv(&c, "pencil_y2z", method_name, size, N, "ypencil", "zpencil",
                 c.placement, nodes, med, lo, hi, max_bytes, max_msgs, correct);
    }

    free(src_pencil);
    free(dst_pencil);
    free(send_buf);
    free(recv_buf);
    free(t_pack);
    free(t_comm);
    free(t_unpack);
    free(t_total);
    MPI_Comm_free(&col_comm);
    MPI_Finalize();
    return 0;
}

#endif