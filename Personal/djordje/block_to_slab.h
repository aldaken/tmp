#ifndef DJORDJE_BLOCK_TO_SLAB_H
#define DJORDJE_BLOCK_TO_SLAB_H

#include "../../common.h"

typedef double _Complex elem_t;
#define MPI_ELEM_TYPE MPI_C_DOUBLE_COMPLEX

// layout helpers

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

/* Shared implementation for B07/B08 (M1) and B09/B10 (M2):
 * 3D blocks -> z-slabs on a Q×Q×Q grid.  Only the exchange step differs. */

typedef enum { B2S_M1,
               B2S_M2 } b2s_method_t;

static inline void block_b2s_pack(const elem_t *src_block, elem_t *send_buf,
                                  int Q2, int B, int Sz, size_t block_size) {
    for (int k = 0; k < Q2; k++) {
        elem_t *dst = send_buf + (size_t)k * block_size;
        for (int z_l = k * Sz; z_l < (k + 1) * Sz; z_l++) {
            for (int y_l = 0; y_l < B; y_l++) {
                memcpy(dst, src_block + (size_t)z_l * B * B + y_l * B, B * sizeof(elem_t));
                dst += B;
            }
        }
    }
}

static inline void block_b2s_unpack(const elem_t *recv_buf, elem_t *dst_slab,
                                    int Q, int B, int Sz, int N, size_t block_size) {
    int Q2 = Q * Q;
    for (int k_recv = 0; k_recv < Q2; k_recv++) {
        const elem_t *src = recv_buf + (size_t)k_recv * block_size;
        int rx_prime = k_recv / Q;
        int ry_prime = k_recv % Q;
        for (int z_l = 0; z_l < Sz; z_l++) {
            for (int y_l = 0; y_l < B; y_l++) {
                int gy = ry_prime * B + y_l;
                memcpy(dst_slab + (size_t)z_l * N * N + gy * N + rx_prime * B,
                       src, B * sizeof(elem_t));
                src += B;
            }
        }
    }
}

static inline void block_b2s_exchange_m2(elem_t *send_buf, elem_t *recv_buf,
                                         int rank, int rz, int rx, int ry,
                                         int Q, int Q2, int rz_slab, size_t block_size) {
    MPI_Request *reqs = (MPI_Request *)malloc(2 * (size_t)Q2 * sizeof(MPI_Request));
    int nreqs = 0;

    for (int rx_prime = 0; rx_prime < Q; rx_prime++) {
        for (int ry_prime = 0; ry_prime < Q; ry_prime++) {
            int src = rx_prime * Q2 + ry_prime * Q + rz_slab;
            int k_recv = rx_prime * Q + ry_prime;
            if (src == rank)
                continue;
            MPI_Irecv(recv_buf + (size_t)k_recv * block_size, (int)block_size, MPI_ELEM_TYPE,
                      src, TAG_DATA, MPI_COMM_WORLD, &reqs[nreqs++]);
        }
    }

    for (int k = 0; k < Q2; k++) {
        int s = rz * Q2 + k;
        if (s == rank)
            continue;
        MPI_Isend(send_buf + (size_t)k * block_size, (int)block_size, MPI_ELEM_TYPE,
                  s, TAG_DATA, MPI_COMM_WORLD, &reqs[nreqs++]);
    }

    if (rz == rz_slab) {
        int k_self = rank - rz * Q2;
        int k_recv_self = rx * Q + ry;
        memcpy(recv_buf + (size_t)k_recv_self * block_size,
               send_buf + (size_t)k_self * block_size,
               block_size * sizeof(elem_t));
    }

    MPI_Waitall(nreqs, reqs, MPI_STATUSES_IGNORE);
    free(reqs);
}

static inline void block_b2s_exchange(b2s_method_t method,
                                      elem_t *send_buf, elem_t *recv_buf,
                                      int *scounts, int *sdispls, int *rcounts, int *rdispls,
                                      int rank, int rz, int rx, int ry,
                                      int Q, int Q2, int rz_slab, size_t block_size) {
    if (method == B2S_M1)
        MPI_Alltoallv(send_buf, scounts, sdispls, MPI_ELEM_TYPE,
                      recv_buf, rcounts, rdispls, MPI_ELEM_TYPE, MPI_COMM_WORLD);
    else
        block_b2s_exchange_m2(send_buf, recv_buf, rank, rz, rx, ry, Q, Q2, rz_slab, block_size);
}

static inline int block_b2s_run(b2s_method_t method, int argc, char **argv) {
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

    int Q = 0, B = 0, Sz = 0, rx = 0, ry = 0, rz = 0;
    if (block_params(rank, size, N, &Q, &B, &Sz, &rx, &ry, &rz) != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "Error: P=%d must be a perfect cube and N=%d divisible by cbrt(P) and P\n",
                    size, N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int Q2 = Q * Q;
    int rz_slab = rank / Q2;
    size_t block_vol = (size_t)B * B * B;
    size_t slab_vol = (size_t)Sz * N * N;
    size_t block_size = (size_t)Sz * B * B;

    elem_t *src_block = (elem_t *)malloc(block_vol * sizeof(elem_t));
    elem_t *dst_slab = (elem_t *)malloc(slab_vol * sizeof(elem_t));
    elem_t *send_buf = (elem_t *)malloc(block_vol * sizeof(elem_t));
    elem_t *recv_buf = (elem_t *)malloc(slab_vol * sizeof(elem_t));

    if (!src_block || !dst_slab || !send_buf || !recv_buf) {
        fprintf(stderr, "[Rank %d] malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    init_block(src_block, rx, ry, rz, B, N);
    bool correct = false;

    int *scounts = (int *)calloc(size, sizeof(int));
    int *sdispls = (int *)calloc(size, sizeof(int));
    int *rcounts = (int *)calloc(size, sizeof(int));
    int *rdispls = (int *)calloc(size, sizeof(int));

    for (int k = 0; k < Q2; k++) {
        int s = rz * Q2 + k;
        scounts[s] = (int)block_size;
        sdispls[s] = (int)((size_t)k * block_size);
    }
    for (int rx_prime = 0; rx_prime < Q; rx_prime++) {
        for (int ry_prime = 0; ry_prime < Q; ry_prime++) {
            int src = rx_prime * Q2 + ry_prime * Q + rz_slab;
            int k_recv = rx_prime * Q + ry_prime;
            rcounts[src] = (int)block_size;
            rdispls[src] = (int)((size_t)k_recv * block_size);
        }
    }

    if (c.verify) {
        block_b2s_pack(src_block, send_buf, Q2, B, Sz, block_size);
        block_b2s_exchange(method, send_buf, recv_buf, scounts, sdispls, rcounts, rdispls,
                           rank, rz, rx, ry, Q, Q2, rz_slab, block_size);
        block_b2s_unpack(recv_buf, dst_slab, Q, B, Sz, N, block_size);
        int errs = verify_z_slab(dst_slab, rank, Sz, N, c.verbose);
        correct = check_and_report(errs, rank, MPI_COMM_WORLD);
    }

    double *t_pack = (double *)malloc(c.iterations * sizeof(double));
    double *t_comm = (double *)malloc(c.iterations * sizeof(double));
    double *t_unpack = (double *)malloc(c.iterations * sizeof(double));
    double *t_total = (double *)malloc(c.iterations * sizeof(double));

    for (int it = 0; it < c.warmup; it++) {
        block_b2s_pack(src_block, send_buf, Q2, B, Sz, block_size);
        block_b2s_exchange(method, send_buf, recv_buf, scounts, sdispls, rcounts, rdispls,
                           rank, rz, rx, ry, Q, Q2, rz_slab, block_size);
        block_b2s_unpack(recv_buf, dst_slab, Q, B, Sz, N, block_size);
    }

    for (int it = 0; it < c.iterations; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        block_b2s_pack(src_block, send_buf, Q2, B, Sz, block_size);
        double t1 = MPI_Wtime();
        block_b2s_exchange(method, send_buf, recv_buf, scounts, sdispls, rcounts, rdispls,
                           rank, rz, rx, ry, Q, Q2, rz_slab, block_size);
        double t2 = MPI_Wtime();
        block_b2s_unpack(recv_buf, dst_slab, Q, B, Sz, N, block_size);
        double t3 = MPI_Wtime();
        t_pack[it] = (t1 - t0) * 1e6;
        t_comm[it] = (t2 - t1) * 1e6;
        t_unpack[it] = (t3 - t2) * 1e6;
        t_total[it] = (t3 - t0) * 1e6;
    }

    const char *method_name = (method == B2S_M1) ? "alltoallv" : "p2p";

    const double *t_all[4] = {t_pack, t_comm, t_unpack, t_total};
    double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
    finalize_timing(&c, "block_to_zslab", method_name, size, N, t_all, MPI_COMM_WORLD, med, lo, hi);

    int nodes = count_nodes(MPI_COMM_WORLD);

    /* Bytes/messages this rank sends to *other* ranks (Leo's convention). */
    long local_bytes = 0, local_msgs = 0;
    for (int k = 0; k < Q2; k++) {
        int s = rz * Q2 + k;
        if (s != rank) {
            local_bytes += (long)block_size * (long)sizeof(elem_t);
            local_msgs += 1;
        }
    }
    long max_bytes, max_msgs;
    MPI_Reduce(&local_bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        const char *row_id = (method == B2S_M1) ? "B07/B08" : "B09/B10";
        double bytes_total = (double)block_vol * sizeof(elem_t) * size;
        double bw_gbps = (bytes_total / (1024.0 * 1024.0 * 1024.0)) / (med[1] * 1e-6);

        printf("\n============================================================================\n");
        printf(" Benchmark %s: Block \u2192 Z-slab Redistribution (3D grid, Method %s)\n", row_id, method_name);
        printf("============================================================================\n");
        printf("  Processes (P)             : %d  (grid %d \u00d7 %d \u00d7 %d)\n", size, Q, Q, Q);
        printf("  Grid dimension (N)        : %d\n", N);
        printf("  Element size              : %zu B  (double complex)\n", sizeof(elem_t));
        printf("  Total tensor              : %.2f MB  (%lld elements)\n",
               bytes_total / (1024.0 * 1024.0), (long long)N * N * N);
        printf("  Block volume per rank     : %.2f MB  (%zu elements)  [B=%d, B\u00b3]\n",
               (double)block_vol * sizeof(elem_t) / (1024.0 * 1024.0), block_vol, B);
        printf("  Slab volume per rank      : %.2f MB  (%zu elements)  [Sz=%d, Sz\u00b7N\u00b2]\n",
               (double)slab_vol * sizeof(elem_t) / (1024.0 * 1024.0), slab_vol, Sz);
        printf("  Block per send/recv       : %.2f KB  (%zu elements)  [Sz\u00d7B\u00d7B]\n",
               (double)block_size * sizeof(elem_t) / 1024.0, block_size);
        printf("  Send partners per rank    : %d  (out of %d)\n", Q2, size);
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

        emit_csv(&c, "block_to_zslab", method_name, size, N,
                 "blocks_QxQxQ", "zslabs", c.placement, nodes, med, lo, hi,
                 max_bytes, max_msgs, correct);
    }

    free(src_block);
    free(dst_slab);
    free(send_buf);
    free(recv_buf);
    free(scounts);
    free(sdispls);
    free(rcounts);
    free(rdispls);
    free(t_pack);
    free(t_comm);
    free(t_unpack);
    free(t_total);
    MPI_Finalize();
    return 0;
}

#endif