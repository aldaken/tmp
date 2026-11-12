/*
 * Benchmark Case S03: 3D Tensor Redistribution (Slab z -> y)
 *
 * ID:         S03
 * Family:     Slab
 * Conversion: z -> y (z-slabs to y-slabs)
 * Grid:       1 x P process grid
 * Placement:  1 node
 * Method:     M2: MPI_Isend / MPI_Irecv + manual pack/unpack
 * Layout:     3D tensor of size N x N x N (row-major C order: z, y, x)
 *             - Source (z-slab): rank owns Z_local = N/P slices in z, full y, full x
 *               Local dimensions: (Z_local, N, N)
 *             - Target (y-slab): rank owns Y_local = N/P slices in y, full z, full x
 *               Local dimensions: (N, Y_local, N)
 *             - Contiguity: innermost dimension x stays whole (length N).
 *               Pack/unpack copies contiguous strips of length N via memcpy.
 *
 * Comparison: Evaluates Point-to-Point non-blocking (MPI_Isend/MPI_Irecv + Waitall)
 *             vs Collective (MPI_Alltoall in S01) on 1 node.
 *
 * Compile:    mpicc -O3 -std=c99 s03_slab_z_to_y.c -o s03_slab_z_to_y -lm
 * Run:        mpirun -np 16 ./s03_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
 */

#include "common.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Default parameters */
    int N = 256;
    int iterations = 30;
    int warmup = 10;
    bool verify = true;
    bool verbose = false;

    /* Parse command line arguments */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-N") == 0 && i + 1 < argc) {
            N = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-iter") == 0 && i + 1 < argc) {
            iterations = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-warmup") == 0 && i + 1 < argc) {
            warmup = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-check") == 0) {
            verify = true;
        } else if (strcmp(argv[i], "-no-check") == 0) {
            verify = false;
        } else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            if (rank == 0) {
                printf("Usage: %s [-N <size>] [-iter <num>] [-warmup <num>] [-check|-no-check] [-v]\n", argv[0]);
                printf("  -N      : Tensor grid dimension (default: 256)\n");
                printf("  -iter   : Number of timed iterations (default: 30)\n");
                printf("  -warmup : Number of warmup iterations (default: 10)\n");
                printf("  -check  : Verify redistribution correctness (default: true)\n");
            }
            MPI_Finalize();
            return 0;
        }
    }

    if (N % size != 0) {
        if (rank == 0) {
            fprintf(stderr, "Error: N (%d) must be divisible by process count P (%d)\n", N, size);
        }
        MPI_Finalize();
        return 1;
    }

    /*
     * Slab decomposition dimensions:
     * Source layout (z-slab):
     *   z_local_size = N / P
     *   y_size       = N
     *   x_size       = N
     *   Rank r owns global z in [r * (N/P), (r+1)*(N/P) - 1].
     *
     * Target layout (y-slab):
     *   z_size       = N
     *   y_local_size = N / P
     *   x_size       = N
     *   Rank r owns global y in [r * (N/P), (r+1)*(N/P) - 1].
     */
    const int Z_local = N / size;
    const int Y_local = N / size;
    const size_t local_vol = (size_t)Z_local * N * N;       /* N^3 / P elements */
    const size_t block_vol = (size_t)Z_local * Y_local * N;  /* N^3 / P^2 elements per rank pair */

    /* Allocate local source slab, target slab, and packing buffers */
    elem_t *src_slab = (elem_t *)malloc(local_vol * sizeof(elem_t));
    elem_t *dst_slab = (elem_t *)malloc(local_vol * sizeof(elem_t));
    elem_t *send_buf = (elem_t *)malloc(local_vol * sizeof(elem_t));
    elem_t *recv_buf = (elem_t *)malloc(local_vol * sizeof(elem_t));

    /* Array of MPI requests for Isend/Irecv (P sends + P recvs) */
    MPI_Request *requests = (MPI_Request *)malloc(2 * size * sizeof(MPI_Request));

    if (!src_slab || !dst_slab || !send_buf || !recv_buf || !requests) {
        fprintf(stderr, "[Rank %d] Allocation failed for N=%d, P=%d\n", rank, N, size);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Initialize source slab */
    for (int zl = 0; zl < Z_local; zl++) {
        int gz = rank * Z_local + zl;
        for (int gy = 0; gy < N; gy++) {
            for (int gx = 0; gx < N; gx++) {
                size_t idx = ((size_t)zl * N + gy) * N + gx;
                src_slab[idx] = expected_val(gz, gy, gx, N);
            }
        }
    }

    /*
     * --- Redistribution Method M2: Isend/Irecv + Manual Pack ---
     * 1. Pack:
     *    In src_slab, copy contiguous length-N strips in x for each target rank d.
     *    Send buffer: send_buf[d * block_vol + ...].
     *
     * 2. Exchange (Non-blocking Point-to-Point):
     *    Post P MPI_Irecv calls (one for each source rank s).
     *    Post P MPI_Isend calls (one for each destination rank d).
     *    Using shifted/ring order to prevent contention:
     *      target = (rank + step) % size
     *    MPI_Waitall on all 2*P requests.
     *
     * 3. Unpack:
     *    Unpack recv_buf into target slab layout (global z, local y, x).
     */

    /* Verification run before benchmarking */
    if (verify) {
        /* Pack */
        for (int d = 0; d < size; d++) {
            elem_t *dst_ptr = send_buf + d * block_vol;
            for (int zl = 0; zl < Z_local; zl++) {
                for (int yl = 0; yl < Y_local; yl++) {
                    int gy = d * Y_local + yl;
                    const elem_t *src_ptr = src_slab + ((size_t)zl * N + gy) * N;
                    memcpy(dst_ptr, src_ptr, N * sizeof(elem_t));
                    dst_ptr += N;
                }
            }
        }

        /* Post Irecvs */
        for (int i = 0; i < size; i++) {
            int src = (rank + i) % size;
            MPI_Irecv(recv_buf + (size_t)src * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                      src, TAG_DATA, MPI_COMM_WORLD, &requests[i]);
        }

        /* Post Isends */
        for (int i = 0; i < size; i++) {
            int dst = (rank + i) % size;
            MPI_Isend(send_buf + (size_t)dst * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                      dst, TAG_DATA, MPI_COMM_WORLD, &requests[size + i]);
        }

        /* Wait for all transfers to complete */
        MPI_Waitall(2 * size, requests, MPI_STATUSES_IGNORE);

        /* Unpack into target layout (global z, local y, x) */
        for (int s = 0; s < size; s++) {
            const elem_t *src_ptr = recv_buf + (size_t)s * block_vol;
            for (int zl = 0; zl < Z_local; zl++) {
                int gz = s * Z_local + zl;
                for (int yl = 0; yl < Y_local; yl++) {
                    elem_t *dst_ptr = dst_slab + ((size_t)gz * Y_local + yl) * N;
                    memcpy(dst_ptr, src_ptr, N * sizeof(elem_t));
                    src_ptr += N;
                }
            }
        }

        /* Check correctness */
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

        int global_errors = 0;
        MPI_Reduce(&local_errors, &global_errors, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            if (global_errors == 0) {
                printf("[Verification] PASSED: All redistributed values match expected tensor coordinates!\n");
            } else {
                printf("[Verification] FAILED: Total mismatches across all ranks = %d\n", global_errors);
            }
        }
    }

    /* Benchmarking arrays */
    double *t_pack_samples   = (double *)malloc(iterations * sizeof(double));
    double *t_comm_samples   = (double *)malloc(iterations * sizeof(double));
    double *t_unpack_samples = (double *)malloc(iterations * sizeof(double));
    double *t_total_samples  = (double *)malloc(iterations * sizeof(double));

    /* Warm-up loop */
    for (int iter = 0; iter < warmup; iter++) {
        for (int d = 0; d < size; d++) {
            elem_t *dst_ptr = send_buf + d * block_vol;
            for (int zl = 0; zl < Z_local; zl++) {
                for (int yl = 0; yl < Y_local; yl++) {
                    int gy = d * Y_local + yl;
                    memcpy(dst_ptr, src_slab + ((size_t)zl * N + gy) * N, N * sizeof(elem_t));
                    dst_ptr += N;
                }
            }
        }
        for (int i = 0; i < size; i++) {
            int src = (rank + i) % size;
            MPI_Irecv(recv_buf + (size_t)src * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                      src, TAG_DATA, MPI_COMM_WORLD, &requests[i]);
        }
        for (int i = 0; i < size; i++) {
            int dst = (rank + i) % size;
            MPI_Isend(send_buf + (size_t)dst * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                      dst, TAG_DATA, MPI_COMM_WORLD, &requests[size + i]);
        }
        MPI_Waitall(2 * size, requests, MPI_STATUSES_IGNORE);
        for (int s = 0; s < size; s++) {
            const elem_t *src_ptr = recv_buf + (size_t)s * block_vol;
            for (int zl = 0; zl < Z_local; zl++) {
                int gz = s * Z_local + zl;
                for (int yl = 0; yl < Y_local; yl++) {
                    memcpy(dst_slab + ((size_t)gz * Y_local + yl) * N, src_ptr, N * sizeof(elem_t));
                    src_ptr += N;
                }
            }
        }
    }

    /* Timed iterations */
    for (int iter = 0; iter < iterations; iter++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        /* Phase 1: Pack */
        for (int d = 0; d < size; d++) {
            elem_t *dst_ptr = send_buf + d * block_vol;
            for (int zl = 0; zl < Z_local; zl++) {
                for (int yl = 0; yl < Y_local; yl++) {
                    int gy = d * Y_local + yl;
                    memcpy(dst_ptr, src_slab + ((size_t)zl * N + gy) * N, N * sizeof(elem_t));
                    dst_ptr += N;
                }
            }
        }

        double t1 = MPI_Wtime();

        /* Phase 2: MPI Exchange (Isend/Irecv + Waitall) */
        for (int i = 0; i < size; i++) {
            int src = (rank + i) % size;
            MPI_Irecv(recv_buf + (size_t)src * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                      src, TAG_DATA, MPI_COMM_WORLD, &requests[i]);
        }
        for (int i = 0; i < size; i++) {
            int dst = (rank + i) % size;
            MPI_Isend(send_buf + (size_t)dst * block_vol, (int)block_vol, MPI_ELEM_TYPE,
                      dst, TAG_DATA, MPI_COMM_WORLD, &requests[size + i]);
        }
        MPI_Waitall(2 * size, requests, MPI_STATUSES_IGNORE);

        double t2 = MPI_Wtime();

        /* Phase 3: Unpack */
        for (int s = 0; s < size; s++) {
            const elem_t *src_ptr = recv_buf + (size_t)s * block_vol;
            for (int zl = 0; zl < Z_local; zl++) {
                int gz = s * Z_local + zl;
                for (int yl = 0; yl < Y_local; yl++) {
                    memcpy(dst_slab + ((size_t)gz * Y_local + yl) * N, src_ptr, N * sizeof(elem_t));
                    src_ptr += N;
                }
            }
        }

        double t3 = MPI_Wtime();

        t_pack_samples[iter]   = (t1 - t0) * 1e6; /* microseconds */
        t_comm_samples[iter]   = (t2 - t1) * 1e6;
        t_unpack_samples[iter] = (t3 - t2) * 1e6;
        t_total_samples[iter]  = (t3 - t0) * 1e6;
    }

    /* Compute medians on each rank */
    double med_pack   = compute_median(t_pack_samples, iterations);
    double med_comm   = compute_median(t_comm_samples, iterations);
    double med_unpack = compute_median(t_unpack_samples, iterations);
    double med_total  = compute_median(t_total_samples, iterations);

    /* Gather medians across all ranks to compute max across ranks */
    double max_med_pack, max_med_comm, max_med_unpack, max_med_total;
    MPI_Reduce(&med_pack,   &max_med_pack,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_comm,   &max_med_comm,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_unpack, &max_med_unpack, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_total,  &max_med_total,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double bytes_per_rank = (double)local_vol * sizeof(elem_t);
        double total_bytes = bytes_per_rank * size;
        double bw_gbps = (total_bytes / (1024.0 * 1024.0 * 1024.0)) / (max_med_comm * 1e-6);

        printf("\n========================================================================\n");
        printf(" Benchmark S03: Slab z -> y Redistribution (1 x P grid, Method M2: Isend/Irecv)\n");
        printf("========================================================================\n");
        printf("  Processes (P)            : %d\n", size);
        printf("  Grid Dimension (N)       : %d\n", N);
        printf("  Placement                : 1 node\n");
        printf("  Element Size             : %lu bytes (double precision)\n", sizeof(elem_t));
        printf("  Total Tensor Size        : %.2f MB (%ld elements)\n",
               total_bytes / (1024.0 * 1024.0), (long)N * N * N);
        printf("  Volume per Rank          : %.2f MB (%ld elements)\n",
               bytes_per_rank / (1024.0 * 1024.0), (long)local_vol);
        printf("  Block Volume (Rank pair) : %.2f KB (%ld elements)\n",
               (double)block_vol * sizeof(elem_t) / 1024.0, (long)block_vol);
        printf("  Iterations               : %d (warmup: %d)\n", iterations, warmup);
        printf("------------------------------------------------------------------------\n");
        printf("  Median Pack Time         : %10.2f µs\n", max_med_pack);
        printf("  Median Exchange Time     : %10.2f µs   <--- [S03 Target Metric]\n", max_med_comm);
        printf("  Median Unpack Time       : %10.2f µs\n", max_med_unpack);
        printf("  Median Total Time        : %10.2f µs\n", max_med_total);
        printf("  Effective Exchange BW    : %10.2f GB/s\n", bw_gbps);
        printf("========================================================================\n\n");
    }

    /* Clean up */
    free(src_slab);
    free(dst_slab);
    free(send_buf);
    free(recv_buf);
    free(requests);
    free(t_pack_samples);
    free(t_comm_samples);
    free(t_unpack_samples);
    free(t_total_samples);

    MPI_Finalize();
    return 0;
}
