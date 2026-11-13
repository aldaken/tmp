/*
 * Benchmark Case G04: 3D Tensor Redistribution (Slab z -> y) — GPU Port
 *
 * ID:         G04
 * Family:     Slab
 * Conversion: z -> y (z-slabs to y-slabs)
 * Grid:       1 x P process grid
 * Placement:  Several nodes (GPU)
 * Method:     M2: MPI_Isend/MPI_Irecv + GPU pack/unpack (host-staged MPI)
 * Layout:     3D tensor of size N x N x N (row-major C order: z, y, x)
 *             - Source (z-slab): rank owns Z_local = N/P slices in z, full y, full x
 *             - Target (y-slab): rank owns Y_local = N/P slices in y, full z, full x
 *
 * GPU Details:
 *   - Pack and Unpack run as CUDA kernels on the assigned GPU device
 *   - MPI exchange uses host-staged transfers (device->host before MPI, host->device after)
 *   - Non-blocking point-to-point: Isend/Irecv + Waitall with ring ordering
 *   - Timing: cudaEvent_t for pack/unpack, MPI_Wtime for exchange
 *
 * Compile:
 *   nvcc -O3 -std=c++11 -Xcompiler -Wall g04_slab_z_to_y.cu -o g04_slab_z_to_y -lmpi
 * Run:
 *   mpirun -np 4 ./g04_slab_z_to_y -N 256 -iter 30 -warmup 10 -check
 */

#include "common_gpu.cuh"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Get hostname for multi-node identification */
    char hostname[MPI_MAX_PROCESSOR_NAME];
    int  hostname_len;
    MPI_Get_processor_name(hostname, &hostname_len);

    /* Default parameters */
    int N          = 256;
    int iterations = 30;
    int warmup     = 10;
    bool verify    = true;
    bool verbose   = false;

    /* Parse command line arguments (identical to S04) */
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
        if (rank == 0)
            fprintf(stderr, "Error: N (%d) must be divisible by process count P (%d)\n", N, size);
        MPI_Finalize();
        return 1;
    }

    /* Select GPU: each rank gets a device round-robin */
    int num_gpus = 0;
    CUDA_CHECK(cudaGetDeviceCount(&num_gpus));
    if (num_gpus == 0) {
        if (rank == 0) fprintf(stderr, "Error: No CUDA-capable devices found.\n");
        MPI_Finalize();
        return 1;
    }
    CUDA_CHECK(cudaSetDevice(rank % num_gpus));

    /* Create a CUDA stream for all kernel launches */
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* Slab decomposition dimensions */
    const int    Z_local   = N / size;
    const int    Y_local   = N / size;
    const size_t local_vol = (size_t)Z_local * N * N;
    const size_t block_vol = (size_t)Z_local * Y_local * N;

    /* -----------------------------------------------------------------------
     * Allocate GPU device buffers
     * -----------------------------------------------------------------------*/
    double *d_src, *d_dst, *d_send, *d_recv;
    CUDA_CHECK(cudaMalloc((void **)&d_src,  local_vol * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_dst,  local_vol * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_send, local_vol * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void **)&d_recv, local_vol * sizeof(double)));

    /* -----------------------------------------------------------------------
     * Allocate CPU pinned buffers for MPI host-staging
     * -----------------------------------------------------------------------*/
    double *h_send, *h_recv;
    CUDA_CHECK(cudaMallocHost((void **)&h_send, local_vol * sizeof(double)));
    CUDA_CHECK(cudaMallocHost((void **)&h_recv, local_vol * sizeof(double)));

    /* -----------------------------------------------------------------------
     * Allocate CPU buffer for src init and dst verification
     * -----------------------------------------------------------------------*/
    double *h_src = (double *)malloc(local_vol * sizeof(double));
    double *h_dst = (double *)malloc(local_vol * sizeof(double));
    if (!h_src || !h_dst) {
        fprintf(stderr, "[Rank %d] Host allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* MPI request array for 2*size requests (P recvs + P sends) */
    MPI_Request *requests = (MPI_Request *)malloc(2 * size * sizeof(MPI_Request));
    if (!requests) {
        fprintf(stderr, "[Rank %d] Request array allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Initialize source slab on CPU */
    for (int zl = 0; zl < Z_local; zl++) {
        int gz = rank * Z_local + zl;
        for (int gy = 0; gy < N; gy++) {
            for (int gx = 0; gx < N; gx++) {
                size_t idx = (size_t)zl * N * N + (size_t)gy * N + gx;
                h_src[idx] = expected_val(gz, gy, gx, N);
            }
        }
    }
    /* Upload src slab to GPU */
    CUDA_CHECK(cudaMemcpy(d_src, h_src, local_vol * sizeof(double), cudaMemcpyHostToDevice));

    /* Kernel launch configuration */
    int bx = (N < 256) ? N : 256;
    dim3 grid(size, Z_local);
    dim3 block(bx);

    /* -----------------------------------------------------------------------
     * Verification run (before benchmarking)
     * -----------------------------------------------------------------------*/
    if (verify) {
        /* Phase 1: GPU pack */
        gpu_pack_kernel<<<grid, block, 0, stream>>>(d_src, d_send, N, Z_local, Y_local, size);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Device -> Host for MPI */
        CUDA_CHECK(cudaMemcpy(h_send, d_send, local_vol * sizeof(double), cudaMemcpyDeviceToHost));

        /* Phase 2: Isend/Irecv exchange (ring-ordered to reduce contention) */
        for (int i = 0; i < size; i++) {
            int src = (rank + i) % size;
            MPI_Irecv(h_recv + (size_t)src * block_vol, (int)block_vol, MPI_DOUBLE,
                      src, TAG_DATA, MPI_COMM_WORLD, &requests[i]);
        }
        for (int i = 0; i < size; i++) {
            int dst = (rank + i) % size;
            MPI_Isend(h_send + (size_t)dst * block_vol, (int)block_vol, MPI_DOUBLE,
                      dst, TAG_DATA, MPI_COMM_WORLD, &requests[size + i]);
        }
        MPI_Waitall(2 * size, requests, MPI_STATUSES_IGNORE);

        /* Host -> Device after MPI */
        CUDA_CHECK(cudaMemcpy(d_recv, h_recv, local_vol * sizeof(double), cudaMemcpyHostToDevice));

        /* Phase 3: GPU unpack */
        gpu_unpack_kernel<<<grid, block, 0, stream>>>(d_recv, d_dst, N, Z_local, Y_local, size);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Copy dst back to CPU for verification */
        CUDA_CHECK(cudaMemcpy(h_dst, d_dst, local_vol * sizeof(double), cudaMemcpyDeviceToHost));

        /* Check correctness */
        int local_errors = verify_target_slab_y(h_dst, rank, Y_local, N, verbose);
        check_and_report_verification(local_errors, rank, MPI_COMM_WORLD);
    }

    /* -----------------------------------------------------------------------
     * Timing sample arrays
     * -----------------------------------------------------------------------*/
    double *t_pack_samples   = (double *)malloc(iterations * sizeof(double));
    double *t_comm_samples   = (double *)malloc(iterations * sizeof(double));
    double *t_unpack_samples = (double *)malloc(iterations * sizeof(double));
    double *t_total_samples  = (double *)malloc(iterations * sizeof(double));

    /* -----------------------------------------------------------------------
     * Warm-up loop (no timing)
     * -----------------------------------------------------------------------*/
    for (int iter = 0; iter < warmup; iter++) {
        gpu_pack_kernel<<<grid, block, 0, stream>>>(d_src, d_send, N, Z_local, Y_local, size);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_send, d_send, local_vol * sizeof(double), cudaMemcpyDeviceToHost));
        for (int i = 0; i < size; i++) {
            int src = (rank + i) % size;
            MPI_Irecv(h_recv + (size_t)src * block_vol, (int)block_vol, MPI_DOUBLE,
                      src, TAG_DATA, MPI_COMM_WORLD, &requests[i]);
        }
        for (int i = 0; i < size; i++) {
            int dst = (rank + i) % size;
            MPI_Isend(h_send + (size_t)dst * block_vol, (int)block_vol, MPI_DOUBLE,
                      dst, TAG_DATA, MPI_COMM_WORLD, &requests[size + i]);
        }
        MPI_Waitall(2 * size, requests, MPI_STATUSES_IGNORE);
        CUDA_CHECK(cudaMemcpy(d_recv, h_recv, local_vol * sizeof(double), cudaMemcpyHostToDevice));
        gpu_unpack_kernel<<<grid, block, 0, stream>>>(d_recv, d_dst, N, Z_local, Y_local, size);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    /* -----------------------------------------------------------------------
     * Timed iterations
     * -----------------------------------------------------------------------*/
    cudaEvent_t ev_pack_start, ev_pack_stop;
    cudaEvent_t ev_unpack_start, ev_unpack_stop;
    CUDA_CHECK(cudaEventCreate(&ev_pack_start));
    CUDA_CHECK(cudaEventCreate(&ev_pack_stop));
    CUDA_CHECK(cudaEventCreate(&ev_unpack_start));
    CUDA_CHECK(cudaEventCreate(&ev_unpack_stop));

    for (int iter = 0; iter < iterations; iter++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t_iter_start = MPI_Wtime();

        /* --- Phase 1: GPU Pack --- */
        CUDA_CHECK(cudaEventRecord(ev_pack_start, stream));
        gpu_pack_kernel<<<grid, block, 0, stream>>>(d_src, d_send, N, Z_local, Y_local, size);
        CUDA_CHECK(cudaEventRecord(ev_pack_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_pack_stop));

        float pack_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&pack_ms, ev_pack_start, ev_pack_stop));

        /* --- Phase 2: MPI Exchange (host-staged Isend/Irecv) --- */
        CUDA_CHECK(cudaMemcpy(h_send, d_send, local_vol * sizeof(double), cudaMemcpyDeviceToHost));

        MPI_Barrier(MPI_COMM_WORLD);
        double t_comm_start = MPI_Wtime();

        /* Post Irecvs */
        for (int i = 0; i < size; i++) {
            int src = (rank + i) % size;
            MPI_Irecv(h_recv + (size_t)src * block_vol, (int)block_vol, MPI_DOUBLE,
                      src, TAG_DATA, MPI_COMM_WORLD, &requests[i]);
        }
        /* Post Isends */
        for (int i = 0; i < size; i++) {
            int dst = (rank + i) % size;
            MPI_Isend(h_send + (size_t)dst * block_vol, (int)block_vol, MPI_DOUBLE,
                      dst, TAG_DATA, MPI_COMM_WORLD, &requests[size + i]);
        }
        MPI_Waitall(2 * size, requests, MPI_STATUSES_IGNORE);

        double t_comm_end = MPI_Wtime();

        CUDA_CHECK(cudaMemcpy(d_recv, h_recv, local_vol * sizeof(double), cudaMemcpyHostToDevice));

        /* --- Phase 3: GPU Unpack --- */
        CUDA_CHECK(cudaEventRecord(ev_unpack_start, stream));
        gpu_unpack_kernel<<<grid, block, 0, stream>>>(d_recv, d_dst, N, Z_local, Y_local, size);
        CUDA_CHECK(cudaEventRecord(ev_unpack_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_unpack_stop));

        float unpack_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&unpack_ms, ev_unpack_start, ev_unpack_stop));

        double t_iter_end = MPI_Wtime();

        t_pack_samples[iter]   = (double)pack_ms * 1000.0;
        t_comm_samples[iter]   = (t_comm_end - t_comm_start) * 1e6;
        t_unpack_samples[iter] = (double)unpack_ms * 1000.0;
        t_total_samples[iter]  = (t_iter_end - t_iter_start) * 1e6;
    }

    /* Destroy CUDA events */
    CUDA_CHECK(cudaEventDestroy(ev_pack_start));
    CUDA_CHECK(cudaEventDestroy(ev_pack_stop));
    CUDA_CHECK(cudaEventDestroy(ev_unpack_start));
    CUDA_CHECK(cudaEventDestroy(ev_unpack_stop));

    /* -----------------------------------------------------------------------
     * Compute medians and reduce across ranks
     * -----------------------------------------------------------------------*/
    double med_pack   = compute_median(t_pack_samples,   iterations);
    double med_comm   = compute_median(t_comm_samples,   iterations);
    double med_unpack = compute_median(t_unpack_samples, iterations);
    double med_total  = compute_median(t_total_samples,  iterations);

    double max_med_pack, max_med_comm, max_med_unpack, max_med_total;
    MPI_Reduce(&med_pack,   &max_med_pack,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_comm,   &max_med_comm,   1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_unpack, &max_med_unpack, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_total,  &max_med_total,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double bytes_per_rank = (double)local_vol * sizeof(double);
        double total_bytes    = bytes_per_rank * size;
        double bw_gbps = (total_bytes / (1024.0 * 1024.0 * 1024.0)) / (max_med_comm * 1e-6);

        printf("\n========================================================================\n");
        printf(" Benchmark G04: Slab z -> y Redistribution (Several nodes, Method M2: Isend/Irecv, GPU)\n");
        printf("========================================================================\n");
        printf("  Processes (P)            : %d\n", size);
        printf("  Grid Dimension (N)       : %d\n", N);
        printf("  Placement                : Several nodes (GPU)\n");
        printf("  Root hostname            : %s\n", hostname);
        printf("  GPUs available           : %d\n", num_gpus);
        printf("  Element Size             : %lu bytes (double precision)\n", sizeof(double));
        printf("  Total Tensor Size        : %.2f MB (%ld elements)\n",
               total_bytes / (1024.0 * 1024.0), (long)N * N * N);
        printf("  Volume per Rank          : %.2f MB (%ld elements)\n",
               bytes_per_rank / (1024.0 * 1024.0), (long)local_vol);
        printf("  Block Volume (Rank pair) : %.2f KB (%ld elements)\n",
               (double)block_vol * sizeof(double) / 1024.0, (long)block_vol);
        printf("  Iterations               : %d (warmup: %d)\n", iterations, warmup);
        printf("------------------------------------------------------------------------\n");
        printf("  Median Pack Time         : %10.2f µs\n", max_med_pack);
        printf("  Median Exchange Time     : %10.2f µs   <--- [G04 Target Metric]\n", max_med_comm);
        printf("  Median Unpack Time       : %10.2f µs\n", max_med_unpack);
        printf("  Median Total Time        : %10.2f µs\n", max_med_total);
        printf("  Effective Exchange BW    : %10.2f GB/s\n", bw_gbps);
        printf("========================================================================\n\n");
    }

    /* -----------------------------------------------------------------------
     * Clean up
     * -----------------------------------------------------------------------*/
    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_send));
    CUDA_CHECK(cudaFree(d_recv));
    CUDA_CHECK(cudaFreeHost(h_send));
    CUDA_CHECK(cudaFreeHost(h_recv));
    CUDA_CHECK(cudaStreamDestroy(stream));
    free(h_src);
    free(h_dst);
    free(requests);
    free(t_pack_samples);
    free(t_comm_samples);
    free(t_unpack_samples);
    free(t_total_samples);

    MPI_Finalize();
    return 0;
}
