/*
 * Benchmark Cases B07 / B08: Block → Z-slab, Method M1
 * ...
 */

#include "common.h"

/*
 * Pack: for each z-slab destination s in [rz*Q2, (rz+1)*Q2),
 * copy the corresponding z-slice from the block source.
 *
 * send_buf layout: Q2 contiguous blocks of block_size elements,
 * indexed by k = s - rz*Q2 (0..Q2-1).
 *
 * Block storage: [B][B][B] with x innermost.
 */
static void do_pack(const elem_t *src_block,
                    elem_t *send_buf,
                    int rz, int Q2, int B, int Sz, size_t block_size) {
    for (int k = 0; k < Q2; k++) {
        elem_t *dst = send_buf + (size_t)k * block_size;
        int z_start = k * Sz; /* local z index in block */
        for (int z_l = z_start; z_l < z_start + Sz; z_l++) {
            for (int y_l = 0; y_l < B; y_l++) {
                memcpy(dst,
                       src_block + (size_t)z_l * B * B + y_l * B,
                       B * sizeof(elem_t));
                dst += B;
            }
        }
    }
}

/*
 * Unpack: for each block source, identified by its (rx', ry') pair,
 * scatter its data into the z-slab destination buffer.
 *
 * recv_buf layout: Q2 contiguous blocks of block_size, indexed by
 * k_recv = rx'*Q + ry' (0..Q2-1).
 *
 * Z-slab storage: [Sz][N][N] with x innermost.
 */
static void do_unpack(const elem_t *recv_buf,
                      elem_t *dst_slab,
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
                       src,
                       B * sizeof(elem_t));
                src += B;
            }
        }
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    struct RunConfig c = parse_input(argc, argv, rank == 0);
    int N = c.N;

    int Q = 0, B = 0, Sz = 0, rx = 0, ry = 0, rz = 0;
    if (block_params(rank, size, N, &Q, &B, &Sz, &rx, &ry, &rz) != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "Error: P=%d must be a perfect cube and N=%d must be divisible by ∛P\n",
                    size, N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    int Q2 = Q * Q;
    size_t block_vol = (size_t)B * B * B;   /* local block volume */
    size_t slab_vol = (size_t)Sz * N * N;   /* local slab volume */
    size_t block_size = (size_t)Sz * B * B; /* elements per send/recv */

    elem_t *src_block = (elem_t *)malloc(block_vol * sizeof(elem_t));
    elem_t *dst_slab = (elem_t *)malloc(slab_vol * sizeof(elem_t));
    elem_t *send_buf = (elem_t *)malloc(block_vol * sizeof(elem_t)); /* = Q2 * block_size */
    elem_t *recv_buf = (elem_t *)malloc(slab_vol * sizeof(elem_t));  /* = Q2 * block_size */

    if (!src_block || !dst_slab || !send_buf || !recv_buf) {
        fprintf(stderr, "[Rank %d] malloc failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    init_block(src_block, rx, ry, rz, B, N);

    /* ---- Build Alltoallv displacement/count arrays ---- */
    int *scounts = (int *)calloc(size, sizeof(int));
    int *sdispls = (int *)calloc(size, sizeof(int));
    int *rcounts = (int *)calloc(size, sizeof(int));
    int *rdispls = (int *)calloc(size, sizeof(int));

    /* Send side: slab partners s ∈ [rz*Q2, (rz+1)*Q2) */
    for (int k = 0; k < Q2; k++) {
        int s = rz * Q2 + k;
        scounts[s] = (int)block_size;
        sdispls[s] = (int)((size_t)k * block_size);
    }

    /* Recv side: block partners (rx', ry', rz_of_slab) */
    int rz_of_slab = rank / Q2;
    for (int rx_prime = 0; rx_prime < Q; rx_prime++) {
        for (int ry_prime = 0; ry_prime < Q; ry_prime++) {
            int src = rx_prime * Q2 + ry_prime * Q + rz_of_slab;
            int k_recv = rx_prime * Q + ry_prime;
            rcounts[src] = (int)block_size;
            rdispls[src] = (int)((size_t)k_recv * block_size);
        }
    }

    /* ---- Verification ---- */
    if (c.verify) {
        do_pack(src_block, send_buf, rz, Q2, B, Sz, block_size);
        MPI_Alltoallv(send_buf, scounts, sdispls, MPI_ELEM_TYPE,
                      recv_buf, rcounts, rdispls, MPI_ELEM_TYPE,
                      MPI_COMM_WORLD);
        do_unpack(recv_buf, dst_slab, Q, B, Sz, N, block_size);
        int errs = verify_z_slab(dst_slab, rank, Sz, N, c.verbose);
        check_and_report(errs, rank, MPI_COMM_WORLD);
    }

    /* ---- Timing ---- */
    double *t_pack = (double *)malloc(c.iterations * sizeof(double));
    double *t_comm = (double *)malloc(c.iterations * sizeof(double));
    double *t_unpack = (double *)malloc(c.iterations * sizeof(double));
    double *t_total = (double *)malloc(c.iterations * sizeof(double));

    for (int it = 0; it < c.warmup; it++) {
        do_pack(src_block, send_buf, rz, Q2, B, Sz, block_size);
        MPI_Alltoallv(send_buf, scounts, sdispls, MPI_ELEM_TYPE,
                      recv_buf, rcounts, rdispls, MPI_ELEM_TYPE,
                      MPI_COMM_WORLD);
        do_unpack(recv_buf, dst_slab, Q, B, Sz, N, block_size);
    }

    for (int it = 0; it < c.iterations; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        do_pack(src_block, send_buf, rz, Q2, B, Sz, block_size);
        double t1 = MPI_Wtime();

        MPI_Alltoallv(send_buf, scounts, sdispls, MPI_ELEM_TYPE,
                      recv_buf, rcounts, rdispls, MPI_ELEM_TYPE,
                      MPI_COMM_WORLD);
        double t2 = MPI_Wtime();

        do_unpack(recv_buf, dst_slab, Q, B, Sz, N, block_size);
        double t3 = MPI_Wtime();

        t_pack[it] = (t1 - t0) * 1e6;
        t_comm[it] = (t2 - t1) * 1e6;
        t_unpack[it] = (t3 - t2) * 1e6;
        t_total[it] = (t3 - t0) * 1e6;
    }

    double med_pack = compute_median(t_pack, c.iterations);
    double med_comm = compute_median(t_comm, c.iterations);
    double med_unpack = compute_median(t_unpack, c.iterations);
    double med_total = compute_median(t_total, c.iterations);

    double max_pack, max_comm, max_unpack, max_total;
    MPI_Reduce(&med_pack, &max_pack, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_comm, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_unpack, &max_unpack, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&med_total, &max_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double bytes_total = (double)block_vol * sizeof(elem_t) * size;
        double bytes_sent = (double)Q2 * block_size * sizeof(elem_t);
        double bw_gbps = (bytes_total / (1024.0 * 1024.0 * 1024.0)) / (max_comm * 1e-6);

        printf("\n============================================================================\n");
        printf(" Benchmark B07/B08: Block → Z-slab Redistribution (3D grid, Method M1)\n");
        printf("============================================================================\n");
        printf("  Processes (P)             : %d  (grid %d × %d × %d)\n", size, Q, Q, Q);
        printf("  Grid dimension (N)        : %d\n", N);
        printf("  Element size              : %zu B  (double)\n", sizeof(elem_t));
        printf("  Total tensor              : %.2f MB  (%lld elements)\n",
               bytes_total / (1024.0 * 1024.0), (long long)N * N * N);
        printf("  Block volume per rank     : %.2f MB  (%zu elements)  [B=%d, B³]\n",
               (double)block_vol * sizeof(elem_t) / (1024.0 * 1024.0), block_vol, B);
        printf("  Slab volume per rank      : %.2f MB  (%zu elements)  [Sz=%d]\n",
               (double)slab_vol * sizeof(elem_t) / (1024.0 * 1024.0), slab_vol, Sz);
        printf("  Block per send/recv       : %.2f KB  (%zu elements)  [Sz×B×B]\n",
               (double)block_size * sizeof(elem_t) / 1024.0, block_size);
        printf("  Send partners per rank    : %d  (out of %d)\n", Q2, size);
        printf("  Bytes sent per rank       : %.2f MB\n",
               bytes_sent / (1024.0 * 1024.0));
        printf("  Iterations                : %d  (warmup: %d)\n", c.iterations, c.warmup);
        printf("----------------------------------------------------------------------------\n");
        printf("  Median Pack time          : %10.2f µs\n", max_pack);
        printf("  Median Exchange time      : %10.2f µs   <--- [B07/B08 target metric]\n", max_comm);
        printf("  Median Unpack time        : %10.2f µs\n", max_unpack);
        printf("  Median Total time         : %10.2f µs\n", max_total);
        printf("  Effective exchange BW     : %10.2f GB/s\n", bw_gbps);
        printf("============================================================================\n\n");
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