/*
 * Benchmark Cases P11 / P12: Pencil Y → Z, Method M1
 *
 * ID:          P11 (1 node) / P12 (several nodes)
 * Family:      Pencil
 * Conversion:  Y → Z  (y-pencils → z-pencils)
 * Grid:        √P × √P  process grid  (e.g. 4×4 for P=16)
 * Method:      M1 — MPI_Alltoall + manual pack/unpack
 * Communicator: column sub-communicator (√P partners; same col, keyed by row)
 *
 * Memory layout (see common.h for index formulae):
 *   Source (Y-pencil): [Z_local][N][X_local]  — x innermost, x never changes owner
 *   Target (Z-pencil): [Y_local][N][X_local]  — same shape, z axis is now full
 *
 * Pack/unpack (block_vol = L³ per rank-pair, L = N/Q):
 *   Pack   dest d:  for z_l ∈ [0,L), y_l ∈ [0,L): memcpy L-element x-strip
 *                   from src[z_l][d·L + y_l][:]
 *   Unpack from s:  for z_l ∈ [0,L), y_l ∈ [0,L): memcpy L-element x-strip
 *                   into dst[y_l][(s·L + z_l)][:]
 *
 * 1-node vs. several-nodes placement is a job-script concern, not a code change.
 * Run both with the same binary and report results separately.
 *
 * Compile:  mpicc -O3 -std=c99 p11_pencil_y_to_z_m1.c -o p11_pencil_y_to_z_m1 -lm
 * Run:      mpirun -np 16 ./p11_pencil_y_to_z_m1 -N 256 -iter 50 -warmup 10 -check
 */

#include "common.h"

/* -------------------------------------------------------------------------
 * Pack: gather the data destined for each col_comm rank d into send_buf.
 * send_buf layout: Q contiguous blocks, each of block_vol elements.
 * Block d holds the y-slice y ∈ [d·L, (d+1)·L) from our Y-pencil.
 * -------------------------------------------------------------------------*/
static void do_pack(const elem_t *src, elem_t *send_buf,
                    int Q, int L, int N, size_t block_vol) {
    for (int d = 0; d < Q; d++) {
        elem_t *dst = send_buf + (size_t)d * block_vol;
        for (int z_l = 0; z_l < L; z_l++) {
            for (int y_l = 0; y_l < L; y_l++) {
                int gy = d * L + y_l;
                /* Contiguous x-strip of length L at src[z_l][gy][:] */
                memcpy(dst,
                       src + (size_t)z_l * N * L + gy * L,
                       L * sizeof(elem_t));
                dst += L;
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Unpack: scatter Q received blocks into the Z-pencil destination buffer.
 * recv_buf layout mirrors the sender's send_buf: block s has the y-slice
 * that col_comm rank s packed for us, covering z ∈ [s·L, (s+1)·L).
 * -------------------------------------------------------------------------*/
static void do_unpack(const elem_t *recv_buf, elem_t *dst,
                      int Q, int L, int N, size_t block_vol) {
    for (int s = 0; s < Q; s++) {
        const elem_t *src = recv_buf + (size_t)s * block_vol;
        for (int z_l = 0; z_l < L; z_l++) {
            int gz = s * L + z_l;
            for (int y_l = 0; y_l < L; y_l++) {
                /* Contiguous x-strip of length L into dst[y_l][gz][:] */
                memcpy(dst + (size_t)y_l * N * L + gz * L,
                       src,
                       L * sizeof(elem_t));
                src += L;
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

    /* ---- Grid setup ---- */
    int Q = 0, L = 0, row = 0, col = 0;
    if (grid_params(rank, size, N, &Q, &L, &row, &col) != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "Error: P=%d must be a perfect square and N=%d must be divisible by √P\n",
                    size, N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /*
     * Column sub-communicator: ranks with the same col value form one group,
     * ordered by their row value so that col_comm rank d == grid row d.
     * This is the communicator over which Y→Z exchanges data.
     */
    MPI_Comm col_comm;
    MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);

    /* ---- Buffer sizes ----
     *   local_vol  = L * N * L  (= N³/P, same for Y-pencil and Z-pencil)
     *   block_vol  = L * L * L  (data exchanged per rank-pair in Alltoall)
     *   Q * block_vol == local_vol  (send/recv buffers exactly fill one local copy)
     */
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

    /* ---- Correctness check ---- */
    if (c.verify) {
        do_pack(src_pencil, send_buf, Q, L, N, block_vol);
        MPI_Alltoall(send_buf, (int)block_vol, MPI_ELEM_TYPE,
                     recv_buf, (int)block_vol, MPI_ELEM_TYPE, col_comm);
        do_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
        int errs = verify_z_pencil(dst_pencil, row, col, L, N, c.verbose);
        check_and_report(errs, rank, MPI_COMM_WORLD);
    }

    /* ---- Timing arrays ---- */
    double *t_pack = (double *)malloc(c.iterations * sizeof(double));
    double *t_comm = (double *)malloc(c.iterations * sizeof(double));
    double *t_unpack = (double *)malloc(c.iterations * sizeof(double));
    double *t_total = (double *)malloc(c.iterations * sizeof(double));

    /* ---- Warm-up: prime caches and MPI internal state ---- */
    for (int it = 0; it < c.warmup; it++) {
        do_pack(src_pencil, send_buf, Q, L, N, block_vol);
        MPI_Alltoall(send_buf, (int)block_vol, MPI_ELEM_TYPE,
                     recv_buf, (int)block_vol, MPI_ELEM_TYPE, col_comm);
        do_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
    }

    /* ---- Timed iterations ---- */
    for (int it = 0; it < c.iterations; it++) {
        MPI_Barrier(MPI_COMM_WORLD); /* align all ranks before timing */
        double t0 = MPI_Wtime();

        do_pack(src_pencil, send_buf, Q, L, N, block_vol);
        double t1 = MPI_Wtime();

        MPI_Alltoall(send_buf, (int)block_vol, MPI_ELEM_TYPE,
                     recv_buf, (int)block_vol, MPI_ELEM_TYPE, col_comm);
        double t2 = MPI_Wtime();

        do_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
        double t3 = MPI_Wtime();

        t_pack[it] = (t1 - t0) * 1e6; /* µs */
        t_comm[it] = (t2 - t1) * 1e6;
        t_unpack[it] = (t3 - t2) * 1e6;
        t_total[it] = (t3 - t0) * 1e6;
    }

    /* ---- Reduce to slowest rank (the collective bottleneck) ---- */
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
        double bytes_total = (double)local_vol * sizeof(elem_t) * size;
        double bytes_sent = (double)(Q - 1) * block_vol * sizeof(elem_t);
        double bw_gbps = (bytes_total / (1024.0 * 1024.0 * 1024.0)) / (max_comm * 1e-6);

        printf("\n============================================================================\n");
        printf(" Benchmark P11/P12: Pencil Y → Z Redistribution (√Px√P grid, Method M1)\n");
        printf("============================================================================\n");
        printf("  Processes (P)             : %d  (grid %d x %d)\n", size, Q, Q);
        printf("  Grid dimension (N)        : %d\n", N);
        printf("  Element size              : %zu B  (double)\n", sizeof(elem_t));
        printf("  Total tensor              : %.2f MB  (%lld elements)\n",
               bytes_total / (1024.0 * 1024.0), (long long)N * N * N);
        printf("  Volume per rank           : %.2f MB  (%zu elements)  [L=%d, L²N]\n",
               (double)local_vol * sizeof(elem_t) / (1024.0 * 1024.0), local_vol, L);
        printf("  Block per rank-pair       : %.2f KB  (%zu elements)  [L³]\n",
               (double)block_vol * sizeof(elem_t) / 1024.0, block_vol);
        printf("  Col-communicator size     : %d ranks\n", Q);
        printf("  Messages per rank         : %d\n", Q - 1);
        printf("  Bytes sent per rank       : %.2f MB\n",
               bytes_sent / (1024.0 * 1024.0));
        printf("  Iterations                : %d  (warmup: %d)\n", c.iterations, c.warmup);
        printf("----------------------------------------------------------------------------\n");
        printf("  Median Pack time          : %10.2f µs\n", max_pack);
        printf("  Median Exchange time      : %10.2f µs   <--- [P11/P12 target metric]\n", max_comm);
        printf("  Median Unpack time        : %10.2f µs\n", max_unpack);
        printf("  Median Total time         : %10.2f µs\n", max_total);
        printf("  Effective exchange BW     : %10.2f GB/s\n", bw_gbps);
        printf("============================================================================\n\n");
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