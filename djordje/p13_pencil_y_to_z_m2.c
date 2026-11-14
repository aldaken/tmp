/*
 * Benchmark Cases P13 / P14: Pencil Y → Z, Method M2
 *
 * ID:          P13 (1 node) / P14 (several nodes)
 * Family:      Pencil
 * Conversion:  Y → Z  (y-pencils → z-pencils)
 * Grid:        √P × √P  process grid  (e.g. 4×4 for P=16)
 * Method:      M2 — MPI_Isend / MPI_Irecv + manual pack/unpack
 * Communicator: column sub-communicator (√P partners; same col, keyed by row)
 *
 * Difference from M1: instead of one MPI_Alltoall on col_comm, each rank
 * posts Q-1 non-blocking sends and Q-1 non-blocking receives explicitly,
 * then waits for all of them.  The self-copy (d == col_comm_rank) is done
 * with memcpy to avoid an MPI send to self.
 *
 * Layout and pack/unpack are identical to p11_pencil_y_to_z_m1.c.
 *
 * Compile:  mpicc -O3 -std=c99 p13_pencil_y_to_z_m2.c -o p13_pencil_y_to_z_m2 -lm
 * Run:      mpirun -np 16 ./p13_pencil_y_to_z_m2 -N 256 -iter 50 -warmup 10 -check
 */

#include "common.h"

static void do_pack(const elem_t *src, elem_t *send_buf,
                    int Q, int L, int N, size_t block_vol) {
    for (int d = 0; d < Q; d++) {
        elem_t *dst = send_buf + (size_t)d * block_vol;
        for (int z_l = 0; z_l < L; z_l++) {
            for (int y_l = 0; y_l < L; y_l++) {
                int gy = d * L + y_l;
                memcpy(dst,
                       src + (size_t)z_l * N * L + gy * L,
                       L * sizeof(elem_t));
                dst += L;
            }
        }
    }
}

static void do_unpack(const elem_t *recv_buf, elem_t *dst,
                      int Q, int L, int N, size_t block_vol) {
    for (int s = 0; s < Q; s++) {
        const elem_t *src = recv_buf + (size_t)s * block_vol;
        for (int z_l = 0; z_l < L; z_l++) {
            int gz = s * L + z_l;
            for (int y_l = 0; y_l < L; y_l++) {
                memcpy(dst + (size_t)y_l * N * L + gz * L,
                       src,
                       L * sizeof(elem_t));
                src += L;
            }
        }
    }
}

/*
 * M2 exchange on col_comm.
 *
 * Post all receives first (standard practice to avoid unexpected-message
 * buffering), then all sends, then wait for everything.  The self-block
 * (my_col_rank) is copied directly with memcpy — no MPI overhead.
 *
 * send_buf and recv_buf are both laid out as Q blocks of block_vol elements,
 * indexed by col_comm rank.
 */
static void do_exchange_m2(elem_t *send_buf, elem_t *recv_buf,
                           int Q, size_t block_vol,
                           int my_col_rank, MPI_Comm col_comm) {
    MPI_Request *reqs = (MPI_Request *)malloc(
        (size_t)(2 * (Q - 1)) * sizeof(MPI_Request));

    int nreqs = 0;

    /* Post receives from all partners except self */
    for (int s = 0; s < Q; s++) {
        if (s == my_col_rank)
            continue;
        MPI_Irecv(recv_buf + (size_t)s * block_vol,
                  (int)block_vol, MPI_ELEM_TYPE,
                  s, TAG_DATA, col_comm,
                  &reqs[nreqs++]);
    }

    /* Post sends to all partners except self */
    for (int d = 0; d < Q; d++) {
        if (d == my_col_rank)
            continue;
        MPI_Isend(send_buf + (size_t)d * block_vol,
                  (int)block_vol, MPI_ELEM_TYPE,
                  d, TAG_DATA, col_comm,
                  &reqs[nreqs++]);
    }

    /* Self-copy: no message needed */
    memcpy(recv_buf + (size_t)my_col_rank * block_vol,
           send_buf + (size_t)my_col_rank * block_vol,
           block_vol * sizeof(elem_t));

    MPI_Waitall(nreqs, reqs, MPI_STATUSES_IGNORE);
    free(reqs);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    struct RunConfig c = parse_input(argc, argv, rank == 0);
    int N = c.N;

    int Q = 0, L = 0, row = 0, col = 0;
    if (grid_params(rank, size, N, &Q, &L, &row, &col) != 0) {
        if (rank == 0)
            fprintf(stderr,
                    "Error: P=%d must be a perfect square and N=%d divisible by √P\n",
                    size, N);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    MPI_Comm col_comm;
    MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);

    /* col_comm rank == row (keyed by row in the split) */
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

    /* ---- Correctness check ---- */
    if (c.verify) {
        do_pack(src_pencil, send_buf, Q, L, N, block_vol);
        do_exchange_m2(send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
        do_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
        int errs = verify_z_pencil(dst_pencil, row, col, L, N, c.verbose);
        check_and_report(errs, rank, MPI_COMM_WORLD);
    }

    double *t_pack = (double *)malloc(c.iterations * sizeof(double));
    double *t_comm = (double *)malloc(c.iterations * sizeof(double));
    double *t_unpack = (double *)malloc(c.iterations * sizeof(double));
    double *t_total = (double *)malloc(c.iterations * sizeof(double));

    /* ---- Warm-up ---- */
    for (int it = 0; it < c.warmup; it++) {
        do_pack(src_pencil, send_buf, Q, L, N, block_vol);
        do_exchange_m2(send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
        do_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
    }

    /* ---- Timed c.iterations ---- */
    for (int it = 0; it < c.iterations; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        do_pack(src_pencil, send_buf, Q, L, N, block_vol);
        double t1 = MPI_Wtime();

        do_exchange_m2(send_buf, recv_buf, Q, block_vol, my_col_rank, col_comm);
        double t2 = MPI_Wtime();

        do_unpack(recv_buf, dst_pencil, Q, L, N, block_vol);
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
        double bytes_total = (double)local_vol * sizeof(elem_t) * size;
        double bytes_sent = (double)(Q - 1) * block_vol * sizeof(elem_t);
        double bw_gbps = (bytes_total / (1024.0 * 1024.0 * 1024.0)) / (max_comm * 1e-6);

        printf("\n============================================================================\n");
        printf(" Benchmark P13/P14: Pencil Y → Z Redistribution (√P×√P grid, Method M2)\n");
        printf("============================================================================\n");
        printf("  Processes (P)             : %d  (grid %d × %d)\n", size, Q, Q);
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
        printf("  c.iterations                : %d  (warmup: %d)\n", c.iterations, c.warmup);
        printf("----------------------------------------------------------------------------\n");
        printf("  Median Pack time          : %10.2f µs\n", max_pack);
        printf("  Median Exchange time      : %10.2f µs   <--- [P13/P14 target metric]\n", max_comm);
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