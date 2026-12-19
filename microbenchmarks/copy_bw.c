/* copy_bw.c - memory copy time per rank while all ranks copy at the same time: gamma of the model (T6).
 *
 * Ported from saksham's copy_bw.c to common.h (timing protocol, CSV, build stamp). Every rank memcpy's
 * a buffer the size of its share of the tensor (N^3 complex doubles / P), as a redistribution does.
 *
 *   mpirun -np P microbenchmarks/copy_bw -N n [--hot] [common.h options: --iters, --warmup, --csv, ...]
 *
 * Cache: run i copies buffer pair i mod k, with k = ceil(100 MiB / (2 x bytes per rank)) pairs per rank,
 * so small shares do not stay in the cache from one run to the next (k = 1 once a pair is >= 100 MiB).
 * --hot: always the same pair, as before.
 * CSV (common.h's format): case copy_cold / copy_hot, method memcpy, max_bytes_per_rank = bytes copied
 * per rank per run, total_us = the slowest rank's copy time; the rate per rank is bytes / total_us. */
#include "../common.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig c = parse_input(argc, argv);
    if (c.help) {
        if (rank == 0) printf("see the comment at the top of microbenchmarks/copy_bw.c\n");
        MPI_Finalize();
        return 0;
    }
    int hot = 0;
    for (int i = 1; i < argc; i++) hot |= !strcmp(argv[i], "--hot");

    const size_t bytes = (size_t)c.Nx * c.Ny * c.Nz * 16 / P;
    const size_t hundred_mib = (size_t)100 << 20;
    const int K = hot ? 1 : (int)((hundred_mib + 2 * bytes - 1) / (2 * bytes));
    c.rot_k = K;
    char **src = malloc((size_t)K * sizeof *src), **dst = malloc((size_t)K * sizeof *dst);
    int oom = !src || !dst;
    for (int k = 0; !oom && k < K; k++) {
        src[k] = malloc(bytes ? bytes : 1);
        dst[k] = malloc(bytes ? bytes : 1);
        oom = !src[k] || !dst[k];
        if (!oom) {
            memset(src[k], 1, bytes);   /* first touch after binding: memory on this rank's socket */
            memset(dst[k], 0, bytes);
        }
    }
    int oom_any;
    MPI_Allreduce(&oom, &oom_any, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (oom_any) {
        if (rank == 0) fprintf(stderr, "copy_bw: out of memory for %d pairs of %zu bytes per rank\n", K, bytes);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    const int iters = c.iterations;
    double *zero = calloc((size_t)iters, sizeof(double)), *t = malloc((size_t)iters * sizeof(double));
    for (int it = -c.warmup; it < iters; it++) {
        int s = buffer_rotation_index(it, K);
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        memcpy(dst[s], src[s], bytes);
        double dt = MPI_Wtime() - t0;
        if (it >= 0) t[it] = dt * 1e6;
    }
    const double *tt[4] = {zero, zero, zero, t};
    double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
    const char *case_name = hot ? "copy_hot" : "copy_cold";
    finalize_timing(&c, case_name, "memcpy", P, c.N, tt, MPI_COMM_WORLD, med, lo, hi);
    int nodes = count_nodes(MPI_COMM_WORLD);
    if (rank == 0) {
        emit_csv(&c, case_name, "memcpy", P, c.N, "-", "-", c.placement, nodes, med, lo, hi, (long)bytes, 0, true);
        printf("# P=%d N=%ld %s: %zu bytes per rank in %.1f us = %.2f GB/s per rank, %.1f GB/s in all\n", P, c.N,
               case_name, bytes, med[3], bytes / med[3] / 1e3, P * bytes / med[3] / 1e3);
    }
    for (int k = 0; k < K; k++) {
        free(src[k]);
        free(dst[k]);
    }
    free(src);
    free(dst);
    free(zero);
    free(t);
    MPI_Finalize();
    return 0;
}
