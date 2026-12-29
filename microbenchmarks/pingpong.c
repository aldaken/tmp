/* pingpong.c - MPI point-to-point time per message, for alpha and beta of the model (T6).
 *
 * Ported from Personal/prathamesh/pingpong/pingpong.c to common.h (timing protocol, CSV, build stamp).
 * Rank r < P/2 is paired with r + P/2; all pairs run at the same time (P = 2: one pair).
 *
 *   mpirun -np 2 microbenchmarks/pingpong [--min 8] [--max 67108864] [--hot] [--pool-mib 200]
 *                                         [common.h options: --iters, --warmup, --csv, --id, ...]
 *
 * Cache: the old version sent every message from the same buffer, so on one socket messages of
 * 128 KB - 8 MB came from the L3 and looked 2-2.5x faster than in a transpose, whose data comes from
 * memory. Now every message (send and receive) uses the next slot of a pool of --pool-mib MiB per rank
 * (default 200 MiB = ROTATION_BYTES of common.h, 4x the node's 2 x 25 MB L3), so it starts cold. --hot: one buffer, as before.
 *
 * One timed run = `inner` round trips (enough to be well above the timer resolution for small
 * messages); its time is the one-way time per message, (round-trip time) / 2. Every run is timed from a
 * barrier, and the time of a run is the slowest pair's (common.h).
 * CSV (common.h's format): case pingpong_cold / pingpong_hot, method same-socket / cross-socket /
 * inter-node / mixed (from the nodes and cores the ranks run on), N = message size in bytes (also in max_bytes_per_rank),
 * total_us = one-way time per message. */
#define _GNU_SOURCE
#include "../common.h"

#include <sched.h>

/* Socket of the core this process runs on (-1 if unknown). */
static int my_socket(void) {
    int cpu = sched_getcpu(), s = -1;
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    FILE *f = fopen(path, "r");
    if (f) {
        if (fscanf(f, "%d", &s) != 1) s = -1;
        fclose(f);
    }
    return s;
}

static long opt_long(int argc, char **argv, const char *name, long def) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], name)) return atol(argv[i + 1]);
    return def;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig c = parse_input(argc, argv);
    if (c.help || P < 2 || P % 2) {
        if (rank == 0) fprintf(stderr, "pingpong: needs an even number of ranks >= 2; see the comment at the top\n");
        MPI_Finalize();
        return c.help ? 0 : 1;
    }
    const size_t min_bytes = (size_t)opt_long(argc, argv, "--min", 8);
    const size_t max_bytes = (size_t)opt_long(argc, argv, "--max", 64L << 20);
    const size_t pool_bytes = (size_t)opt_long(argc, argv, "--pool-mib", ROTATION_BYTES >> 20) << 20;
    int hot = 0;
    for (int i = 1; i < argc; i++) hot |= !strcmp(argv[i], "--hot");

    const int half = P / 2, left = rank < half, partner = left ? rank + half : rank - half;

    /* same socket, other socket or other node, for every pair. The node comes first: socket numbers of
     * two nodes say nothing about each other. */
    char node[MPI_MAX_PROCESSOR_NAME] = "", pnode[MPI_MAX_PROCESSOR_NAME] = "";
    int node_len;
    MPI_Get_processor_name(node, &node_len);
    MPI_Sendrecv(node, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, partner, 2, pnode, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, partner, 2,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    int sock = my_socket(), psock;
    MPI_Sendrecv(&sock, 1, MPI_INT, partner, 1, &psock, 1, MPI_INT, partner, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    int kind[3] = {0, 0, 0}, n_kind[3];   /* same socket, other socket, other node */
    kind[strcmp(node, pnode) ? 2 : sock >= 0 && sock == psock ? 0 : 1] = 1;
    MPI_Allreduce(kind, n_kind, 3, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    const char *method = n_kind[0] == P ? "same-socket" : n_kind[1] == P ? "cross-socket"
                       : n_kind[2] == P ? "inter-node" : "mixed";
    if (rank == 0) printf("# %d pairs, %s, %s cache, pool %zu MiB per rank\n", half, method, hot ? "hot" : "cold", pool_bytes >> 20);

    const size_t pool = hot ? max_bytes : (pool_bytes > max_bytes ? pool_bytes : max_bytes);
    char *buf = malloc(pool ? pool : 1);
    if (!buf) {
        fprintf(stderr, "rank %d: out of memory\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    memset(buf, rank & 0xff, pool);   /* first touch after binding: memory on this rank's socket */

    const int iters = c.iterations;
    double *zero = calloc((size_t)iters, sizeof(double)), *t = malloc((size_t)iters * sizeof(double));
    c.rot_k = 1;
    for (size_t bytes = min_bytes; bytes <= max_bytes; bytes *= 2) {
        size_t r = ((size_t)1 << 22) / bytes;   /* round trips per run: 1 to 1000 */
        const int inner = r < 1 ? 1 : r > 1000 ? 1000 : (int)r;
        const size_t stride = (bytes + 4095) / 4096 * 4096;   /* slots on separate pages */
        const size_t nslots = hot ? 1 : pool / stride;
        c.rot_k = (int)nslots;
        size_t m = 0;   /* message counter: slot m % nslots */
        for (int it = -c.warmup; it < iters; it++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double t0 = MPI_Wtime();
            for (int i = 0; i < inner; i++) {
                char *a = buf + (m++ % nslots) * stride, *b = buf + (m++ % nslots) * stride;
                if (left) {
                    MPI_Send(a, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD);
                    MPI_Recv(b, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(a, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Send(b, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD);
                }
            }
            double dt = MPI_Wtime() - t0;
            if (it >= 0) t[it] = dt / (2.0 * inner) * 1e6;
        }
        const double *tt[4] = {zero, zero, zero, t};
        double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
        const char *case_name = hot ? "pingpong_hot" : "pingpong_cold";
        c.N = c.Nx = (long)bytes;
        c.Ny = c.Nz = 1;
        finalize_timing(&c, case_name, method, P, (long)bytes, tt, MPI_COMM_WORLD, med, lo, hi);
        int nodes = count_nodes(MPI_COMM_WORLD);
        if (rank == 0)
            emit_csv(&c, case_name, method, P, (long)bytes, "-", "-", c.placement, nodes, med, lo, hi,
                     (long)bytes, 1, true);
        if (bytes > max_bytes / 2) break;
    }
    free(buf);
    free(zero);
    free(t);
    MPI_Finalize();
    return 0;
}
