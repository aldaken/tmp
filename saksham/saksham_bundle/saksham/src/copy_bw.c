/* copy_bw.c - memory copy rate per rank while all ranks copy at the same time.
 *
 * Every rank memcpy's a buffer the size of its share of the tensor (N^3 complex doubles / P),
 * as a redistribution would. Same timing rules as redist_yz.c: barrier, slowest rank per run,
 * median over runs. Used as the hardware reference for evaluations E5/E6.
 *
 *   mpirun -np 16 ./copy_bw -N 512 [--iters 30] [--csv copy.csv] [--placement 1node-together]
 * CSV: P,N,bytes_per_rank,placement,copy_us   (bytes copied per rank per run = bytes_per_rank)
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    long N = 0;
    int iters = 30, warmup = 5;
    const char *csv = NULL, *placement = "";
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-N")) N = atol(argv[i + 1]);
        else if (!strcmp(argv[i], "--iters")) iters = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--csv")) csv = argv[i + 1];
        else if (!strcmp(argv[i], "--placement")) placement = argv[i + 1];
    }
    if (N <= 0) { if (rank == 0) fprintf(stderr, "usage: copy_bw -N n [--iters k] [--csv f]\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    size_t bytes = (size_t)N * N * N * 16 / P;
    char *src = malloc(bytes), *dst = malloc(bytes);
    if (!src || !dst) { fprintf(stderr, "rank %d: out of memory\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    memset(src, 1, bytes);    /* first touch after binding: memory on this rank's socket */
    memset(dst, 0, bytes);
    double *t = malloc(iters * sizeof(double)), *tmax = malloc(iters * sizeof(double));
    for (int it = -warmup; it < iters; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        memcpy(dst, src, bytes);
        double dt = MPI_Wtime() - t0;
        if (it >= 0) t[it] = dt;
    }
    MPI_Reduce(t, tmax, iters, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        qsort(tmax, iters, sizeof(double), cmp);
        double med = (iters % 2) ? tmax[iters / 2] : 0.5 * (tmax[iters / 2 - 1] + tmax[iters / 2]);
        printf("P=%d N=%ld bytes/rank=%zu copy=%.1f us  %.2f GB/s per rank\n", P, N, bytes, 1e6 * med, bytes / med / 1e9);
        if (csv) {
            FILE *f = fopen(csv, "r");
            int fresh = (f == NULL);
            if (f) fclose(f);
            f = fopen(csv, "a");
            if (f) {
                if (fresh) fputs("P,N,bytes_per_rank,placement,copy_us\n", f);
                fprintf(f, "%d,%ld,%zu,%s,%.3f\n", P, N, bytes, placement, 1e6 * med);
                fclose(f);
            }
        }
    }
    free(src); free(dst); free(t); free(tmax);
    MPI_Finalize();
    return 0;
}
