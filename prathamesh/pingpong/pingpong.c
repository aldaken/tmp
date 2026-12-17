/*
 * pingpong.c — measure MPI latency (alpha) and bandwidth (beta) for the
 * DPHPC redistribution benchmark's alpha-beta model.
 *
 * Pairing: with P ranks (P even), rank r < P/2 is paired with rank r + P/2.
 * All P/2 pairs run at the same time, so:
 *   - P = 2                     -> classic ping-pong (one pair)
 *   - P = 2k, k ranks per node  -> k pairs sharing each node's network card
 * Launch with a BLOCK distribution (ranks 0..k-1 on node A, k..2k-1 on node B)
 * so every pair crosses the network. Use one node to measure in-node copying.
 *
 * Output: CSV on stdout (rank 0). Lines starting with '#' are metadata.
 * With -r FILE, every timed sample of every pair is also written to FILE
 * (pair,bytes,sample,oneway_us), so fit.py can compute confidence intervals.
 *
 * Usage: pingpong [-m min_bytes] [-M max_bytes] [-s samples] [-w warmup] [-r raw.csv]
 */
#define _POSIX_C_SOURCE 200809L
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Quantile of a sorted array (linear interpolation). */
static double quantile(const double *v, int n, double q) {
    double pos = q * (n - 1);
    int i = (int)pos;
    if (i >= n - 1) return v[n - 1];
    return v[i] + (pos - i) * (v[i + 1] - v[i]);
}

/* Round trips per sample: enough that one sample lasts well above timer
 * resolution for small messages, but stays short for large ones. */
static int inner_reps(size_t bytes) {
    size_t r = ((size_t)1 << 22) / (bytes ? bytes : 1);
    if (r < 1) r = 1;
    if (r > 1000) r = 1000;
    return (int)r;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    size_t min_bytes = 8, max_bytes = (size_t)64 << 20;
    int samples = 50, warmup = 10, opt;
    const char *raw_path = NULL;
    while ((opt = getopt(argc, argv, "m:M:s:w:r:")) != -1) {
        switch (opt) {
        case 'm': min_bytes = strtoull(optarg, NULL, 10); break;
        case 'M': max_bytes = strtoull(optarg, NULL, 10); break;
        case 's': samples = atoi(optarg); break;
        case 'w': warmup = atoi(optarg); break;
        case 'r': raw_path = optarg; break;
        default:
            if (rank == 0)
                fprintf(stderr, "usage: %s [-m min] [-M max] [-s samples] [-w warmup] [-r raw.csv]\n", argv[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    if (size < 2 || size % 2 != 0) {
        if (rank == 0) fprintf(stderr, "error: need an even number of ranks >= 2\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    const int half = size / 2;
    const int is_left = rank < half;
    const int partner = is_left ? rank + half : rank - half;

    /* ---- Placement report: which host each rank runs on ---- */
    char host[MPI_MAX_PROCESSOR_NAME];
    int hlen;
    MPI_Get_processor_name(host, &hlen);
    char *hosts = NULL;
    if (rank == 0) hosts = malloc((size_t)size * MPI_MAX_PROCESSOR_NAME);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR,
               hosts, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    int cross_pairs = 0;
    if (rank == 0) {
        for (int r = 0; r < half; r++)
            if (strcmp(hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME,
                       hosts + (size_t)(r + half) * MPI_MAX_PROCESSOR_NAME) != 0)
                cross_pairs++;
        printf("# pairs=%d cross_node_pairs=%d samples=%d warmup=%d\n",
               half, cross_pairs, samples, warmup);
        for (int r = 0; r < size; r++)
            printf("# rank %d on %s\n", r, hosts + (size_t)r * MPI_MAX_PROCESSOR_NAME);
        printf("pairs,cross_node,bytes,oneway_us_median,oneway_us_p25_pair0,oneway_us_p75_pair0,"
               "oneway_us_worst_pair,bw_GBps_per_pair,bw_GBps_aggregate\n");
        fflush(stdout);
        free(hosts);
    }
    const char *placement = (rank == 0)
        ? (cross_pairs == half ? "yes" : cross_pairs == 0 ? "no" : "mixed") : "";

    /* ---- Buffers (touched so pages are mapped before timing) ---- */
    char *buf = malloc(max_bytes ? max_bytes : 1);
    if (!buf) { fprintf(stderr, "rank %d: malloc failed\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    memset(buf, rank & 0xff, max_bytes);

    double *t = malloc(sizeof(double) * (size_t)samples);
    double *all_med = (rank == 0) ? malloc(sizeof(double) * (size_t)size) : NULL;

    /* Raw samples: every rank passes the same -r, so all take part in the gather. */
    FILE *raw = NULL;
    double *all_t = NULL;
    if (raw_path && rank == 0) {
        raw = fopen(raw_path, "w");
        all_t = malloc(sizeof(double) * (size_t)size * (size_t)samples);
        if (!raw || !all_t) { perror(raw_path); MPI_Abort(MPI_COMM_WORLD, 1); }
        fprintf(raw, "pair,bytes,sample,oneway_us\n");
    }

    for (size_t bytes = min_bytes; bytes <= max_bytes; bytes *= 2) {
        const int inner = inner_reps(bytes);

        for (int s = -warmup; s < samples; s++) {
            MPI_Barrier(MPI_COMM_WORLD);   /* all pairs start together */
            double t0 = MPI_Wtime();
            for (int i = 0; i < inner; i++) {
                if (is_left) {
                    MPI_Send(buf, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD);
                    MPI_Recv(buf, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(buf, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    MPI_Send(buf, (int)bytes, MPI_BYTE, partner, 0, MPI_COMM_WORLD);
                }
            }
            double dt = MPI_Wtime() - t0;
            if (s >= 0) t[s] = dt / (2.0 * inner) * 1e6;   /* one-way time, µs */
        }

        /* Raw samples in time order, before sorting; pair r = left rank r. */
        if (raw_path) {
            MPI_Gather(t, samples, MPI_DOUBLE, all_t, samples, MPI_DOUBLE, 0, MPI_COMM_WORLD);
            if (rank == 0)
                for (int r = 0; r < half; r++)
                    for (int s = 0; s < samples; s++)
                        fprintf(raw, "%d,%zu,%d,%.4f\n", r, bytes, s, all_t[(size_t)r * samples + s]);
        }

        /* Each left rank summarises its own pair; right ranks report -1. */
        qsort(t, (size_t)samples, sizeof(double), cmp_double);
        double med = is_left ? quantile(t, samples, 0.5) : -1.0;
        double p25 = quantile(t, samples, 0.25), p75 = quantile(t, samples, 0.75);
        MPI_Gather(&med, 1, MPI_DOUBLE, all_med, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        if (rank == 0) {
            /* Pair medians live in all_med[0 .. half-1]. */
            qsort(all_med, (size_t)half, sizeof(double), cmp_double);
            double pair_median = quantile(all_med, half, 0.5);
            double worst = all_med[half - 1];
            double bw_pair = bytes / (pair_median * 1e-6) / 1e9;   /* GB/s */
            double bw_agg  = half * bytes / (worst * 1e-6) / 1e9;  /* GB/s, limited by slowest pair */
            printf("%d,%s,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n",
                   half, placement, bytes, pair_median, p25, p75, worst, bw_pair, bw_agg);
            fflush(stdout);
        }
        if (bytes > max_bytes / 2) break;   /* avoid overflow on the doubling */
    }

    if (raw) fclose(raw);
    free(t); free(buf); free(all_med); free(all_t);
    MPI_Finalize();
    return 0;
}
