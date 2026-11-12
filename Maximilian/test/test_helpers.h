/**
 * test_helpers.h - helper functions only for tests and benchmarking

 */
#ifndef TEST_HELPERS_H
#define TEST_HELPERS_H

#include <mpi.h>

#include "common.h"

/* ------------------------------ cmd ---------------------------- */

typedef struct {
    long nx, ny, nz;       /* global tensor shape (x fastest axis)                    */
    int  reps, warmup;     /* Benchmark: measure runs / warmups                       */
    int  flush_mb;         /* >0: write through this many MiB before each measurement */
    int  expect_nodes;     /* >0: abort if the actual number of nodes differs         */
    int  do_check;         /* check for correctness                                   */
    int  do_bench;         /* timing                                                  */
} TestConfig;

void tcfg_defaults(TestConfig *c);
/** 0 = continue, 1 = --help displayed, -1 = error. */
int  tcfg_parse(TestConfig *c, int argc, char **argv, int rank);

/* ------------------------------ correctness ------------------------------ */

/** Quelle mit eindeutigem Wert pro globalem Index fuellen (Index + 1). */
void   slabzy_fill_src(const SlabZY *g, double *src);
/** Ziel mit -1.0 ("Gift") fuellen, damit nicht angekommene Daten auffallen. */
void   slabzy_poison_dst(const SlabZY *g, double *dst);
/** Zaehlt lokal falsche Zielelemente (0 = korrekt). */
long   slabzy_verify_dst(const SlabZY *g, const double *dst);
/** Bytes, die dieser Rang an ANDERE Raenge schickt. */
double slabzy_bytes_sent_offrank(const SlabZY *g);

/* ------------------------------ measurement ---------------------------------- */

typedef struct { double min, median, mean, max, stddev; } Stats;
Stats stats_compute(const double *x, int n);

int  count_nodes(MPI_Comm comm);

void test_fatal(const char *fmt, ...);

void print_bench(const TestConfig *c, int P, int nodes, const Stats *t,
                 double t_imb_median, double t_setup,
                 double tensor_bytes, double moved_bytes);

#endif /* TEST_HELPERS_H */
