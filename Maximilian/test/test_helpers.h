/**
 * test_helpers.h - everything the experiments share for testing and timing
 *
 * One driver (test/driver.c) runs every experiment. What differs between the
 * experiments (geometry, plan, exchange, reference check) sits behind the
 * ExpOps table below; each test/ops_*.c file fills in one table and is linked
 * into its own binary:
 *
 *   ops_slab_zy.c       bin/test_slab_zy      S05 / S06
 *   ops_slab_zx.c       bin/test_slab_zx      S11 / S12
 *   ops_pencil_m3.c     bin/test_pencil_m3    P05 / P06
 *   ops_pencil_heffte.c bin/test_pencil_heffte P07 / P08
 *
 * Because the driver is shared, all experiments are measured by exactly the
 * same code: same buffers, same warm-up, same barrier, same statistics.
 */
#ifndef TEST_HELPERS_H
#define TEST_HELPERS_H

#include <mpi.h>
#include <stddef.h>

#include "common.h"

/* ========================================================================= */
/*  Command line                                                             */
/* ========================================================================= */

typedef enum { MODE_CHECK = 0, MODE_BENCH } TestMode;

/** How a pencil grid Pr x Pc is chosen for a given P. */
typedef enum {
    GRID_WIDE = 0,  /* Pr <= Pc, as square as possible (P=8 -> 2x4)          */
    GRID_TALL,      /* Pr >= Pc                         (P=8 -> 4x2)          */
    GRID_SQUARE     /* only perfect squares, other P are skipped              */
} GridShape;

typedef struct {
    long      nx, ny, nz;     /* global tensor, x = fastest axis               */
    TestMode  mode;
    int       reps, warmup;   /* bench: measured repetitions / warm-up runs    */
    int       flush_mb;       /* bench: MiB written before every repetition    */
    int       expect_procs;   /* >0: abort if MPI world size differs           */
    int       expect_nodes;   /* >0: abort if the node count differs           */
    const char *csv;          /* bench: CSV file (rank 0 appends one row)      */
    const char *exp_id;       /* experiment label for the CSV, e.g. "P05"      */
    const char *run_id;       /* groups the rows of one make call              */
    GridShape grid;           /* pencil only                                   */
    int       grid_map;       /* pencil only: 0 = row-major, 1 = col-major     */
    int       algorithm;      /* heFFTe only: 0 alltoallv 1 p2p_plined 2 p2p 3 alltoall */
} TestConfig;

/** 0 = continue, 1 = --help shown, -1 = error. */
int tcfg_parse(TestConfig *c, int argc, char **argv, int rank);

const char *grid_map_name(int grid_map);
const char *heffte_algorithm_name(int algorithm);

/* ========================================================================= */
/*  Experiment interface                                                     */
/* ========================================================================= */

typedef struct {
    const TestConfig *cfg;
    int    P, rank;
    int    Pr, Pc;               /* grid actually used (slab: 1 x P)          */
    size_t src_elems, dst_elems; /* local buffer sizes, set by setup()        */
    void  *state;                /* experiment-private data                   */
} ExpCtx;

typedef struct {
    const char *family;   /* "slab_zy", "slab_zx", "pencil_xy"                 */
    const char *method;   /* "M3_alltoallw", "M4_heffte"                       */
    int         is_pencil;
    /** Geometry + plan. 0 = ok, 1 = cannot run (2 GiB int-offset limit),
     *  2 = grid not possible for this P. Collective over MPI_COMM_WORLD. */
    int    (*setup)(ExpCtx *);
    void   (*fill_src)(const ExpCtx *, double *src);
    /** Number of wrong destination elements on this rank. */
    long   (*verify_dst)(const ExpCtx *, const double *dst);
    void   (*exchange)(const ExpCtx *, const double *src, double *dst);
    /** Bytes this rank sends to OTHER ranks. */
    double (*moved_bytes)(const ExpCtx *);
    void   (*teardown)(ExpCtx *);
} ExpOps;

/** Defined by exactly one ops_*.c per binary. */
extern const ExpOps EXP_OPS;

/* ========================================================================= */
/*  Reference data                                                           */
/* ========================================================================= */

/** Unique value of global element (x,y,z): linear index + 1 (exact up to 2^53). */
static inline double ref_value(long x, long y, long z, long Nx, long Ny)
{
    return (double)((z * Ny + y) * Nx + x) + 1.0;
}

/**
 * Fills a local block [nz][ny][nx] whose first element is the global element
 * (x0, y0, z0) - every source and destination layout of the project is such a
 * box, only the box differs.
 */
void box_fill(double *buf, long x0, long nx, long y0, long ny, long z0, long nz,
              long Nx, long Ny);
/** Counts elements of such a box that differ from ref_value(). */
long box_verify(const double *buf, long x0, long nx, long y0, long ny,
                long z0, long nz, long Nx, long Ny);

/** Pencil grid for P: 0 = ok, 1 = not possible (GRID_SQUARE and P no square). */
int grid_pick(int P, GridShape shape, int *Pr, int *Pc);

/* ========================================================================= */
/*  Measurement                                                              */
/* ========================================================================= */

/** Five-number summary; quartiles by linear interpolation (numpy default). */
typedef struct { double min, q1, median, q3, max; } Summary;
Summary summary_compute(const double *x, int n);

int count_nodes(MPI_Comm comm);
/** Largest number of ranks on one node. */
int max_ranks_per_node(MPI_Comm comm);

/**
 * Checks the process binding as the OS sees it (sched_getaffinity + sysfs
 * topology). Collective. Returns a label for the CSV:
 *   "core"     every rank is bound to exactly one physical core, no two ranks
 *              of a node share a core            -> comparable timings
 *   "shared"   bound, but some ranks share a core
 *   "none"     at least one rank may run on several cores (not pinned)
 * `cpus` (rank 0 only, may be NULL) receives the first logical CPU of every
 * rank on rank 0's node, in node-rank order, e.g. "0 1 2 3".
 */
const char *pinning_check(MPI_Comm comm, char *cpus, size_t cpus_len);

typedef struct {
    int     P, nodes, ranks_per_node, Pr, Pc;
    const char *pinning, *cpus;
    double  moved_bytes, setup_s;
    Summary t;           /* seconds, per repetition the slowest rank */
} BenchRow;

/** Appends one row to cfg->csv (header first if the file is empty). Rank 0 only. */
void csv_append(const TestConfig *c, const ExpOps *ops, const BenchRow *r);

void test_fatal(const char *fmt, ...);

#endif /* TEST_HELPERS_H */
