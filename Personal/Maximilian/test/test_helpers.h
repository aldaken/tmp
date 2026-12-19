/**
 * test_helpers.h - everything the experiments share for testing and timing
 *
 * One driver (test/driver.c) runs every experiment. What differs between the
 * experiments (geometry, plan, exchange, reference check) sits behind the
 * ExpOps table below; each test/ops_*.c file fills in one table and is linked
 * into its own binary:
 *
 *   ops_slab_zy.c        bin/test_slab_zy        S05 / S06
 *   ops_slab_zx.c        bin/test_slab_zx        S11 / S12
 *   ops_pencil_m3.c      bin/test_pencil_m3      P05 / P06
 *   ops_pencil_heffte.c  bin/test_pencil_heffte  P07 / P08
 *
 * Timing statistics (median + 95 % CI) and the CSV format come from the
 * project-wide ../../common.h (two levels above Personal/Maximilian/), so every benchmark
 * of the project writes the same columns. This header holds only what is
 * specific to these experiments.
 */
#ifndef TEST_HELPERS_H
#define TEST_HELPERS_H

#include <mpi.h>
#include <stddef.h>

#include "common.h" /* Personal/Maximilian/common.h: block_range, Slab, ExchangePlan, ... */

/* ========================================================================= */
/*  Command line (options in addition to ../../common.h's parse_input)          */
/* ========================================================================= */

typedef enum { MODE_CHECK = 0, MODE_BENCH } TestMode;

/** How a pencil grid Pr x Pc is chosen for a given P. */
typedef enum {
    GRID_WIDE = 0,  /* Pr <= Pc, as square as possible (P=8 -> 2x4)          */
    GRID_TALL,      /* Pr >= Pc                         (P=8 -> 4x2)          */
    GRID_SQUARE     /* only perfect squares, other P are skipped              */
} GridShape;

typedef struct {
    long      nx, ny, nz;     /* global tensor (x fastest); -N n sets n x n x n */
    TestMode  mode;
    int       flush_mb;       /* bench: MiB written before every repetition    */
    int       expect_procs;   /* >0: abort if MPI world size differs           */
    int       expect_nodes;   /* >0: abort if the node count differs           */
    GridShape grid;           /* pencil only                                   */
    int       grid_map;       /* pencil only: 0 = row-major, 1 = col-major     */
    int       algorithm;      /* heFFTe only: 0 alltoallv 1 p2p_plined 2 p2p 3 alltoall */
} TestConfig;

/**
 * Parses the options of this driver and skips those of ../../common.h's
 * parse_input (-N --iters --warmup --id --csv --raw --placement -check
 * -no-check -v -h). 0 = continue, -1 = error.
 */
int tcfg_parse(TestConfig *c, int argc, char **argv, int rank);
void tcfg_usage(const char *prog);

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
    const char *skip_reason;     /* set by setup() when it returns 1          */
} ExpCtx;

typedef struct {
    const char *case_name; /* CSV "case":   slab_zy, slab_zx, pencil_xy         */
    int         is_heffte; /* CSV "method": alltoallw or heffte_<algorithm>     */
    /** Geometry + plan. 0 = ok, 1 = cannot run (skip_reason says why),
     *  2 = grid not possible for this P. Collective over MPI_COMM_WORLD. */
    int    (*setup)(ExpCtx *);
    void   (*fill_src)(const ExpCtx *, elem_t *src);
    /** Number of wrong destination elements on this rank. */
    long   (*verify_dst)(const ExpCtx *, const elem_t *dst);
    void   (*exchange)(const ExpCtx *, const elem_t *src, elem_t *dst);
    /** Bytes this rank sends to OTHER ranks. */
    long   (*bytes_sent)(const ExpCtx *);
    /** Number of OTHER ranks this rank sends a non-empty block to. */
    long   (*msgs_sent)(const ExpCtx *);
    /** Process grids as "gx x gy x gz" (ranks along x, y, z). */
    void   (*grids)(const ExpCtx *, char *from, char *to, size_t len);
    void   (*teardown)(ExpCtx *);
} ExpOps;

/** Defined by exactly one ops_*.c per binary. */
extern const ExpOps EXP_OPS;

/* ========================================================================= */
/*  Reference data                                                           */
/* ========================================================================= */

/**
 * Unique value of global element (x,y,z): real part = linear index + 1,
 * imaginary part = -(linear index + 1). A lost or swapped half of a 16-byte
 * element therefore shows up as a mismatch. Exact up to 2^53.
 */
static inline elem_t ref_value(long x, long y, long z, long Nx, long Ny)
{
    const double v = (double)((z * Ny + y) * Nx + x) + 1.0;
    return CMPLX(v, -v);
}

/**
 * Fills a local block [nz][ny][nx] whose first element is the global element
 * (x0, y0, z0) - every source and destination layout of the project is such a
 * box, only the box differs.
 */
void box_fill(elem_t *buf, long x0, long nx, long y0, long ny, long z0, long nz,
              long Nx, long Ny);
/** Counts elements of such a box that differ from ref_value(). */
long box_verify(const elem_t *buf, long x0, long nx, long y0, long ny,
                long z0, long nz, long Nx, long Ny);

/** Pencil grid for P: 0 = ok, 1 = not possible (GRID_SQUARE and P no square). */
int grid_pick(int P, GridShape shape, int *Pr, int *Pc);

/* ========================================================================= */
/*  Placement                                                                */
/* ========================================================================= */

/**
 * Checks the binding the OS reports (sched_getaffinity + sysfs topology) and
 * how the ranks of each node are spread over its sockets. Collective.
 *
 * Returns 0 if every rank is bound to exactly one physical core, no two ranks
 * of a node share a core and every node has the same number of ranks on each
 * of its sockets; 1 otherwise. On rank 0, `label` receives what goes into the
 * CSV placement column after the launcher's placement name:
 *   "4+4"        ranks per socket on rank 0's node (equal pinning)
 *   "8+0"        bound, but sockets unequally used
 *   "unpinned"   some rank may run on several cores
 *   "shared"     two ranks bound to the same core
 */
int pinning_check(MPI_Comm comm, char *label, size_t len);

void test_fatal(const char *fmt, ...);

#endif /* TEST_HELPERS_H */
