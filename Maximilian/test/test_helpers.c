/**
 * test_helpers.c - shared test and measurement code (see test_helpers.h)
 */
#define _GNU_SOURCE /* sched_getaffinity, CPU_* macros */
#include "test_helpers.h"

#include <math.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/*  Errors                                                                   */
/* ========================================================================= */

void test_fatal(const char *fmt, ...)
{
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "[error, rank %d] ", rank);
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

/* ========================================================================= */
/*  Command line                                                             */
/* ========================================================================= */

static const char *const ALG_NAMES[] = { "alltoallv", "p2p_plined", "p2p", "alltoall" };

const char *grid_map_name(int grid_map) { return grid_map ? "col" : "row"; }

const char *heffte_algorithm_name(int a)
{
    return (a >= 0 && a < 4) ? ALG_NAMES[a] : "?";
}

static void usage(const char *prog)
{
    printf("usage: mpirun -n P %s --mode check|bench [options]\n"
           "  --shape NXxNYxNZ        global tensor (x fastest)      default 64x64x64\n"
           "  --reps N / --warmup N   bench repetitions / warm-ups   default 20 / 3\n"
           "  --flush-mb N            write N MiB before each rep    default 0\n"
           "  --expect-procs N        abort unless the world has N ranks\n"
           "  --expect-nodes N        abort unless the ranks span N nodes\n"
           "  --csv FILE              bench: append one result row\n"
           "  --exp ID / --run-id ID  labels stored in the CSV\n"
           "  --grid wide|tall|square pencil grid for P             default wide\n"
           "  --grid-map row|col      rank -> grid mapping          default row\n"
           "  --algorithm NAME        heFFTe: alltoallv|p2p_plined|p2p|alltoall\n",
           prog);
}

static int bad(int rank, const char *what, const char *arg)
{
    if (rank == 0) fprintf(stderr, "[argument error] %s: %s\n", what, arg);
    return -1;
}

int tcfg_parse(TestConfig *c, int argc, char **argv, int rank)
{
    memset(c, 0, sizeof *c);
    c->nx = c->ny = c->nz = 64;
    c->mode = MODE_CHECK;
    c->reps = 20;
    c->warmup = 3;
    c->exp_id = "-";
    c->run_id = "-";

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            if (rank == 0) usage(argv[0]);
            return 1;
        }
        if (!v) return bad(rank, "missing value", a);
        i++;
        if (!strcmp(a, "--mode")) {
            if      (!strcmp(v, "check")) c->mode = MODE_CHECK;
            else if (!strcmp(v, "bench")) c->mode = MODE_BENCH;
            else return bad(rank, "check|bench expected", v);
        } else if (!strcmp(a, "--shape")) {
            if (sscanf(v, "%ldx%ldx%ld", &c->nx, &c->ny, &c->nz) != 3)
                return bad(rank, "NXxNYxNZ expected", v);
        } else if (!strcmp(a, "--reps"))         c->reps = atoi(v);
        else if (!strcmp(a, "--warmup"))         c->warmup = atoi(v);
        else if (!strcmp(a, "--flush-mb"))       c->flush_mb = atoi(v);
        else if (!strcmp(a, "--expect-procs"))   c->expect_procs = atoi(v);
        else if (!strcmp(a, "--expect-nodes"))   c->expect_nodes = atoi(v);
        else if (!strcmp(a, "--csv"))            c->csv = v;
        else if (!strcmp(a, "--exp"))            c->exp_id = v;
        else if (!strcmp(a, "--run-id"))         c->run_id = v;
        else if (!strcmp(a, "--grid")) {
            if      (!strcmp(v, "wide"))   c->grid = GRID_WIDE;
            else if (!strcmp(v, "tall"))   c->grid = GRID_TALL;
            else if (!strcmp(v, "square")) c->grid = GRID_SQUARE;
            else return bad(rank, "wide|tall|square expected", v);
        } else if (!strcmp(a, "--grid-map")) {
            if      (!strcmp(v, "row")) c->grid_map = 0;
            else if (!strcmp(v, "col")) c->grid_map = 1;
            else return bad(rank, "row|col expected", v);
        } else if (!strcmp(a, "--algorithm")) {
            c->algorithm = -1;
            for (int k = 0; k < 4; k++) if (!strcmp(v, ALG_NAMES[k])) c->algorithm = k;
            if (c->algorithm < 0) return bad(rank, "alltoallv|p2p_plined|p2p|alltoall expected", v);
        } else {
            return bad(rank, "unknown option", a);
        }
    }
    if (c->nx < 1 || c->ny < 1 || c->nz < 1)
        return bad(rank, "every axis must be >= 1", "--shape");
    if (c->reps < 1 || c->warmup < 0 || c->flush_mb < 0)
        return bad(rank, "invalid number", "--reps/--warmup/--flush-mb");
    if (c->mode == MODE_BENCH && !c->csv)
        return bad(rank, "bench needs a result file", "--csv");
    return 0;
}

/* ========================================================================= */
/*  Reference data                                                           */
/* ========================================================================= */

void box_fill(double *buf, long x0, long nx, long y0, long ny, long z0, long nz,
              long Nx, long Ny)
{
    for (long k = 0; k < nz; k++)
        for (long j = 0; j < ny; j++) {
            double *row = buf + ((size_t)k * ny + j) * nx;
            for (long i = 0; i < nx; i++) row[i] = ref_value(x0 + i, y0 + j, z0 + k, Nx, Ny);
        }
}

long box_verify(const double *buf, long x0, long nx, long y0, long ny,
                long z0, long nz, long Nx, long Ny)
{
    long bad_elems = 0;
    for (long k = 0; k < nz; k++)
        for (long j = 0; j < ny; j++) {
            const double *row = buf + ((size_t)k * ny + j) * nx;
            for (long i = 0; i < nx; i++)
                if (row[i] != ref_value(x0 + i, y0 + j, z0 + k, Nx, Ny)) bad_elems++;
        }
    return bad_elems;
}

int grid_pick(int P, GridShape shape, int *Pr, int *Pc)
{
    int small = 1; /* largest divisor of P with small^2 <= P */
    for (int d = 1; (long)d * d <= P; d++)
        if (P % d == 0) small = d;
    const int large = P / small;
    if (shape == GRID_SQUARE && small != large) return 1;
    if (shape == GRID_TALL) { *Pr = large; *Pc = small; }
    else                    { *Pr = small; *Pc = large; }
    return 0;
}

/* ========================================================================= */
/*  Statistics                                                               */
/* ========================================================================= */

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Quantile p of sorted s[0..n): linear interpolation between closest ranks
 * (Hyndman & Fan type 7, the default of numpy and R). */
static double quantile_sorted(const double *s, int n, double p)
{
    const double h  = (n - 1) * p;
    const int    lo = (int)floor(h);
    const int    hi = (lo + 1 < n) ? lo + 1 : lo;
    return s[lo] + (h - lo) * (s[hi] - s[lo]);
}

Summary summary_compute(const double *x, int n)
{
    Summary s = {0, 0, 0, 0, 0};
    if (n <= 0) return s;
    double *t = xmalloc((size_t)n * sizeof(double));
    memcpy(t, x, (size_t)n * sizeof(double));
    qsort(t, (size_t)n, sizeof(double), cmp_double);
    s.min    = t[0];
    s.q1     = quantile_sorted(t, n, 0.25);
    s.median = quantile_sorted(t, n, 0.50);
    s.q3     = quantile_sorted(t, n, 0.75);
    s.max    = t[n - 1];
    free(t);
    return s;
}

/* ========================================================================= */
/*  Placement                                                                */
/* ========================================================================= */

int count_nodes(MPI_Comm comm)
{
    MPI_Comm node;
    int node_rank, leader, total;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &node_rank);
    leader = (node_rank == 0);
    MPI_Allreduce(&leader, &total, 1, MPI_INT, MPI_SUM, comm);
    MPI_Comm_free(&node);
    return total;
}

int max_ranks_per_node(MPI_Comm comm)
{
    MPI_Comm node;
    int n, mx;
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_size(node, &n);
    MPI_Allreduce(&n, &mx, 1, MPI_INT, MPI_MAX, comm);
    MPI_Comm_free(&node);
    return mx;
}

/* Physical core of a logical CPU, identified by the lowest CPU number among
 * its hardware threads (sysfs core_cpus_list / thread_siblings_list). core_id
 * alone is NOT unique: on heterogeneous chips (e.g. GB10: Cortex-X925 +
 * Cortex-A725) two different cores can report the same core_id. Falls back to
 * the CPU number itself (= every CPU is a core) if sysfs has no topology. */
static long core_of_cpu(int cpu)
{
    static const char *const names[] = { "core_cpus_list", "thread_siblings_list" };
    for (int k = 0; k < 2; k++) {
        char path[128];
        long first = -1;
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, names[k]);
        FILE *f = fopen(path, "r");
        if (!f) continue;
        if (fscanf(f, "%ld", &first) != 1) first = -1;
        fclose(f);
        if (first >= 0) return first;
    }
    return cpu;
}

const char *pinning_check(MPI_Comm comm, char *cpus, size_t cpus_len)
{
    /* 1. This rank: the one physical core it may run on, or -1. */
    long my_core = -1;
    int  first_cpu = -1;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (!CPU_ISSET(cpu, &set)) continue;
            const long c = core_of_cpu(cpu);
            if (first_cpu < 0) { first_cpu = cpu; my_core = c; }
            else if (c != my_core) { my_core = -1; break; } /* spans 2+ cores */
        }
    }

    /* 2. Per node: gather the cores, look for duplicates. */
    MPI_Comm node;
    int nrank, nsize, rank;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &nrank);
    MPI_Comm_size(node, &nsize);

    long *cores = (nrank == 0) ? xmalloc((size_t)nsize * sizeof(long)) : NULL;
    int  *firsts = (nrank == 0) ? xmalloc((size_t)nsize * sizeof(int)) : NULL;
    MPI_Gather(&my_core, 1, MPI_LONG, cores, 1, MPI_LONG, 0, node);
    MPI_Gather(&first_cpu, 1, MPI_INT, firsts, 1, MPI_INT, 0, node);

    int state = 0; /* 0 core, 1 shared, 2 none (max over nodes wins) */
    if (nrank == 0) {
        for (int i = 0; i < nsize && state < 2; i++) {
            if (cores[i] < 0) { state = 2; break; }
            for (int j = 0; j < i; j++) if (cores[j] == cores[i]) state = 1;
        }
        if (rank == 0 && cpus && cpus_len > 0) { /* world rank 0 is node rank 0 of its node */
            size_t used = 0;
            cpus[0] = '\0';
            for (int i = 0; i < nsize && used + 12 < cpus_len; i++)
                used += (size_t)snprintf(cpus + used, cpus_len - used, i ? " %d" : "%d", firsts[i]);
        }
    }
    int worst = 0;
    MPI_Allreduce(&state, &worst, 1, MPI_INT, MPI_MAX, comm);
    free(cores);
    free(firsts);
    MPI_Comm_free(&node);
    return worst == 0 ? "core" : worst == 1 ? "shared" : "none";
}

/* ========================================================================= */
/*  CSV                                                                      */
/* ========================================================================= */

void csv_append(const TestConfig *c, const ExpOps *ops, const BenchRow *r)
{
    FILE *f = fopen(c->csv, "a");
    if (!f) test_fatal("cannot open %s for writing", c->csv);
    fseek(f, 0, SEEK_END);
    if (ftell(f) == 0)
        fprintf(f, "run_id,experiment,family,method,Nx,Ny,Nz,P,nodes,ranks_per_node,"
                   "Pr,Pc,grid_map,algorithm,reps,warmup,flush_mb,pinning,cpus_node0,"
                   "moved_bytes,setup_us,min_us,q1_us,median_us,q3_us,max_us\n");

    const char *gm  = ops->is_pencil ? grid_map_name(c->grid_map) : "-";
    const char *alg = !strcmp(ops->method, "M4_heffte") ? heffte_algorithm_name(c->algorithm)
                    : "alltoallw";
    fprintf(f, "%s,%s,%s,%s,%ld,%ld,%ld,%d,%d,%d,%d,%d,%s,%s,%d,%d,%d,%s,%s,"
               "%.0f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
            c->run_id, c->exp_id, ops->family, ops->method, c->nx, c->ny, c->nz,
            r->P, r->nodes, r->ranks_per_node, r->Pr, r->Pc, gm, alg,
            c->reps, c->warmup, c->flush_mb, r->pinning, r->cpus,
            r->moved_bytes, r->setup_s * 1e6,
            r->t.min * 1e6, r->t.q1 * 1e6, r->t.median * 1e6, r->t.q3 * 1e6, r->t.max * 1e6);
    if (fclose(f) != 0) test_fatal("writing %s failed", c->csv);
}
