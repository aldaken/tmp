/**
 * test_helpers.c - shared test code (see test_helpers.h)
 */
#define _GNU_SOURCE /* sched_getaffinity, CPU_* macros */
#include "test_helpers.h"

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

const char *heffte_algorithm_name(int a)
{
    return (a >= 0 && a < 4) ? ALG_NAMES[a] : "?";
}

void tcfg_usage(const char *prog)
{
    printf("usage: mpirun -n P %s --mode check|bench [options]\n"
           "  -N n                   cube n x n x n (bench needs a cube)\n"
           "  --shape NXxNYxNZ       any shape (check)\n"
           "  --iters N / --warmup N timed / untimed exchanges      (../../common.h)\n"
           "  --id ID --csv F --raw F --placement NAME              (../../common.h)\n"
           "  --flush-mb N           write N MiB before each timed exchange\n"
           "  --expect-procs N       abort unless the world has N ranks\n"
           "  --expect-nodes N       abort unless the ranks span N nodes\n"
           "  --grid wide|tall|square  pencil grid for P            default wide\n"
           "  --grid-map row|col       rank -> grid mapping         default row\n"
           "  --algorithm NAME       heFFTe: alltoallv|p2p_plined|p2p|alltoall\n",
           prog);
}

static int bad(int rank, const char *what, const char *arg)
{
    if (rank == 0) fprintf(stderr, "[argument error] %s: %s\n", what, arg);
    return -1;
}

int tcfg_parse(TestConfig *c, int argc, char **argv, int rank)
{
    static const char *const common_with_value[] =
        { "-N", "--iters", "--warmup", "--id", "--csv", "--raw", "--placement" };
    static const char *const common_flags[] =
        { "-check", "-no-check", "-v", "-h", "--help" };

    memset(c, 0, sizeof *c);
    c->nx = c->ny = c->nz = 0;
    c->mode = MODE_CHECK;
    long n_cube = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        int known = 0;
        for (size_t k = 0; k < sizeof common_flags / sizeof *common_flags; k++)
            if (!strcmp(a, common_flags[k])) known = 1;
        if (known) continue;
        for (size_t k = 0; k < sizeof common_with_value / sizeof *common_with_value; k++)
            if (!strcmp(a, common_with_value[k])) known = 1;
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!v) return bad(rank, "missing value", a);
        i++;
        if (known) {
            if (!strcmp(a, "-N")) n_cube = atol(v);
            continue;
        }
        if (!strcmp(a, "--mode")) {
            if      (!strcmp(v, "check")) c->mode = MODE_CHECK;
            else if (!strcmp(v, "bench")) c->mode = MODE_BENCH;
            else return bad(rank, "check|bench expected", v);
        } else if (!strcmp(a, "--shape")) {
            if (sscanf(v, "%ldx%ldx%ld", &c->nx, &c->ny, &c->nz) != 3)
                return bad(rank, "NXxNYxNZ expected", v);
        } else if (!strcmp(a, "--flush-mb"))     c->flush_mb = atoi(v);
        else if (!strcmp(a, "--expect-procs"))   c->expect_procs = atoi(v);
        else if (!strcmp(a, "--expect-nodes"))   c->expect_nodes = atoi(v);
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
    if (c->nx == 0 && n_cube > 0) c->nx = c->ny = c->nz = n_cube;
    if (c->nx < 1 || c->ny < 1 || c->nz < 1)
        return bad(rank, "give -N n or --shape NXxNYxNZ, every axis >= 1", "shape");
    if (c->mode == MODE_BENCH && !(c->nx == c->ny && c->ny == c->nz))
        return bad(rank, "bench needs a cube (CSV column N)", "--shape");
    if (c->flush_mb < 0) return bad(rank, "invalid number", "--flush-mb");
    return 0;
}

/* ========================================================================= */
/*  Reference data                                                           */
/* ========================================================================= */

void box_fill(elem_t *buf, long x0, long nx, long y0, long ny, long z0, long nz,
              long Nx, long Ny)
{
    for (long k = 0; k < nz; k++)
        for (long j = 0; j < ny; j++) {
            elem_t *row = buf + ((size_t)k * ny + j) * nx;
            for (long i = 0; i < nx; i++) row[i] = ref_value(x0 + i, y0 + j, z0 + k, Nx, Ny);
        }
}

long box_verify(const elem_t *buf, long x0, long nx, long y0, long ny,
                long z0, long nz, long Nx, long Ny)
{
    long bad_elems = 0;
    for (long k = 0; k < nz; k++)
        for (long j = 0; j < ny; j++) {
            const elem_t *row = buf + ((size_t)k * ny + j) * nx;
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
/*  Placement                                                                */
/* ========================================================================= */

static long read_long(const char *path, long fallback)
{
    long v = fallback;
    FILE *f = fopen(path, "r");
    if (f) { if (fscanf(f, "%ld", &v) != 1) v = fallback; fclose(f); }
    return v;
}

/* Physical core of a logical CPU = lowest CPU number among its hardware
 * threads (core_cpus_list / thread_siblings_list). core_id alone is not
 * unique on every machine. Falls back to the CPU number itself. */
static long core_of_cpu(int cpu)
{
    static const char *const names[] = { "core_cpus_list", "thread_siblings_list" };
    char path[128];
    for (int k = 0; k < 2; k++) {
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, names[k]);
        const long first = read_long(path, -1);
        if (first >= 0) return first;
    }
    return cpu;
}

static long socket_of_cpu(int cpu)
{
    char path[128];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
    return read_long(path, 0);
}

/* Distinct socket ids of this node (online CPUs), sorted; returns how many. */
static int node_sockets(long *ids, int max)
{
    int n = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/physical_package_id", cpu);
        const long s = read_long(path, -1);
        if (s < 0) continue;
        int seen = 0;
        for (int i = 0; i < n; i++) if (ids[i] == s) seen = 1;
        if (!seen && n < max) ids[n++] = s;
    }
    for (int i = 1; i < n; i++) /* insertion sort, n is tiny */
        for (int j = i; j > 0 && ids[j - 1] > ids[j]; j--) { long t = ids[j]; ids[j] = ids[j - 1]; ids[j - 1] = t; }
    if (n == 0) { ids[0] = 0; n = 1; }
    return n;
}

int pinning_check(MPI_Comm comm, char *label, size_t len)
{
    /* 1. This rank: its one physical core and socket, or -1 if not pinned. */
    long me[2] = { -1, -1 };
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof set, &set) == 0) {
        int first = 1;
        for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
            if (!CPU_ISSET(cpu, &set)) continue;
            const long c = core_of_cpu(cpu);
            if (first) { me[0] = c; me[1] = socket_of_cpu(cpu); first = 0; }
            else if (c != me[0]) { me[0] = me[1] = -1; break; } /* spans 2+ cores */
        }
    }

    /* 2. Per node: duplicates and ranks per socket. */
    MPI_Comm node;
    int nrank, nsize, rank;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_split_type(comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &nrank);
    MPI_Comm_size(node, &nsize);
    long *all = (nrank == 0) ? malloc((size_t)nsize * 2 * sizeof(long)) : NULL;
    if (nrank == 0 && !all) test_fatal("malloc failed");
    MPI_Gather(me, 2, MPI_LONG, all, 2, MPI_LONG, 0, node);

    int state = 0; /* 0 equal, 1 unequal sockets, 2 shared core, 3 unpinned */
    char text[256] = "";
    if (nrank == 0) {
        long sock[64];
        int per[64] = {0};
        const int ns = node_sockets(sock, 64);
        for (int i = 0; i < nsize; i++) {
            if (all[2 * i] < 0) { state = 3; break; }
            for (int j = 0; j < i; j++)
                if (all[2 * j] == all[2 * i] && state < 2) state = 2;
            for (int s = 0; s < ns; s++) if (sock[s] == all[2 * i + 1]) per[s]++;
        }
        if (state < 2)
            for (int s = 1; s < ns; s++) if (per[s] != per[0]) state = 1;
        size_t used = 0;
        for (int s = 0; s < ns && used + 12 < sizeof text; s++)
            used += (size_t)snprintf(text + used, sizeof text - used, s ? "+%d" : "%d", per[s]);
    }
    int worst = 0;
    MPI_Allreduce(&state, &worst, 1, MPI_INT, MPI_MAX, comm);
    if (rank == 0 && label && len > 0) /* world rank 0 is node rank 0 of its node */
        snprintf(label, len, "%s", worst == 3 ? "unpinned" : worst == 2 ? "shared" : text);
    free(all);
    MPI_Comm_free(&node);
    return worst != 0;
}
