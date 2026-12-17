/* redist_yz.c - benchmark for 3D tensor redistribution (Saksham's rows of the plan)
 *
 * Cases (see the "Experiments" sheet):
 *   ypencil_zpencil  y-pencils -> z-pencils  rows P15-P20  (x not cut: long strips)
 *                    only ranks in the same grid column exchange (sub-communicator)
 *   block_zslab      3D blocks -> z-slabs    rows B11-B12  (sparse: only overlapping ranks talk)
 * Methods:
 *   alltoallw        M3: MPI subarray datatypes + MPI_Alltoallw, no manual pack/unpack
 *   alltoallv        M1: manual pack + MPI_Alltoallv + manual unpack   (for P19/P20 and cross-checks)
 *   p2p              M2: manual pack + MPI_Isend/Irecv (non-empty partners only) + manual unpack
 *   library          M4: 2DECOMP&FFT transpose_y_to_z (pencil case only, rows P17-P18).
 *                    Needs -DUSE_2DECOMP and decomp_wrap.f90; the library chooses which rank
 *                    owns which pencil, so the boxes are taken from the library.
 *
 * Same conventions as redist.c (Leo): N x N x N complex doubles, x is the contiguous axis,
 * every rank owns one box per layout and stores it x fastest, then y, then z.
 * Output uses the same CSV header, so all results files can be merged.
 *
 * Pencil process grid: --pgrid px,pc  (px * pc = P)
 *   rank r -> ix = r % px, ic = r / px
 *   y-pencil of r: x part ix of px, all of y, z part ic of pc
 *   z-pencil of r: x part ix of px, y part ic of pc, all of z
 *   x is never re-split, so only the pc ranks with the same ix exchange data:
 *   pc = number of partners.  Square grid (P15-P18): px = pc = sqrt(P).
 *   P19/P20: --pgrid 2,P/2 gives P/2 partners, --pgrid P/2,2 gives 2 partners.
 *
 * Datatypes (M3) are built once before timing; the timed exchange includes MPI's
 * internal packing, so pack_us and unpack_us are reported as 0 for alltoallw.
 *
 * Build: mpicc -O3 -std=c11 -o redist_yz redist_yz.c -lm
 *        (with M4: see Makefile, "make lib")
 * Run:   mpirun -np 16 ./redist_yz --case ypencil_zpencil --method alltoallw -N 256 --pgrid 4,4
 */
#include <mpi.h>
#include <complex.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef double complex elem_t;          /* 16 bytes, what an FFT moves */
#define ELEM_MPI MPI_C_DOUBLE_COMPLEX

typedef struct { long x0, x1, y0, y1, z0, z1; } box_t;

#ifdef USE_2DECOMP
/* decomp_wrap.f90: thin bind(C) layer over 2DECOMP&FFT (1-based Fortran start indices). */
void yz_init(int nx, int ny, int nz, int prow, int pcol);
void yz_boxes(int ystart[3], int ysize[3], int zstart[3], int zsize[3]);
void yz_transpose(const void *in, void *out);
void yz_finalize(void);
#endif

#ifdef USE_COSTA
/* costa_wrap.cpp: COSTA (eth-cscs/COSTA) with the same boxes as M1-M3. Tensor viewed as an N x N^2 matrix
 * (row = z, column = y*N + x); layouts built once in costa_setup, one redistribution per costa_run. */
void *costa_setup(long N, int P, int rank, const box_t *src, const box_t *dst, void *in, void *out, MPI_Comm comm);
void costa_run(void *plan);
void costa_free(void *plan);
#endif

static long box_count(box_t b)
{
    if (b.x1 <= b.x0 || b.y1 <= b.y0 || b.z1 <= b.z0) return 0;
    return (b.x1 - b.x0) * (b.y1 - b.y0) * (b.z1 - b.z0);
}

static long lmax(long a, long b) { return a > b ? a : b; }
static long lmin(long a, long b) { return a < b ? a : b; }

static box_t box_intersect(box_t a, box_t b)
{
    box_t r = { lmax(a.x0, b.x0), lmin(a.x1, b.x1), lmax(a.y0, b.y0),
                lmin(a.y1, b.y1), lmax(a.z0, b.z0), lmin(a.z1, b.z1) };
    return r;
}

/* Copy sub-box `sub` of a box-stored array into / out of a contiguous buffer (M1, M2).
 * Layout: global (x,y,z) -> slot (x-own.x0) + nx*((y-own.y0) + ny*(z-own.z0)). */
static elem_t *pack_box(const elem_t *local, box_t own, box_t sub, elem_t *buf)
{
    long nx = own.x1 - own.x0, ny = own.y1 - own.y0, run = sub.x1 - sub.x0;
    for (long z = sub.z0; z < sub.z1; z++)
        for (long y = sub.y0; y < sub.y1; y++) {
            memcpy(buf, local + (sub.x0 - own.x0) + nx * ((y - own.y0) + ny * (z - own.z0)),
                   run * sizeof(elem_t));
            buf += run;
        }
    return buf;
}

static const elem_t *unpack_box(elem_t *local, box_t own, box_t sub, const elem_t *buf)
{
    long nx = own.x1 - own.x0, ny = own.y1 - own.y0, run = sub.x1 - sub.x0;
    for (long z = sub.z0; z < sub.z1; z++)
        for (long y = sub.y0; y < sub.y1; y++) {
            memcpy(local + (sub.x0 - own.x0) + nx * ((y - own.y0) + ny * (z - own.z0)),
                   buf, run * sizeof(elem_t));
            buf += run;
        }
    return buf;
}

/* M3: datatype describing sub-box `sub` inside the box-stored array of `own`.
 * C order with z slowest and x fastest matches the memory layout above. */
static MPI_Datatype subarray_type(box_t own, box_t sub)
{
    int sizes[3]    = { (int)(own.z1 - own.z0), (int)(own.y1 - own.y0), (int)(own.x1 - own.x0) };
    int subsizes[3] = { (int)(sub.z1 - sub.z0), (int)(sub.y1 - sub.y0), (int)(sub.x1 - sub.x0) };
    int starts[3]   = { (int)(sub.z0 - own.z0), (int)(sub.y0 - own.y0), (int)(sub.x0 - own.x0) };
    MPI_Datatype t;
    MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C, ELEM_MPI, &t);
    MPI_Type_commit(&t);
    return t;
}

/* Value stored at global (x,y,z): unique, so the check catches any misplacement. */
static elem_t value_at(long N, long x, long y, long z)
{
    return (double)(x + N * (y + N * z)) + I * (double)(z - x);
}

static void fill(elem_t *local, box_t b, long N)
{
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++)
                *local++ = value_at(N, x, y, z);
}

static long check(const elem_t *local, box_t b, long N)
{
    long errors = 0;
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++)
                if (*local++ != value_at(N, x, y, z)) errors++;
    return errors;
}

/* ---------------- layouts ---------------- */

static box_t ypencil_box(long N, int px, int pc, int r)
{
    int ix = r % px, ic = r / px;
    long cx = N / px, cz = N / pc;
    box_t b = { ix * cx, (ix + 1) * cx, 0, N, ic * cz, (ic + 1) * cz };
    return b;
}

static box_t zpencil_box(long N, int px, int pc, int r)
{
    int ix = r % px, ic = r / px;
    long cx = N / px, cy = N / pc;
    box_t b = { ix * cx, (ix + 1) * cx, ic * cy, (ic + 1) * cy, 0, N };
    return b;
}

/* 3D grid gx*gy*gz, rank = px + gx*(py + gy*pz)  (same as redist.c). */
static box_t block_box(long N, const int g[3], int r)
{
    int px = r % g[0], py = (r / g[0]) % g[1], pz = r / (g[0] * g[1]);
    long cx = N / g[0], cy = N / g[1], cz = N / g[2];
    box_t b = { px * cx, (px + 1) * cx, py * cy, (py + 1) * cy, pz * cz, (pz + 1) * cz };
    return b;
}

static box_t zslab_box(long N, int P, int r)
{
    long c = N / P;
    box_t b = { 0, N, 0, N, r * c, (r + 1) * c };
    return b;
}

/* ---------------- statistics ---------------- */

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* Median and 95% nonparametric CI of the median (Le Boudec; Hoefler & Belli). */
static void median_ci(double *v, int n, double *med, double *lo, double *hi)
{
    qsort(v, n, sizeof(double), cmp_double);
    *med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    int l = (int)floor((n - 1.96 * sqrt(n)) / 2.0);       /* 1-based rank */
    int h = (int)ceil(1 + (n + 1.96 * sqrt(n)) / 2.0);
    if (l < 1) l = 1;
    if (h > n) h = n;
    *lo = v[l - 1];
    *hi = v[h - 1];
}

/* ---------------- main ---------------- */

static void usage(void)
{
    fprintf(stderr,
        "usage: redist_yz --case ypencil_zpencil|block_zslab --method alltoallw|alltoallv|p2p|library|costa -N n\n"
        "              [--pgrid px,pc]     pencil grid, pc = partners (default: near-square)\n"
        "              [--grid gx,gy,gz]   3D block grid (block case, default: near-cubic)\n"
        "              [--warmup 10] [--iters 50] [--id P15] [--placement 1node|nodes]\n"
        "              [--csv results.csv] [--raw raw.csv] [--setup setup.csv]\n");
}

static void default_grid3(int P, int g[3])
{
    int dims[3] = { 0, 0, 0 };
    MPI_Dims_create(P, 3, dims);           /* sorted non-increasing */
    g[0] = dims[2]; g[1] = dims[1]; g[2] = dims[0];
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    const char *cas = NULL, *method = NULL, *id = "", *placement = "", *csv = NULL, *raw = NULL;
    const char *setupf = NULL;   /* optional: one-off setup cost (M3 datatypes, M4 library init) */
    long N = 0;
    int warmup = 10, iters = 50, g[3] = { 0, 0, 0 }, px = 0, pc = 0;
    double setup_us = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!v) { if (rank == 0) usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
        if      (!strcmp(a, "--case"))      cas = v;
        else if (!strcmp(a, "--method"))    method = v;
        else if (!strcmp(a, "-N"))          N = atol(v);
        else if (!strcmp(a, "--pgrid"))     sscanf(v, "%d,%d", &px, &pc);
        else if (!strcmp(a, "--grid"))      sscanf(v, "%d,%d,%d", &g[0], &g[1], &g[2]);
        else if (!strcmp(a, "--warmup"))    warmup = atoi(v);
        else if (!strcmp(a, "--iters"))     iters = atoi(v);
        else if (!strcmp(a, "--id"))        id = v;
        else if (!strcmp(a, "--placement")) placement = v;
        else if (!strcmp(a, "--csv"))       csv = v;
        else if (!strcmp(a, "--raw"))       raw = v;
        else if (!strcmp(a, "--setup"))     setupf = v;
        else { if (rank == 0) usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
        i++;
    }

    int is_pencil = cas && !strcmp(cas, "ypencil_zpencil");
    int is_block  = cas && !strcmp(cas, "block_zslab");
    int is_w   = method && !strcmp(method, "alltoallw");
    int is_v   = method && !strcmp(method, "alltoallv");
    int is_p2p = method && !strcmp(method, "p2p");
    int is_lib = method && !strcmp(method, "library");
    int is_costa = method && !strcmp(method, "costa");
    if ((!is_pencil && !is_block) || !(is_w || is_v || is_p2p || is_lib || is_costa) || N <= 0 || iters < 1) {
        if (rank == 0) usage();
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#ifndef USE_COSTA
    if (is_costa) {
        if (rank == 0) fprintf(stderr, "built without COSTA: use the redist_yz_costa binary\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#endif
#ifndef USE_2DECOMP
    if (is_lib) {
        if (rank == 0) fprintf(stderr, "built without 2DECOMP&FFT: use the redist_yz_lib binary\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#endif
    if (is_lib && !is_pencil) {
        if (rank == 0) fprintf(stderr, "--method library only exists for ypencil_zpencil\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int no_pack = is_w || is_lib || is_costa;   /* MPI or the library packs internally */

    /* ---- layouts for every world rank ---- */
    box_t *src = malloc(P * sizeof(box_t)), *dst = malloc(P * sizeof(box_t));
    char from_grid[32], to_grid[32];
    MPI_Comm comm;          /* who exchanges: grid column (pencil) or everyone (block) */
    int C;                  /* size of comm */
    int *peer;              /* peer[j] = world rank of member j of comm */

    if (is_pencil) {
        if (px == 0) {
            int dims[2] = { 0, 0 };
            MPI_Dims_create(P, 2, dims);
            px = dims[1]; pc = dims[0];
        }
        if (px * pc != P || N % px || N % pc) {
            if (rank == 0) fprintf(stderr, "bad pencil grid %dx%d for P=%d, N=%ld\n", px, pc, P, N);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (!is_lib) {
            for (int r = 0; r < P; r++) { src[r] = ypencil_box(N, px, pc, r); dst[r] = zpencil_box(N, px, pc, r); }
            int ix = rank % px, ic = rank / px;
            MPI_Comm_split(MPI_COMM_WORLD, ix, ic, &comm);   /* member j of comm = world rank ix + px*j */
            C = pc;
            peer = malloc(C * sizeof(int));
            for (int j = 0; j < C; j++) peer[j] = ix + px * j;
        } else {
#ifdef USE_2DECOMP
            /* 2DECOMP: y-pencils split x by p_row and z by p_col; z-pencils split x by p_row and
             * y by p_col. So p_row = px, p_col = pc, and y->z exchanges among pc ranks, as above. */
            int ys[3], ysz[3], zs[3], zsz[3];
            MPI_Barrier(MPI_COMM_WORLD);
            double ts = MPI_Wtime();
            yz_init((int)N, (int)N, (int)N, px, pc);
            yz_boxes(ys, ysz, zs, zsz);
            setup_us = 1e6 * (MPI_Wtime() - ts);
            box_t my_src = { ys[0] - 1, ys[0] - 1 + ysz[0], ys[1] - 1, ys[1] - 1 + ysz[1], ys[2] - 1, ys[2] - 1 + ysz[2] };
            box_t my_dst = { zs[0] - 1, zs[0] - 1 + zsz[0], zs[1] - 1, zs[1] - 1 + zsz[1], zs[2] - 1, zs[2] - 1 + zsz[2] };
            MPI_Allgather(&my_src, 6, MPI_LONG, src, 6, MPI_LONG, MPI_COMM_WORLD);
            MPI_Allgather(&my_dst, 6, MPI_LONG, dst, 6, MPI_LONG, MPI_COMM_WORLD);
#endif
            /* the library does the exchange; comm and plan are only used for the
             * bytes/messages statistics, so plan over all ranks */
            MPI_Comm_dup(MPI_COMM_WORLD, &comm);
            C = P;
            peer = malloc(C * sizeof(int));
            for (int j = 0; j < C; j++) peer[j] = j;
        }
        snprintf(from_grid, sizeof from_grid, "%dx%d", px, pc);
        snprintf(to_grid, sizeof to_grid, "%dx%d", px, pc);
    } else {
        if (g[0] == 0) default_grid3(P, g);
        if (g[0] * g[1] * g[2] != P || N % g[0] || N % g[1] || N % g[2] || N % P) {
            if (rank == 0) fprintf(stderr, "bad grid %dx%dx%d for P=%d, N=%ld\n", g[0], g[1], g[2], P, N);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int r = 0; r < P; r++) { src[r] = block_box(N, g, r); dst[r] = zslab_box(N, P, r); }
        MPI_Comm_dup(MPI_COMM_WORLD, &comm);
        C = P;
        peer = malloc(C * sizeof(int));
        for (int j = 0; j < C; j++) peer[j] = j;
        snprintf(from_grid, sizeof from_grid, "%dx%dx%d", g[0], g[1], g[2]);
        snprintf(to_grid, sizeof to_grid, "1x%d", P);
    }
    int me;
    MPI_Comm_rank(comm, &me);

    /* ---- communication plan, indexed by member j of comm ---- */
    box_t *sbox = malloc(C * sizeof(box_t)), *rbox = malloc(C * sizeof(box_t));
    int *scount = malloc(C * sizeof(int)), *sdispl = malloc(C * sizeof(int));
    int *rcount = malloc(C * sizeof(int)), *rdispl = malloc(C * sizeof(int));
    long stotal = 0, rtotal = 0, off_bytes = 0, off_msgs = 0;
    for (int j = 0; j < C; j++) {
        sbox[j] = box_intersect(src[rank], dst[peer[j]]);
        rbox[j] = box_intersect(src[peer[j]], dst[rank]);
        long sc = box_count(sbox[j]), rc = box_count(rbox[j]);
        if (stotal + sc > INT_MAX || rtotal + rc > INT_MAX) {
            if (rank == 0) fprintf(stderr, "message too large for int counts\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        scount[j] = (int)sc; sdispl[j] = (int)stotal; stotal += sc;
        rcount[j] = (int)rc; rdispl[j] = (int)rtotal; rtotal += rc;
        if (j != me && sc > 0) { off_msgs++; off_bytes += sc * (long)sizeof(elem_t); }
    }

    long nin = box_count(src[rank]), nout = box_count(dst[rank]);
    elem_t *in = malloc(nin * sizeof(elem_t)), *out = malloc(nout * sizeof(elem_t));
    elem_t *sbuf = NULL, *rbuf = NULL;
    if (!no_pack) {
        sbuf = malloc((stotal ? stotal : 1) * sizeof(elem_t));
        rbuf = malloc((rtotal ? rtotal : 1) * sizeof(elem_t));
    }
    if (!in || !out || (!no_pack && (!sbuf || !rbuf))) {
        fprintf(stderr, "rank %d: out of memory (need %.2f GiB)\n", rank,
                (nin + nout + (no_pack ? 0 : stotal + rtotal)) * (double)sizeof(elem_t) / (1 << 30));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fill(in, src[rank], N);
    memset(out, 0, nout * sizeof(elem_t));
    if (!no_pack) {
        memset(sbuf, 0, stotal * sizeof(elem_t));   /* touch pages before timing */
        memset(rbuf, 0, rtotal * sizeof(elem_t));
    }

    /* ---- M3: one subarray type per non-empty partner, built once ---- */
    MPI_Datatype *stype = NULL, *rtype = NULL;
    int *wscount = NULL, *wrcount = NULL, *wdispl = NULL;
    if (is_w) {
        double ts = MPI_Wtime();
        stype = malloc(C * sizeof(MPI_Datatype)); rtype = malloc(C * sizeof(MPI_Datatype));
        wscount = malloc(C * sizeof(int)); wrcount = malloc(C * sizeof(int));
        wdispl = calloc(C, sizeof(int));          /* offsets are inside the types */
        for (int j = 0; j < C; j++) {
            wscount[j] = scount[j] ? 1 : 0;
            wrcount[j] = rcount[j] ? 1 : 0;
            stype[j] = scount[j] ? subarray_type(src[rank], sbox[j]) : ELEM_MPI;
            rtype[j] = rcount[j] ? subarray_type(dst[rank], rbox[j]) : ELEM_MPI;
        }
        setup_us = 1e6 * (MPI_Wtime() - ts);
    }

    /* ---- COSTA: both layouts built once from the same boxes as M1-M3 ---- */
    void *costa_plan = NULL;
#ifdef USE_COSTA
    if (is_costa) {
        MPI_Barrier(MPI_COMM_WORLD);
        double ts = MPI_Wtime();
        costa_plan = costa_setup(N, P, rank, src, dst, in, out, MPI_COMM_WORLD);
        setup_us = 1e6 * (MPI_Wtime() - ts);
    }
#endif

    MPI_Request *req = malloc(2 * C * sizeof(MPI_Request));
    double *t = malloc(4 * (size_t)iters * sizeof(double));   /* pack, exch, unpack, total */

    /* ---- warm-up + timed runs ---- */
    for (int it = -warmup; it < iters; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime(), t1, t2, t3;

        if (is_w) {
            t1 = t0;
            MPI_Alltoallw(in, wscount, wdispl, stype, out, wrcount, wdispl, rtype, comm);
            t2 = t3 = MPI_Wtime();
        } else if (is_lib) {
            t1 = t0;
#ifdef USE_2DECOMP
            yz_transpose(in, out);
#endif
            t2 = t3 = MPI_Wtime();
        } else if (is_costa) {
            t1 = t0;
#ifdef USE_COSTA
            costa_run(costa_plan);
#endif
            t2 = t3 = MPI_Wtime();
        } else {
            elem_t *sp = sbuf;
            for (int j = 0; j < C; j++)
                if (scount[j]) sp = pack_box(in, src[rank], sbox[j], sp);
            t1 = MPI_Wtime();

            if (is_v) {
                MPI_Alltoallv(sbuf, scount, sdispl, ELEM_MPI, rbuf, rcount, rdispl, ELEM_MPI, comm);
            } else {
                int nreq = 0;
                for (int k = 0; k < C; k++) {
                    int j = (me - k + C) % C;
                    if (rcount[j]) MPI_Irecv(rbuf + rdispl[j], rcount[j], ELEM_MPI, j, 0, comm, &req[nreq++]);
                }
                for (int k = 0; k < C; k++) {
                    int j = (me + k) % C;
                    if (scount[j]) MPI_Isend(sbuf + sdispl[j], scount[j], ELEM_MPI, j, 0, comm, &req[nreq++]);
                }
                MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
            }
            t2 = MPI_Wtime();

            const elem_t *rp = rbuf;
            for (int j = 0; j < C; j++)
                if (rcount[j]) rp = unpack_box(out, dst[rank], rbox[j], rp);
            t3 = MPI_Wtime();
        }

        if (it >= 0) {
            t[4 * it + 0] = t1 - t0; t[4 * it + 1] = t2 - t1;
            t[4 * it + 2] = t3 - t2; t[4 * it + 3] = t3 - t0;
        }
    }

    /* ---- correctness ---- */
    long errors = check(out, dst[rank], N), all_errors = 0;
    MPI_Reduce(&errors, &all_errors, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ---- slowest rank per run, then median + CI over runs ---- */
    double *tmax = malloc(4 * (size_t)iters * sizeof(double)), max_setup = 0;
    MPI_Reduce(t, tmax, 4 * iters, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&setup_us, &max_setup, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long max_bytes, max_msgs;
    MPI_Reduce(&off_bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&off_msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    char nodes_str[16] = "?";
    {
        MPI_Comm shm; int shm_rank, is_leader, n_nodes;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
        MPI_Comm_rank(shm, &shm_rank);
        is_leader = (shm_rank == 0);
        MPI_Reduce(&is_leader, &n_nodes, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        snprintf(nodes_str, sizeof nodes_str, "%d", n_nodes);
        MPI_Comm_free(&shm);
    }

    if (rank == 0) {
        if (raw) {
            FILE *f = fopen(raw, "a");
            if (f) {
                for (int it = 0; it < iters; it++)
                    fprintf(f, "%s,%s,%s,%ld,%d,%d,%.3f,%.3f,%.3f,%.3f\n", id, cas, method, N, P, it,
                            1e6 * tmax[4 * it], 1e6 * tmax[4 * it + 1], 1e6 * tmax[4 * it + 2], 1e6 * tmax[4 * it + 3]);
                fclose(f);
            }
        }
        double med[4], lo[4], hi[4], *col = malloc(iters * sizeof(double));
        for (int k = 0; k < 4; k++) {
            for (int it = 0; it < iters; it++) col[it] = 1e6 * tmax[4 * it + k];
            median_ci(col, iters, &med[k], &lo[k], &hi[k]);
        }
        const char *header =
            "id,case,method,N,P,from_grid,to_grid,placement,nodes,iters,"
            "pack_us,exchange_us,unpack_us,total_us,total_ci_lo_us,total_ci_hi_us,"
            "exchange_ci_lo_us,exchange_ci_hi_us,max_bytes_per_rank,max_msgs_per_rank,correct,backend,host,job\n";
        char host[MPI_MAX_PROCESSOR_NAME + 1] = "";
        int host_len = 0;
        MPI_Get_processor_name(host, &host_len);
        host[strcspn(host, ".")] = 0;
        const char *job = getenv("SLURM_JOB_ID");
        char line[768];
        snprintf(line, sizeof line,
                 "%s,%s,%s,%ld,%d,%s,%s,%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%ld,%ld,%s,%s,%s,%s\n",
                 id, cas, method, N, P, from_grid, to_grid, placement, nodes_str, iters,
                 med[0], med[1], med[2], med[3], lo[3], hi[3], lo[1], hi[1],
                 max_bytes, max_msgs, all_errors == 0 ? "yes" : "NO", "cpu", host, job ? job : "");
        if (csv) {
            FILE *f = fopen(csv, "r");
            int fresh = (f == NULL);
            if (f) fclose(f);
            f = fopen(csv, "a");
            if (f) { if (fresh) fputs(header, f); fputs(line, f); fclose(f); }
        }
        fputs(header, stdout);
        fputs(line, stdout);
        if (is_w) fprintf(stderr, "datatype setup (slowest rank, not in timings): %.1f us\n", max_setup);
        if (is_lib) fprintf(stderr, "library init (slowest rank, not in timings): %.1f us\n", max_setup);
        if (is_costa) fprintf(stderr, "COSTA layout setup (slowest rank, not in timings): %.1f us\n", max_setup);
        if (setupf) {   /* M1/M2 have no one-off setup: 0 */
            FILE *f = fopen(setupf, "r");
            int fresh = (f == NULL);
            if (f) fclose(f);
            f = fopen(setupf, "a");
            if (f) {
                if (fresh) fputs("id,case,method,N,P,placement,setup_us\n", f);
                fprintf(f, "%s,%s,%s,%ld,%d,%s,%.3f\n", id, cas, method, N, P, placement, max_setup);
                fclose(f);
            }
        }
        if (all_errors) fprintf(stderr, "ERROR: %ld wrong values after redistribution\n", all_errors);
        free(col);
    }

    if (is_w) {
        for (int j = 0; j < C; j++) {
            if (scount[j]) MPI_Type_free(&stype[j]);
            if (rcount[j]) MPI_Type_free(&rtype[j]);
        }
        free(stype); free(rtype); free(wscount); free(wrcount); free(wdispl);
    }
    MPI_Comm_free(&comm);
#ifdef USE_2DECOMP
    if (is_lib) yz_finalize();
#endif
#ifdef USE_COSTA
    if (is_costa) costa_free(costa_plan);
#endif
    (void)costa_plan;
    free(src); free(dst); free(peer); free(sbox); free(rbox);
    free(scount); free(sdispl); free(rcount); free(rdispl);
    free(in); free(out); free(sbuf); free(rbuf); free(req); free(t); free(tmax);
    MPI_Finalize();
    return all_errors ? 2 : 0;
}
