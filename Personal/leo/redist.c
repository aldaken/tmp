/* redist.c - benchmark for 3D tensor redistribution (Leo's rows of the plan,
 * plus Prathamesh's X01-X03 and B05-B06)
 *
 * Cases (see the "Experiments" sheet):
 *   slab_zx        z-slabs  -> x-slabs     rows S07-S10  (x gets cut: short strips)
 *   block_xpencil  3D blocks -> x-pencils  rows B01-B06  (sparse: only overlapping ranks talk)
 *   slab_xpencil   z-slabs  -> x-pencils   rows X01-X03  (sqrt(P) partners, x stays whole)
 * Methods:
 *   alltoallv      M1: manual pack + MPI_Alltoallv + manual unpack
 *   p2p            M2: manual pack + MPI_Isend/Irecv (only non-empty partners) + manual unpack
 *   alltoallw      M3: MPI_Alltoallw with one subarray datatype per partner, no manual
 *                      pack/unpack (pack_us and unpack_us are ~0; MPI packs inside exchange)
 *
 * Global tensor: N x N x N complex doubles, x is the contiguous axis.
 * A layout gives every rank one box [x0,x1) x [y0,y1) x [z0,z1); each rank
 * stores its box with x fastest. Redistribution sends every rank the
 * intersection of its old box with every other rank's new box, so the same
 * code handles any box layout (slabs, pencils, blocks).
 *
 * Timing (Sweep sheet): warm-up runs, then timed runs. Each run records
 * pack / exchange / unpack / total per rank; we keep the slowest rank of each
 * run and report the median and a 95% confidence interval of the median.
 *
 * Build: make          Run: mpirun -np 4 ./redist --case slab_zx --method alltoallv -N 64
 */
#include <mpi.h>
#include <complex.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../common.h"

typedef double complex elem_t;          /* 16 bytes, what an FFT moves */
#define ELEM_MPI MPI_C_DOUBLE_COMPLEX

typedef struct { long x0, x1, y0, y1, z0, z1; } box_t;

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

/* Memory layout: a rank stores its box `own` as a flat array, x fastest, then y, then z.
 *   nx = own.x1 - own.x0,  ny = own.y1 - own.y0   (box width and height)
 *   global (x,y,z) -> local (x-own.x0, y-own.y0, z-own.z0)
 *                  -> slot  lx + nx * (ly + ny * lz)
 * `sub` is a sub-box of `own` in global coordinates. For each (z,y), the x-run of
 * sub is contiguous in memory, so it is copied with a single memcpy.
 *
 * Copy the part `sub` of a box-stored array into/out of a contiguous buffer.
 * Each x-run is one memcpy, so short x-runs (x cut) mean many small copies. */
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

/* M3: datatype selecting the part `sub` of a box-stored array `own` (layout as above,
 * so C order z, y, x). The offset of `sub` lives inside the type, which keeps the int
 * byte displacements of MPI_Alltoallw at 0: no overflow when a rank holds > 2 GiB. */
static MPI_Datatype box_type(box_t own, box_t sub)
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

/* Rank r of P owns slab r along `axis` (0=x, 1=y, 2=z). */
static box_t slab_box(long N, int P, int r, int axis)
{
    long c = N / P;
    box_t b = { 0, N, 0, N, 0, N };
    if (axis == 0) { b.x0 = r * c; b.x1 = b.x0 + c; }
    if (axis == 1) { b.y0 = r * c; b.y1 = b.y0 + c; }
    if (axis == 2) { b.z0 = r * c; b.z1 = b.z0 + c; }
    return b;
}

/* 3D grid gx*gy*gz, rank = px + gx*(py + gy*pz). */
static box_t block_box(long N, const int g[3], int r)
{
    int px = r % g[0], py = (r / g[0]) % g[1], pz = r / (g[0] * g[1]);
    long cx = N / g[0], cy = N / g[1], cz = N / g[2];
    box_t b = { px * cx, (px + 1) * cx, py * cy, (py + 1) * cy, pz * cz, (pz + 1) * cz };
    return b;
}

/* x-pencils on a qy*qz grid, rank = qy_idx + qy*qz_idx. */
static box_t xpencil_box(long N, int qy, int qz, int r)
{
    int iy = r % qy, iz = r / qy;
    long cy = N / qy, cz = N / qz;
    box_t b = { 0, N, iy * cy, (iy + 1) * cy, iz * cz, (iz + 1) * cz };
    return b;
}

/* ---------------- main ---------------- */

static void usage(void)
{
    fprintf(stderr,
        "usage: redist --case slab_zx|block_xpencil|slab_xpencil --method alltoallv|p2p|alltoallw -N n\n"
        "              [--grid gx,gy,gz]   3D block grid (block case, default: near-cubic)\n"
        "              [--pgrid qy,qz]     x-pencil grid (block case, default: gx*gy,gz;\n"
        "                                  slab_xpencil, default: sqrt(P),sqrt(P))\n"
        "              [--warmup 20] [--iters 100] [--id S07] [--placement 1node|nodes]\n"
        "              [--csv results.csv] [--raw raw.csv]\n");
}

/* Split P into a near-cubic 3D grid (largest factor last). */
static void default_grid(int P, int g[3])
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

    struct RunConfig c = parse_input(argc, argv);
    if (c.help) {
        if (rank == 0)
            usage();
        MPI_Finalize();
        return 0;
    }

    const char *cas = NULL, *method = NULL;
    int g[3] = {0, 0, 0}, qy = 0, qz = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--case") && i + 1 < argc)
            cas = argv[++i];
        else if (!strcmp(argv[i], "--method") && i + 1 < argc)
            method = argv[++i];
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc)
            sscanf(argv[++i], "%d,%d,%d", &g[0], &g[1], &g[2]);
        else if (!strcmp(argv[i], "--pgrid") && i + 1 < argc)
            sscanf(argv[++i], "%d,%d", &qy, &qz);
        /* common flags consumed by parse_input; unknown tokens ignored */
    }

    long N = c.N;
    int iters = c.iterations, warmup = c.warmup;
    int is_slab = cas && !strcmp(cas, "slab_zx");
    int is_block = cas && !strcmp(cas, "block_xpencil");
    int is_xslab = cas && !strcmp(cas, "slab_xpencil");
    int is_p2p = method && !strcmp(method, "p2p");
    int is_w = method && !strcmp(method, "alltoallw");
    if ((!is_slab && !is_block && !is_xslab) || !method || (!is_p2p && !is_w && strcmp(method, "alltoallv"))
        || N <= 0 || iters < 1) {
        if (rank == 0) usage();
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- build the two layouts ---- */
    box_t *src = malloc(P * sizeof(box_t)), *dst = malloc(P * sizeof(box_t));
    char from_grid[32], to_grid[32];
    if (is_slab) {
        if (N % P) { if (rank == 0) fprintf(stderr, "P=%d must divide N=%ld\n", P, N); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int r = 0; r < P; r++) { src[r] = slab_box(N, P, r, 2); dst[r] = slab_box(N, P, r, 0); }
        snprintf(from_grid, sizeof from_grid, "1x%d", P);
        snprintf(to_grid, sizeof to_grid, "1x%d", P);
    } else if (is_xslab) {
        if (qy == 0) {                          /* default: square pencil grid */
            qy = qz = (int)lround(sqrt((double)P));
            if (qy * qz != P) { if (rank == 0) fprintf(stderr, "P=%d is not a square: give --pgrid qy,qz\n", P); MPI_Abort(MPI_COMM_WORLD, 1); }
        }
        if (N % P || qy * qz != P) {
            if (rank == 0) fprintf(stderr, "bad sizes: P=%d must divide N=%ld and equal qy*qz=%dx%d\n", P, N, qy, qz);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int r = 0; r < P; r++) { src[r] = slab_box(N, P, r, 2); dst[r] = xpencil_box(N, qy, qz, r); }
        snprintf(from_grid, sizeof from_grid, "1x%d", P);
        snprintf(to_grid, sizeof to_grid, "%dx%d", qy, qz);
    } else {
        if (g[0] == 0) default_grid(P, g);
        if (qy == 0) { qy = g[0] * g[1]; qz = g[2]; }
        if (g[0] * g[1] * g[2] != P || qy * qz != P || N % g[0] || N % g[1] || N % g[2] || N % qy || N % qz) {
            if (rank == 0) fprintf(stderr, "bad grids: block %dx%dx%d, pencil %dx%d, P=%d, N=%ld\n",
                                   g[0], g[1], g[2], qy, qz, P, N);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        for (int r = 0; r < P; r++) { src[r] = block_box(N, g, r); dst[r] = xpencil_box(N, qy, qz, r); }
        snprintf(from_grid, sizeof from_grid, "%dx%dx%d", g[0], g[1], g[2]);
        snprintf(to_grid, sizeof to_grid, "%dx%d", qy, qz);
    }

    /* ---- communication plan: what I send to / receive from each peer ---- */
    box_t *sbox = malloc(P * sizeof(box_t)), *rbox = malloc(P * sizeof(box_t));
    int *scount = malloc(P * sizeof(int)), *sdispl = malloc(P * sizeof(int));
    int *rcount = malloc(P * sizeof(int)), *rdispl = malloc(P * sizeof(int));
    long stotal = 0, rtotal = 0, off_bytes = 0, off_msgs = 0;
    for (int p = 0; p < P; p++) {
        sbox[p] = box_intersect(src[rank], dst[p]);
        rbox[p] = box_intersect(src[p], dst[rank]);
        long sc = box_count(sbox[p]), rc = box_count(rbox[p]);
        if (stotal + sc > INT_MAX || rtotal + rc > INT_MAX) {
            if (rank == 0) fprintf(stderr, "message too large for int counts\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        scount[p] = (int)sc; sdispl[p] = (int)stotal; stotal += sc;
        rcount[p] = (int)rc; rdispl[p] = (int)rtotal; rtotal += rc;
        if (p != rank && sc > 0) { off_msgs++; off_bytes += sc * (long)sizeof(elem_t); }
    }

    /* M3: one datatype per partner instead of pack buffers (count 0 / MPI_BYTE elsewhere). */
    int *wscount = NULL, *wrcount = NULL, *wdispl = NULL;
    MPI_Datatype *stype = NULL, *rtype = NULL;
    if (is_w) {
        wscount = calloc(P, sizeof(int)); wrcount = calloc(P, sizeof(int)); wdispl = calloc(P, sizeof(int));
        stype = malloc(P * sizeof(MPI_Datatype)); rtype = malloc(P * sizeof(MPI_Datatype));
        for (int p = 0; p < P; p++) {
            stype[p] = rtype[p] = MPI_BYTE;
            if (scount[p]) { stype[p] = box_type(src[rank], sbox[p]); wscount[p] = 1; }
            if (rcount[p]) { rtype[p] = box_type(dst[rank], rbox[p]); wrcount[p] = 1; }
        }
    }

    long nin = box_count(src[rank]), nout = box_count(dst[rank]);
    elem_t *in = malloc(nin * sizeof(elem_t)), *out = malloc(nout * sizeof(elem_t));
    int rot_k = c.rot_k;
    int buffer_k = is_w ? 1 : rot_k;
    size_t send_set_size = (size_t)(stotal ? stotal : 1);
    size_t recv_set_size = (size_t)(rtotal ? rtotal : 1);
    elem_t *sbuf = malloc((size_t)buffer_k * send_set_size * sizeof(elem_t));
    elem_t *rbuf = malloc((size_t)buffer_k * recv_set_size * sizeof(elem_t));
    if (!in || !out || !sbuf || !rbuf) {
        fprintf(stderr, "rank %d: out of memory (need %.2f GiB)\n", rank,
                (nin + nout + (long)buffer_k * (stotal + rtotal)) * (double)sizeof(elem_t) / (1 << 30));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    fill(in, src[rank], N);
    memset(out, 0, nout * sizeof(elem_t));
    memset(sbuf, 0, (size_t)buffer_k * send_set_size * sizeof(elem_t));
    memset(rbuf, 0, (size_t)buffer_k * recv_set_size * sizeof(elem_t));

    MPI_Request *req = malloc(2 * P * sizeof(MPI_Request));
    double *t = malloc(4 * (size_t)iters * sizeof(double));   /* pack, exch, unpack, total */

    /* ---- warm-up + timed runs ---- */
    for (int it = -warmup; it < iters; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        int set = is_w ? 0 : buffer_rotation_index(it, rot_k);
        elem_t *sp = sbuf + (size_t)set * send_set_size;
        elem_t *send_base = sp;
        if (!is_w)
            for (int p = 0; p < P; p++)
                if (scount[p]) sp = pack_box(in, src[rank], sbox[p], sp);
        double t1 = MPI_Wtime();

        if (is_w) {
            MPI_Alltoallw(in, wscount, wdispl, stype, out, wrcount, wdispl, rtype, MPI_COMM_WORLD);
        } else if (!is_p2p) {
            elem_t *rp_set = rbuf + (size_t)set * recv_set_size;
            MPI_Alltoallv(send_base, scount, sdispl, ELEM_MPI, rp_set, rcount, rdispl, ELEM_MPI, MPI_COMM_WORLD);
        } else {
            int nreq = 0;
            for (int k = 0; k < P; k++) {          /* start with neighbours to spread load */
                int p = (rank - k + P) % P;
                elem_t *rp_set = rbuf + (size_t)set * recv_set_size;
                if (rcount[p]) MPI_Irecv(rp_set + rdispl[p], rcount[p], ELEM_MPI, p, 0, MPI_COMM_WORLD, &req[nreq++]);
            }
            for (int k = 0; k < P; k++) {
                int p = (rank + k) % P;
                if (scount[p]) MPI_Isend(send_base + sdispl[p], scount[p], ELEM_MPI, p, 0, MPI_COMM_WORLD, &req[nreq++]);
            }
            MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
        }
        double t2 = MPI_Wtime();

        if (!is_w) {
            const elem_t *rp = rbuf + (size_t)set * recv_set_size;
            for (int p = 0; p < P; p++)
                if (rcount[p]) rp = unpack_box(out, dst[rank], rbox[p], rp);
        }
        double t3 = MPI_Wtime();

        if (it >= 0) {
            t[4 * it + 0] = t1 - t0; t[4 * it + 1] = t2 - t1;
            t[4 * it + 2] = t3 - t2; t[4 * it + 3] = t3 - t0;
        }
    }

    /* ---- correctness ---- */
    long errors = check(out, dst[rank], N), all_errors = 0;
    MPI_Reduce(&errors, &all_errors, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ---- slowest rank per run, then median + CI over runs ---- */
    long max_bytes, max_msgs;
    MPI_Reduce(&off_bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&off_msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    /* --- reporting --------------------------------------------------- */
    /* Convert to µs on every rank (finalize_timing will do the MPI_MAX reduce). */
    double *pack = malloc(iters * sizeof(double));
    double *exch = malloc(iters * sizeof(double));
    double *unpk = malloc(iters * sizeof(double));
    double *tot = malloc(iters * sizeof(double));
    for (int it = 0; it < iters; it++) {
        pack[it] = 1e6 * t[4 * it + 0];
        exch[it] = 1e6 * t[4 * it + 1];
        unpk[it] = 1e6 * t[4 * it + 2];
        tot[it] = 1e6 * t[4 * it + 3];
    }
    const double *t_all[4] = {pack, exch, unpk, tot};
    double med[4], lo[4], hi[4];
    finalize_timing(&c, cas, method, P, N, t_all, MPI_COMM_WORLD, med, lo, hi);
    int nodes = count_nodes(MPI_COMM_WORLD);

    if (rank == 0)
        emit_csv(&c, cas, method, P, N, from_grid, to_grid, c.placement, nodes,
                 med, lo, hi, max_bytes, max_msgs, all_errors == 0);

    free(pack);
    free(exch);
    free(unpk);
    free(tot);

    free(src); free(dst); free(sbox); free(rbox); free(scount); free(sdispl); free(rcount); free(rdispl);
    free(in); free(out); free(sbuf); free(rbuf); free(req); free(t);
    if (is_w) {
        for (int p = 0; p < P; p++) {
            if (stype[p] != MPI_BYTE) MPI_Type_free(&stype[p]);
            if (rtype[p] != MPI_BYTE) MPI_Type_free(&rtype[p]);
        }
        free(stype); free(rtype); free(wscount); free(wrcount); free(wdispl);
    }
    MPI_Finalize();
    return all_errors ? 2 : 0;
}
