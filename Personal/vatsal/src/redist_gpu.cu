/* redist_gpu.cu - GPU version of redist.c (same boxes, same timing, same CSV plus a "backend" column).
 * Copied from Personal/leo/redist_gpu.cu; adds the slab_zy case (rows G01-G04).
 *
 * What differs from redist.c:
 *   - in, out and the packed send/recv buffers are in GPU memory; pack and unpack are CUDA kernels.
 *   - The cluster's MPI is not CUDA-aware (opal_built_with_cuda_support = false), so the exchange
 *     copies the packed send buffer GPU -> host, runs MPI on host buffers, then copies the receive
 *     buffer host -> GPU. "exchange_us" therefore includes both copies.
 *   - One rank per GPU: the GPU index is the rank's index among the ranks on its node.
 *     More ranks than GPUs on a node is an error.
 *
 * Build: make redist_gpu
 * Run:   mpirun -np 4 bin/redist_gpu --case slab_zy --method alltoallv -N 64
 */
#include <mpi.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double re, im; } elem_t;      /* 16 bytes, same layout as double complex */
#define ELEM_MPI MPI_C_DOUBLE_COMPLEX
#define XMALLOC(T, n) ((T *)malloc((n) * sizeof(T)))

#define CUDA_CHECK(call) do {                                                     \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err_));                                    \
            MPI_Abort(MPI_COMM_WORLD, 1);                                         \
        }                                                                         \
    } while (0)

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

/* ---------------- values (host) ---------------- */

/* Value stored at global (x,y,z): unique, so the check catches any misplacement. */
static elem_t value_at(long N, long x, long y, long z)
{
    elem_t v = { (double)(x + N * (y + N * z)), (double)(z - x) };
    return v;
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
            for (long x = b.x0; x < b.x1; x++) {
                elem_t v = value_at(N, x, y, z);
                if (local->re != v.re || local->im != v.im) errors++;
                local++;
            }
    return errors;
}

/* ---------------- packing on the GPU ----------------
 * Thread k handles element k of a piece, in the same order as pack_box in redist.c:
 * z, then y, then x (x fastest). box_pos gives the element's slot in the rank's array. */

__device__ long box_pos(box_t own, box_t sub, long k)
{
    long run = sub.x1 - sub.x0, rows = sub.y1 - sub.y0;
    long xi = k % run, r = k / run, yi = r % rows, zi = r / rows;
    long nx = own.x1 - own.x0, ny = own.y1 - own.y0;
    return (sub.x0 - own.x0 + xi) + nx * ((sub.y0 - own.y0 + yi) + ny * (sub.z0 - own.z0 + zi));
}

__global__ void pack_kernel(const elem_t *in, elem_t *buf, box_t own, box_t sub, long count)
{
    long k = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) buf[k] = in[box_pos(own, sub, k)];
}

__global__ void unpack_kernel(elem_t *out, const elem_t *buf, box_t own, box_t sub, long count)
{
    long k = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < count) out[box_pos(own, sub, k)] = buf[k];
}

static void pack_piece(const elem_t *d_in, elem_t *d_buf, box_t own, box_t sub)
{
    long count = box_count(sub);
    if (count == 0) return;
    unsigned blocks = (unsigned)((count + 255) / 256);
    pack_kernel<<<blocks, 256>>>(d_in, d_buf, own, sub, count);
    CUDA_CHECK(cudaGetLastError());
}

static void unpack_piece(elem_t *d_out, const elem_t *d_buf, box_t own, box_t sub)
{
    long count = box_count(sub);
    if (count == 0) return;
    unsigned blocks = (unsigned)((count + 255) / 256);
    unpack_kernel<<<blocks, 256>>>(d_out, d_buf, own, sub, count);
    CUDA_CHECK(cudaGetLastError());
}

/* ---------------- layouts (same as redist.c) ---------------- */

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

/* ---------------- statistics (same as redist.c) ---------------- */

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
    int l = (int)floor((n - 1.96 * sqrt(n)) / 2.0);
    int h = (int)ceil(1 + (n + 1.96 * sqrt(n)) / 2.0);
    if (l < 1) l = 1;
    if (h > n) h = n;
    *lo = v[l - 1];
    *hi = v[h - 1];
}

/* ---------------- command line ---------------- */

static void usage(void)
{
    fprintf(stderr,
        "usage: redist_gpu --case slab_zy|slab_zx|block_xpencil --method alltoallv|p2p -N n\n"
        "              [--grid gx,gy,gz]   3D block grid (block case, default: near-cubic)\n"
        "              [--pgrid qy,qz]     x-pencil grid (block case, default: gx*gy,gz)\n"
        "              [--warmup 10] [--iters 50] [--id S07] [--placement 1node|nodes]\n"
        "              [--csv results.csv] [--raw raw.csv]\n");
}

/* Split P into a near-cubic 3D grid (largest factor last). */
static void default_grid(int P, int g[3])
{
    int dims[3] = { 0, 0, 0 };
    MPI_Dims_create(P, 3, dims);
    g[0] = dims[2]; g[1] = dims[1]; g[2] = dims[0];
}

/* ---------------- main ---------------- */

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    const char *cas = NULL, *method = NULL, *id = "", *placement = "", *csv = NULL, *raw = NULL;
    long N = 0;
    int warmup = 10, iters = 50, g[3] = { 0, 0, 0 }, qy = 0, qz = 0;

    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (!v) { if (rank == 0) usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
        if      (!strcmp(a, "--case"))      cas = v;
        else if (!strcmp(a, "--method"))    method = v;
        else if (!strcmp(a, "-N"))          N = atol(v);
        else if (!strcmp(a, "--grid"))      sscanf(v, "%d,%d,%d", &g[0], &g[1], &g[2]);
        else if (!strcmp(a, "--pgrid"))     sscanf(v, "%d,%d", &qy, &qz);
        else if (!strcmp(a, "--warmup"))    warmup = atoi(v);
        else if (!strcmp(a, "--iters"))     iters = atoi(v);
        else if (!strcmp(a, "--id"))        id = v;
        else if (!strcmp(a, "--placement")) placement = v;
        else if (!strcmp(a, "--csv"))       csv = v;
        else if (!strcmp(a, "--raw"))       raw = v;
        else { if (rank == 0) usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
        i++;
    }

    /* slab cases: z-slabs -> y-slabs (slab_zy) or x-slabs (slab_zx) */
    int slab_to = !cas ? -1 : !strcmp(cas, "slab_zy") ? 1 : !strcmp(cas, "slab_zx") ? 0 : -1;
    int is_slab = slab_to >= 0;
    int is_block = cas && !strcmp(cas, "block_xpencil");
    int is_p2p = method && !strcmp(method, "p2p");
    if ((!is_slab && !is_block) || !method || (!is_p2p && strcmp(method, "alltoallv")) || N <= 0 || iters < 1) {
        if (rank == 0) usage();
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- one GPU per rank: index = rank among the ranks on this node ---- */
    MPI_Comm shm;
    int shm_rank, node_ranks, ngpu = 0;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm);
    MPI_Comm_rank(shm, &shm_rank);
    MPI_Comm_size(shm, &node_ranks);
    CUDA_CHECK(cudaGetDeviceCount(&ngpu));
    if (node_ranks > ngpu) {
        if (shm_rank == 0)
            fprintf(stderr, "node has %d ranks but only %d GPUs: use more nodes\n", node_ranks, ngpu);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    CUDA_CHECK(cudaSetDevice(shm_rank));

    /* ---- build the two layouts ---- */
    box_t *src = XMALLOC(box_t, P), *dst = XMALLOC(box_t, P);
    char from_grid[32], to_grid[32];
    if (is_slab) {
        if (N % P) { if (rank == 0) fprintf(stderr, "P=%d must divide N=%ld\n", P, N); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int r = 0; r < P; r++) { src[r] = slab_box(N, P, r, 2); dst[r] = slab_box(N, P, r, slab_to); }
        snprintf(from_grid, sizeof from_grid, "1x%d", P);
        snprintf(to_grid, sizeof to_grid, "1x%d", P);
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

    /* ---- communication plan (same as redist.c) ---- */
    box_t *sbox = XMALLOC(box_t, P), *rbox = XMALLOC(box_t, P);
    int *scount = XMALLOC(int, P), *sdispl = XMALLOC(int, P);
    int *rcount = XMALLOC(int, P), *rdispl = XMALLOC(int, P);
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

    /* ---- memory: GPU arrays, pinned host staging buffers for MPI ---- */
    long nin = box_count(src[rank]), nout = box_count(dst[rank]);
    size_t sbytes = (stotal ? stotal : 1) * sizeof(elem_t), rbytes = (rtotal ? rtotal : 1) * sizeof(elem_t);
    elem_t *hin = XMALLOC(elem_t, nin ? nin : 1), *hout = XMALLOC(elem_t, nout ? nout : 1);
    if (!hin || !hout) { fprintf(stderr, "rank %d: out of host memory\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    fill(hin, src[rank], N);

    elem_t *din, *dout, *dsbuf, *drbuf, *hsbuf, *hrbuf;
    CUDA_CHECK(cudaMalloc((void **)&din, (nin ? nin : 1) * sizeof(elem_t)));
    CUDA_CHECK(cudaMalloc((void **)&dout, (nout ? nout : 1) * sizeof(elem_t)));
    CUDA_CHECK(cudaMalloc((void **)&dsbuf, sbytes));
    CUDA_CHECK(cudaMalloc((void **)&drbuf, rbytes));
    CUDA_CHECK(cudaMallocHost((void **)&hsbuf, sbytes));
    CUDA_CHECK(cudaMallocHost((void **)&hrbuf, rbytes));
    CUDA_CHECK(cudaMemcpy(din, hin, nin * sizeof(elem_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dout, 0, (nout ? nout : 1) * sizeof(elem_t)));
    memset(hsbuf, 0, sbytes);            /* touch host pages before timing */
    memset(hrbuf, 0, rbytes);

    MPI_Request *req = XMALLOC(MPI_Request, 2 * P);
    double *t = XMALLOC(double, 4 * (size_t)iters);   /* pack, exchange, unpack, total */

    /* ---- warm-up + timed runs ---- */
    for (int it = -warmup; it < iters; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = MPI_Wtime();

        for (int p = 0; p < P; p++)
            if (scount[p]) pack_piece(din, dsbuf + sdispl[p], src[rank], sbox[p]);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t1 = MPI_Wtime();

        /* GPU -> host, MPI on host buffers, host -> GPU (MPI here is not CUDA-aware) */
        CUDA_CHECK(cudaMemcpy(hsbuf, dsbuf, stotal * sizeof(elem_t), cudaMemcpyDeviceToHost));
        if (!is_p2p) {
            MPI_Alltoallv(hsbuf, scount, sdispl, ELEM_MPI, hrbuf, rcount, rdispl, ELEM_MPI, MPI_COMM_WORLD);
        } else {
            int nreq = 0;
            for (int k = 0; k < P; k++) {          /* neighbours first, as in redist.c */
                int p = (rank - k + P) % P;
                if (rcount[p]) MPI_Irecv(hrbuf + rdispl[p], rcount[p], ELEM_MPI, p, 0, MPI_COMM_WORLD, &req[nreq++]);
            }
            for (int k = 0; k < P; k++) {
                int p = (rank + k) % P;
                if (scount[p]) MPI_Isend(hsbuf + sdispl[p], scount[p], ELEM_MPI, p, 0, MPI_COMM_WORLD, &req[nreq++]);
            }
            MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
        }
        CUDA_CHECK(cudaMemcpy(drbuf, hrbuf, rtotal * sizeof(elem_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        double t2 = MPI_Wtime();

        for (int p = 0; p < P; p++)
            if (rcount[p]) unpack_piece(dout, drbuf + rdispl[p], dst[rank], rbox[p]);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t3 = MPI_Wtime();

        if (it >= 0) {
            t[4 * it + 0] = t1 - t0; t[4 * it + 1] = t2 - t1;
            t[4 * it + 2] = t3 - t2; t[4 * it + 3] = t3 - t0;
        }
    }

    /* ---- correctness: copy the result back and check it on the host ---- */
    CUDA_CHECK(cudaMemcpy(hout, dout, nout * sizeof(elem_t), cudaMemcpyDeviceToHost));
    long errors = check(hout, dst[rank], N), all_errors = 0;
    MPI_Reduce(&errors, &all_errors, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ---- slowest rank per run, then median + CI over runs ---- */
    double *tmax = XMALLOC(double, 4 * (size_t)iters);
    MPI_Reduce(t, tmax, 4 * iters, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long max_bytes, max_msgs;
    MPI_Reduce(&off_bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&off_msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

    /* number of nodes = number of node-leaders (shm_rank 0) */
    char nodes_str[16] = "?";
    {
        int is_leader = (shm_rank == 0), n_nodes;
        MPI_Reduce(&is_leader, &n_nodes, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        snprintf(nodes_str, sizeof nodes_str, "%d", n_nodes);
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
        double med[4], lo[4], hi[4], *col = XMALLOC(double, iters);
        for (int k = 0; k < 4; k++) {
            for (int it = 0; it < iters; it++) col[it] = 1e6 * tmax[4 * it + k];
            median_ci(col, iters, &med[k], &lo[k], &hi[k]);
        }
        const char *header =
            "id,case,method,N,P,from_grid,to_grid,placement,nodes,iters,"
            "pack_us,exchange_us,unpack_us,total_us,total_ci_lo_us,total_ci_hi_us,"
            "exchange_ci_lo_us,exchange_ci_hi_us,max_bytes_per_rank,max_msgs_per_rank,correct,backend,host,job\n";
        /* where and in which job this ran: results differ between machines and between jobs */
        char host[MPI_MAX_PROCESSOR_NAME + 1] = "";
        int host_len = 0;
        MPI_Get_processor_name(host, &host_len);
        host[strcspn(host, ".")] = 0;            /* short name, without the domain */
        const char *job = getenv("SLURM_JOB_ID");
        char line[768];
        snprintf(line, sizeof line,
                 "%s,%s,%s,%ld,%d,%s,%s,%s,%s,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%ld,%ld,%s,%s,%s,%s\n",
                 id, cas, method, N, P, from_grid, to_grid, placement, nodes_str, iters,
                 med[0], med[1], med[2], med[3], lo[3], hi[3], lo[1], hi[1],
                 max_bytes, max_msgs, all_errors == 0 ? "yes" : "NO", "gpu", host, job ? job : "");
        if (csv) {
            FILE *f = fopen(csv, "r");
            int fresh = (f == NULL);
            if (f) fclose(f);
            f = fopen(csv, "a");
            if (f) { if (fresh) fputs(header, f); fputs(line, f); fclose(f); }
        }
        fputs(header, stdout);
        fputs(line, stdout);
        if (all_errors) fprintf(stderr, "ERROR: %ld wrong values after redistribution\n", all_errors);
        free(col);
    }

    CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout));
    CUDA_CHECK(cudaFree(dsbuf)); CUDA_CHECK(cudaFree(drbuf));
    CUDA_CHECK(cudaFreeHost(hsbuf)); CUDA_CHECK(cudaFreeHost(hrbuf));
    MPI_Comm_free(&shm);
    free(src); free(dst); free(sbox); free(rbox); free(scount); free(sdispl); free(rcount); free(rdispl);
    free(hin); free(hout); free(req); free(t); free(tmax);
    MPI_Finalize();
    return all_errors ? 2 : 0;
}
