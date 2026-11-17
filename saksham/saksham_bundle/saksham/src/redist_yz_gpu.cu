/* redist_yz_gpu.cu - GPU version of redist_yz.c (same boxes, same timing, same CSV, backend "gpu").
 *
 * Cases: ypencil_zpencil (P15-P20), block_zslab (B11-B12). Methods: alltoallv (M1), p2p (M2),
 * alltoallw (M3). The library method (M4) is CPU-only: 2DECOMP&FFT has no GPU path.
 *
 * As in redist_gpu.cu (Leo):
 *   - tensors and packed buffers live in GPU memory; pack and unpack are CUDA kernels.
 *   - the cluster's MPI is not CUDA-aware, so MPI runs on pinned host buffers and the
 *     GPU <-> host copies are part of "exchange_us".
 *   - one rank per GPU: GPU index = rank's index among the ranks on its node.
 * M3 on a non-CUDA-aware MPI: MPI datatypes can only describe host memory, so the whole
 * input tensor is copied GPU -> host, MPI_Alltoallw runs on host arrays, and the whole
 * output tensor is copied back. These full-array copies are in "exchange_us"; this is the
 * honest cost of using datatypes without CUDA-aware MPI.
 *
 * Build: make (builds bin/redist_yz_gpu)
 * Run:   mpirun -np 4 ./redist_yz_gpu --case ypencil_zpencil --method alltoallv -N 128 --pgrid 2,2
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

/* ---------------- packing on the GPU (same as redist_gpu.cu) ---------------- */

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

/* M3: datatype for sub-box `sub` inside the (host) array of `own`, x fastest. */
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

/* ---------------- layouts (same as redist_yz.c) ---------------- */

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
        "usage: redist_yz_gpu --case ypencil_zpencil|block_zslab --method alltoallv|p2p|alltoallw -N n\n"
        "              [--pgrid px,pc]     pencil grid, pc = partners (default: near-square)\n"
        "              [--grid gx,gy,gz]   3D block grid (block case, default: near-cubic)\n"
        "              [--warmup 10] [--iters 50] [--id P15] [--placement 1node|nodes]\n"
        "              [--csv results.csv] [--raw raw.csv]\n");
}

static void default_grid3(int P, int g[3])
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
    int warmup = 10, iters = 50, g[3] = { 0, 0, 0 }, px = 0, pc = 0;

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
        else { if (rank == 0) usage(); MPI_Abort(MPI_COMM_WORLD, 1); }
        i++;
    }

    int is_pencil = cas && !strcmp(cas, "ypencil_zpencil");
    int is_block  = cas && !strcmp(cas, "block_zslab");
    int is_w   = method && !strcmp(method, "alltoallw");
    int is_v   = method && !strcmp(method, "alltoallv");
    int is_p2p = method && !strcmp(method, "p2p");
    if ((!is_pencil && !is_block) || !(is_w || is_v || is_p2p) || N <= 0 || iters < 1) {
        if (rank == 0) usage();
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- one GPU per rank ---- */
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

    /* ---- layouts and the communicator of ranks that exchange ---- */
    box_t *src = XMALLOC(box_t, P), *dst = XMALLOC(box_t, P);
    char from_grid[32], to_grid[32];
    MPI_Comm comm;
    int C, *peer;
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
        for (int r = 0; r < P; r++) { src[r] = ypencil_box(N, px, pc, r); dst[r] = zpencil_box(N, px, pc, r); }
        int ix = rank % px, ic = rank / px;
        MPI_Comm_split(MPI_COMM_WORLD, ix, ic, &comm);
        C = pc;
        peer = XMALLOC(int, C);
        for (int j = 0; j < C; j++) peer[j] = ix + px * j;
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
        peer = XMALLOC(int, C);
        for (int j = 0; j < C; j++) peer[j] = j;
        snprintf(from_grid, sizeof from_grid, "%dx%dx%d", g[0], g[1], g[2]);
        snprintf(to_grid, sizeof to_grid, "1x%d", P);
    }
    int me;
    MPI_Comm_rank(comm, &me);

    /* ---- communication plan, indexed by member j of comm ---- */
    box_t *sbox = XMALLOC(box_t, C), *rbox = XMALLOC(box_t, C);
    int *scount = XMALLOC(int, C), *sdispl = XMALLOC(int, C);
    int *rcount = XMALLOC(int, C), *rdispl = XMALLOC(int, C);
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

    /* ---- memory: GPU tensors; pinned host staging (packed buffers, or whole tensors for M3) ---- */
    long nin = box_count(src[rank]), nout = box_count(dst[rank]);
    size_t inbytes = (nin ? nin : 1) * sizeof(elem_t), outbytes = (nout ? nout : 1) * sizeof(elem_t);
    size_t sbytes = (stotal ? stotal : 1) * sizeof(elem_t), rbytes = (rtotal ? rtotal : 1) * sizeof(elem_t);
    elem_t *hin = XMALLOC(elem_t, nin ? nin : 1), *hout = XMALLOC(elem_t, nout ? nout : 1);
    if (!hin || !hout) { fprintf(stderr, "rank %d: out of host memory\n", rank); MPI_Abort(MPI_COMM_WORLD, 1); }
    fill(hin, src[rank], N);

    elem_t *din, *dout, *dsbuf = NULL, *drbuf = NULL, *hsbuf = NULL, *hrbuf = NULL, *hin_st = NULL, *hout_st = NULL;
    CUDA_CHECK(cudaMalloc((void **)&din, inbytes));
    CUDA_CHECK(cudaMalloc((void **)&dout, outbytes));
    CUDA_CHECK(cudaMemcpy(din, hin, nin * sizeof(elem_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dout, 0, outbytes));
    if (is_w) {
        CUDA_CHECK(cudaMallocHost((void **)&hin_st, inbytes));
        CUDA_CHECK(cudaMallocHost((void **)&hout_st, outbytes));
        memset(hin_st, 0, inbytes);
        memset(hout_st, 0, outbytes);
    } else {
        CUDA_CHECK(cudaMalloc((void **)&dsbuf, sbytes));
        CUDA_CHECK(cudaMalloc((void **)&drbuf, rbytes));
        CUDA_CHECK(cudaMallocHost((void **)&hsbuf, sbytes));
        CUDA_CHECK(cudaMallocHost((void **)&hrbuf, rbytes));
        memset(hsbuf, 0, sbytes);
        memset(hrbuf, 0, rbytes);
    }

    /* ---- M3 datatypes, built once ---- */
    MPI_Datatype *stype = NULL, *rtype = NULL;
    int *wscount = NULL, *wrcount = NULL, *wdispl = NULL;
    if (is_w) {
        stype = XMALLOC(MPI_Datatype, C); rtype = XMALLOC(MPI_Datatype, C);
        wscount = XMALLOC(int, C); wrcount = XMALLOC(int, C);
        wdispl = (int *)calloc(C, sizeof(int));
        for (int j = 0; j < C; j++) {
            wscount[j] = scount[j] ? 1 : 0;
            wrcount[j] = rcount[j] ? 1 : 0;
            stype[j] = scount[j] ? subarray_type(src[rank], sbox[j]) : ELEM_MPI;
            rtype[j] = rcount[j] ? subarray_type(dst[rank], rbox[j]) : ELEM_MPI;
        }
    }

    MPI_Request *req = XMALLOC(MPI_Request, 2 * C);
    double *t = XMALLOC(double, 4 * (size_t)iters);   /* pack, exchange, unpack, total */

    /* ---- warm-up + timed runs ---- */
    for (int it = -warmup; it < iters; it++) {
        MPI_Barrier(MPI_COMM_WORLD);
        CUDA_CHECK(cudaDeviceSynchronize());
        double t0 = MPI_Wtime(), t1, t2, t3;

        if (is_w) {
            t1 = t0;
            CUDA_CHECK(cudaMemcpy(hin_st, din, nin * sizeof(elem_t), cudaMemcpyDeviceToHost));
            MPI_Alltoallw(hin_st, wscount, wdispl, stype, hout_st, wrcount, wdispl, rtype, comm);
            CUDA_CHECK(cudaMemcpy(dout, hout_st, nout * sizeof(elem_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            t2 = t3 = MPI_Wtime();
        } else {
            for (int j = 0; j < C; j++)
                if (scount[j]) pack_piece(din, dsbuf + sdispl[j], src[rank], sbox[j]);
            CUDA_CHECK(cudaDeviceSynchronize());
            t1 = MPI_Wtime();

            CUDA_CHECK(cudaMemcpy(hsbuf, dsbuf, stotal * sizeof(elem_t), cudaMemcpyDeviceToHost));
            if (is_v) {
                MPI_Alltoallv(hsbuf, scount, sdispl, ELEM_MPI, hrbuf, rcount, rdispl, ELEM_MPI, comm);
            } else {
                int nreq = 0;
                for (int k = 0; k < C; k++) {
                    int j = (me - k + C) % C;
                    if (rcount[j]) MPI_Irecv(hrbuf + rdispl[j], rcount[j], ELEM_MPI, j, 0, comm, &req[nreq++]);
                }
                for (int k = 0; k < C; k++) {
                    int j = (me + k) % C;
                    if (scount[j]) MPI_Isend(hsbuf + sdispl[j], scount[j], ELEM_MPI, j, 0, comm, &req[nreq++]);
                }
                MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
            }
            CUDA_CHECK(cudaMemcpy(drbuf, hrbuf, rtotal * sizeof(elem_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaDeviceSynchronize());
            t2 = MPI_Wtime();

            for (int j = 0; j < C; j++)
                if (rcount[j]) unpack_piece(dout, drbuf + rdispl[j], dst[rank], rbox[j]);
            CUDA_CHECK(cudaDeviceSynchronize());
            t3 = MPI_Wtime();
        }

        if (it >= 0) {
            t[4 * it + 0] = t1 - t0; t[4 * it + 1] = t2 - t1;
            t[4 * it + 2] = t3 - t2; t[4 * it + 3] = t3 - t0;
        }
    }

    /* ---- correctness ---- */
    CUDA_CHECK(cudaMemcpy(hout, dout, nout * sizeof(elem_t), cudaMemcpyDeviceToHost));
    long errors = check(hout, dst[rank], N), all_errors = 0;
    MPI_Reduce(&errors, &all_errors, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    /* ---- slowest rank per run, then median + CI over runs ---- */
    double *tmax = XMALLOC(double, 4 * (size_t)iters);
    MPI_Reduce(t, tmax, 4 * iters, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    long max_bytes, max_msgs;
    MPI_Reduce(&off_bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&off_msgs, &max_msgs, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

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

    if (is_w) {
        for (int j = 0; j < C; j++) {
            if (scount[j]) MPI_Type_free(&stype[j]);
            if (rcount[j]) MPI_Type_free(&rtype[j]);
        }
        free(stype); free(rtype); free(wscount); free(wrcount); free(wdispl);
        CUDA_CHECK(cudaFreeHost(hin_st)); CUDA_CHECK(cudaFreeHost(hout_st));
    } else {
        CUDA_CHECK(cudaFree(dsbuf)); CUDA_CHECK(cudaFree(drbuf));
        CUDA_CHECK(cudaFreeHost(hsbuf)); CUDA_CHECK(cudaFreeHost(hrbuf));
    }
    CUDA_CHECK(cudaFree(din)); CUDA_CHECK(cudaFree(dout));
    MPI_Comm_free(&comm);
    MPI_Comm_free(&shm);
    free(src); free(dst); free(peer); free(sbox); free(rbox);
    free(scount); free(sdispl); free(rcount); free(rdispl);
    free(hin); free(hout); free(req); free(t); free(tmax);
    MPI_Finalize();
    return all_errors ? 2 : 0;
}
