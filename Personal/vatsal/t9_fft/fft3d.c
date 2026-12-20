/*
 * T9: our own distributed 3D FFT. Local FFTs with sequential oneMKL, transposes with Source/ (M1-M3).
 *
 *   mpirun -np P fft3d --decomp slab|pencil --method alltoallv|p2p|alltoallw [--pr a --pc b]
 *                      [--io native|block] [--grid gx,gy,gz] -N n | --Nx --Ny --Nz [options]
 *
 * Complex double, x fastest in memory, then y, then z. Forward and backward, both unscaled.
 *
 *   slab    forward   [block->zslab] xy-FFT | slab_zy        | z-FFT                     [yslab->block]
 *           backward  [block->yslab] z-FFT  | yslab->zslab   | xy-FFT                    [zslab->block]
 *   pencil  forward   [block->xpencil] x-FFT | pencil_xy | y-FFT | ypencil_zpencil | z-FFT [zpencil->block]
 *           backward  [block->zpencil] z-FFT | z->y      | y-FFT | y->x            | x-FFT [xpencil->block]
 *
 * The forward transposes and block_* come from Source/; the reverse ones and the block outputs are
 * built from boxes (boxplan.h). x- and z-FFTs are one batched oneMKL call; y-FFTs on a y-pencil are
 * one batched call per z-plane. The first FFT reads the input and writes elsewhere (the input is
 * kept); the others work in place.
 *
 * Checks before anything is timed, on every rank:
 *   - boxes: each stage's input box is the previous stage's output box (e.g. the y-pencils of
 *     pencil_xy and ypencil_zpencil), and the backward FFT ends in the forward FFT's input layout;
 *   - plane wave (as fft/fft_bench.c): the forward result is Nx*Ny*Nz at one point and 0 elsewhere,
 *     and backward(forward(in)) = Nx*Ny*Nz * in. A wrong run gets correct=NO and is not timed;
 *   - error against a P = 1 run (--ref DIR): a pseudo-random input, forward and backward separately,
 *     compared with the result of a P = 1 run of the same decomposition, which wrote it with
 *     --write-ref. Max error and relative L2 error, both relative to the reference.
 *
 * Output: common.h's CSV, one row for the forward and one for the backward FFT (case
 * fft_<decomp>_fwd / _bwd, method ours-<method>[-block], as the library rows of T11). pack, exchange
 * and unpack are summed over all transposes of the direction. --stages FILE adds one line per
 * direction: the median (of the slowest rank) of every stage, and the errors.
 */
#include "boxplan.h"
#include "../../../common.h"

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <mkl_dfti.h>

static void dfti(MKL_LONG status, const char *what)
{
    if (status && !DftiErrorClass(status, DFTI_NO_ERROR)) {
        fprintf(stderr, "oneMKL FFT: %s failed: %s\n", what, DftiErrorMessage(status));
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
}

/* ------------------------------------------------------------- pipeline */

enum { FFT_X, FFT_Y, FFT_Z, FFT_XY };
enum { B_IN, B_OUT, B_W1, B_W2, NBUF };
/* Columns of the stages CSV: up to two input stages (block or root -> first FFT layout), the FFT, up to
 * two output stages. A slab FFT leaves tr2 and fft3 empty, a native one all io columns. */
enum { C_IO_IN, C_IO_IN2, C_FFT1, C_TR1, C_FFT2, C_TR2, C_FFT3, C_IO_OUT, C_IO_OUT2, NCOLS };
static const char *col_names[NCOLS] = {"io_in", "io_in2", "fft1", "tr1", "fft2", "tr2", "fft3", "io_out",
                                       "io_out2"};

typedef struct {
    int is_fft;
    const char *name;
    int col;
    redistribution_plan *plan;    /* transpose */
    int axes;                     /* FFT: FFT_X ... */
    redistribution_box box;       /* FFT: the local box it works on */
    long out_elems;               /* elements of the box it ends in */
    DFTI_DESCRIPTOR_HANDLE h;
    int src, dst;                 /* B_IN ... */
} stage;

#define MAX_STAGES 10
typedef struct {
    int forward, n;
    stage st[MAX_STAGES];
    redistribution_box in_box, out_box;
    long max_elems;
} pipeline;

static void add_transpose(pipeline *p, const char *name, int col, redistribution_plan *plan)
{
    p->st[p->n++] = (stage){.is_fft = 0, .name = name, .col = col, .plan = plan};
}

static void add_fft(pipeline *p, const char *name, int col, int axes)
{
    p->st[p->n++] = (stage){.is_fft = 1, .name = name, .col = col, .axes = axes};
}

/* `howmany` FFTs over the axes of one stage, on a local box (x fastest). */
static DFTI_DESCRIPTOR_HANDLE make_fft(int axes, redistribution_box b, int in_place)
{
    const long nx = b.x1 - b.x0, ny = b.y1 - b.y0, nz = b.z1 - b.z0;
    DFTI_DESCRIPTOR_HANDLE h;
    MKL_LONG s[3] = {0, 0, 0}, howmany, dist;
    if (axes == FFT_XY) {
        MKL_LONG n[2] = {ny, nx};
        dfti(DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 2, n), "create");
        s[1] = nx; s[2] = 1; howmany = nz; dist = nx * ny;
    } else {
        MKL_LONG len = axes == FFT_X ? nx : axes == FFT_Y ? ny : nz;
        dfti(DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 1, len), "create");
        if (axes == FFT_X)      { s[1] = 1;       howmany = ny * nz; dist = nx; }
        else if (axes == FFT_Y) { s[1] = nx;      howmany = nx;      dist = 1; }  /* one z-plane */
        else                    { s[1] = nx * ny; howmany = nx * ny; dist = 1; }
    }
    dfti(DftiSetValue(h, DFTI_PLACEMENT, in_place ? DFTI_INPLACE : DFTI_NOT_INPLACE), "placement");
    dfti(DftiSetValue(h, DFTI_FWD_STRIDES, s), "forward strides");
    dfti(DftiSetValue(h, DFTI_BWD_STRIDES, s), "backward strides");
    dfti(DftiSetValue(h, DFTI_NUMBER_OF_TRANSFORMS, howmany), "number of transforms");
    dfti(DftiSetValue(h, DFTI_FWD_DISTANCE, dist), "forward distance");
    dfti(DftiSetValue(h, DFTI_BWD_DISTANCE, dist), "backward distance");
    dfti(DftiCommitDescriptor(h), "commit");
    return h;
}

/* Follows the boxes through the stages (returns 1 if a transpose does not start from the box the
 * previous stage ended in), assigns the buffers and creates the FFT descriptors. p->in_box must be
 * set. Buffers, from the end: the last stage writes B_OUT; an FFT works in place, except the first,
 * which reads B_IN; a transpose reads from a work buffer other than the one it writes. */
static int pipeline_finish(pipeline *p)
{
    int bad = 0;
    redistribution_box cur = p->in_box;
    for (int i = 0; i < p->n; i++) {
        stage *s = &p->st[i];
        if (s->is_fft) {
            s->box = cur;
        } else {
            redistribution_box from, to;
            redistribution_plan_local_boxes(s->plan, &from, &to);
            bad |= !box_equal(from, cur);
            cur = to;
        }
        s->out_elems = box_count(cur);
    }
    p->out_box = cur;

    p->st[p->n - 1].dst = B_OUT;
    for (int i = p->n - 1; i >= 1; i--) {
        stage *s = &p->st[i];
        s->src = s->is_fft ? s->dst : (s->dst == B_W1 ? B_W2 : B_W1);
        p->st[i - 1].dst = s->src;
    }
    p->st[0].src = B_IN;
    /* work buffers: as large as the largest box written to them (with --io root, rank 0's input and
     * output hold the whole tensor, but the work buffers only its part) */
    p->max_elems = 0;
    for (int i = 0; i < p->n; i++)
        if ((p->st[i].dst == B_W1 || p->st[i].dst == B_W2) && p->st[i].out_elems > p->max_elems)
            p->max_elems = p->st[i].out_elems;
    for (int i = 0; i < p->n; i++)
        if (p->st[i].is_fft) p->st[i].h = make_fft(p->st[i].axes, p->st[i].box, p->st[i].src == p->st[i].dst);
    return bad;
}

static void exec_fft(const stage *s, int forward, elem_t *src, elem_t *dst)
{
    const long nx = s->box.x1 - s->box.x0, ny = s->box.y1 - s->box.y0, nz = s->box.z1 - s->box.z0;
    const long planes = s->axes == FFT_Y ? nz : 1, step = nx * ny;
    for (long k = 0; k < planes; k++) {
        elem_t *a = src + k * step, *b = dst + k * step;
        MKL_LONG st;
        if (src == dst) st = forward ? DftiComputeForward(s->h, a) : DftiComputeBackward(s->h, a);
        else            st = forward ? DftiComputeForward(s->h, a, b) : DftiComputeBackward(s->h, a, b);
        dfti(st, s->name);
    }
}

/* One FFT. sec[i]: time of stage i; phases: pack, exchange, unpack summed over the transposes. */
static void pipeline_run(const pipeline *p, elem_t *buf[NBUF], double sec[MAX_STAGES], double phases[3])
{
    phases[0] = phases[1] = phases[2] = 0;
    for (int i = 0; i < p->n; i++) {
        const stage *s = &p->st[i];
        const double t0 = MPI_Wtime();
        if (s->is_fft) {
            exec_fft(s, p->forward, buf[s->src], buf[s->dst]);
        } else {
            double ph[3] = {0, 0, 0};
            redistribution_plan_exec(s->plan, buf[s->src], buf[s->dst], ph);
            for (int k = 0; k < 3; k++) phases[k] += ph[k];
        }
        sec[i] = MPI_Wtime() - t0;
    }
#ifdef T9_BREAK   /* test build (make fft3d_broken): one wrong value, the checks must catch it */
    if (p->forward && box_count(p->out_box) > 0 && p->out_box.x0 == 0 && p->out_box.y0 == 0 &&
        p->out_box.z0 == 0)
        buf[B_OUT][0] += 1.0;
#endif
}

static void pipeline_free(pipeline *p)
{
    for (int i = 0; i < p->n; i++)
        if (p->st[i].is_fft) DftiFreeDescriptor(&p->st[i].h);
}

static long pipeline_remote_bytes(const pipeline *p, long *messages)
{
    long bytes = 0, b, m;
    *messages = 0;
    for (int i = 0; i < p->n; i++)
        if (!p->st[i].is_fft) {
            redistribution_plan_remote_stats(p->st[i].plan, &b, &m);
            bytes += b;
            *messages += m;
        }
    return bytes;
}

/* ------------------------------------------------------------ input data */

static const long WAVE[3] = {1, 2, 3};

static elem_t wave(const long d[3], long x, long y, long z)
{
    const double ph = (double)((WAVE[0] * x) % d[0]) / (double)d[0] +
                      (double)((WAVE[1] * y) % d[1]) / (double)d[1] +
                      (double)((WAVE[2] * z) % d[2]) / (double)d[2];
    return cexp(2.0 * 3.14159265358979323846 * I * ph);
}

/* Pseudo-random values in [-1, 1) + i [-1, 1), a function of the global position only. */
static elem_t noise(const long d[3], long x, long y, long z)
{
    uint64_t v = (uint64_t)(x + d[0] * (y + d[1] * z)) + 0x9E3779B97F4A7C15ULL;
    double r[2];
    for (int k = 0; k < 2; k++) {
        v += 0x9E3779B97F4A7C15ULL;
        uint64_t q = v;
        q = (q ^ (q >> 30)) * 0xBF58476D1CE4E5B9ULL;
        q = (q ^ (q >> 27)) * 0x94D049BB133111EBULL;
        q ^= q >> 31;
        r[k] = (double)(q >> 11) / 9007199254740992.0 * 2.0 - 1.0;
    }
    return r[0] + I * r[1];
}

static void fill(const long d[3], redistribution_box b, elem_t *a, elem_t (*f)(const long *, long, long, long),
                 double scale)
{
    size_t i = 0;
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++) a[i++] = scale * f(d, x, y, z);
}

/* Largest error of the forward result of the plane wave. */
static double wave_fwd_error(const long d[3], redistribution_box b, const elem_t *a)
{
    const double total = (double)d[0] * d[1] * d[2];
    double err = 0;
    size_t i = 0;
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++, i++) {
                const int peak = x == WAVE[0] % d[0] && y == WAVE[1] % d[1] && z == WAVE[2] % d[2];
                const double e = cabs(a[i] - (peak ? total : 0.0));
                if (!(e <= err)) err = e;   /* also catches NaN */
            }
    return err;
}

/* Largest error of backward(forward(wave)) = total * wave. */
static double wave_back_error(const long d[3], redistribution_box b, const elem_t *a)
{
    const double total = (double)d[0] * d[1] * d[2];
    double err = 0;
    size_t i = 0;
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++, i++) {
                const double e = cabs(a[i] - total * wave(d, x, y, z));
                if (!(e <= err)) err = e;
            }
    return err;
}

/* ------------------------------------------------- reference of a P = 1 run */

/* Reads or writes this rank's box of the global array in a file (x fastest, then y, then z), with
 * collective MPI-IO, in pieces of at most 2^24 elements (no 2 GiB limits). */
static int ref_io(const char *path, int write, const long d[3], redistribution_box b, elem_t *a)
{
    MPI_File fh;
    const int mode = write ? MPI_MODE_CREATE | MPI_MODE_WRONLY : MPI_MODE_RDONLY;
    if (MPI_File_open(MPI_COMM_WORLD, path, mode, MPI_INFO_NULL, &fh) != MPI_SUCCESS) return -1;
    int sizes[3] = {(int)d[2], (int)d[1], (int)d[0]};
    int sub[3] = {(int)(b.z1 - b.z0), (int)(b.y1 - b.y0), (int)(b.x1 - b.x0)};
    int start[3] = {(int)b.z0, (int)b.y0, (int)b.x0};
    MPI_Datatype ft;   /* an empty box (ranks other than 0 with --io root) reads and writes nothing */
    if (box_count(b) > 0) MPI_Type_create_subarray(3, sizes, sub, start, MPI_ORDER_C, MPI_C_DOUBLE_COMPLEX, &ft);
    else MPI_Type_contiguous(1, MPI_C_DOUBLE_COMPLEX, &ft);
    MPI_Type_commit(&ft);
    MPI_File_set_view(fh, 0, MPI_C_DOUBLE_COMPLEX, ft, "native", MPI_INFO_NULL);
    const long n = box_count(b), piece = 1L << 24;
    long pieces = (n + piece - 1) / piece, most;
    MPI_Allreduce(&pieces, &most, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
    int err = 0;
    for (long k = 0; k < most; k++) {
        long off = k * piece, cnt = off < n ? (n - off < piece ? n - off : piece) : 0;
        int rc = write ? MPI_File_write_all(fh, a + (off < n ? off : 0), (int)cnt, MPI_C_DOUBLE_COMPLEX,
                                            MPI_STATUS_IGNORE)
                       : MPI_File_read_all(fh, a + (off < n ? off : 0), (int)cnt, MPI_C_DOUBLE_COMPLEX,
                                           MPI_STATUS_IGNORE);
        err |= rc != MPI_SUCCESS;
    }
    MPI_File_close(&fh);
    MPI_Type_free(&ft);
    return redist_any_rank_failed(MPI_COMM_WORLD, err) ? -1 : 0;
}

/* Compares a with the reference file: err[0] = max |a - ref| / max |ref|,
 * err[1] = ||a - ref||_2 / ||ref||_2. -1 if there is no reference. */
static void ref_compare(const char *path, const long d[3], redistribution_box b, const elem_t *a,
                        double err[2])
{
    err[0] = err[1] = -1;
    int missing = 0;
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) missing = access(path, R_OK) != 0;
    MPI_Bcast(&missing, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (missing) return;
    const long n = box_count(b);
    elem_t *ref = malloc((size_t)(n ? n : 1) * sizeof(elem_t));
    if (redist_any_rank_failed(MPI_COMM_WORLD, ref == NULL) || ref_io(path, 0, d, b, ref) != 0) {
        free(ref);
        return;
    }
    double loc[2] = {0, 0}, sum[2] = {0, 0}, glob_max[2], glob_sum[2];   /* max diff, max ref; sums */
    for (long i = 0; i < n; i++) {
        const double e = cabs(a[i] - ref[i]), r = cabs(ref[i]);
        if (!(e <= loc[0])) loc[0] = e;
        if (r > loc[1]) loc[1] = r;
        sum[0] += e * e;
        sum[1] += r * r;
    }
    free(ref);
    MPI_Allreduce(loc, glob_max, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(sum, glob_sum, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    err[0] = glob_max[0] / glob_max[1];
    err[1] = sqrt(glob_sum[0] / glob_sum[1]);
}

/* Writes the reference: into a temporary file first, renamed when complete, so a run in another job
 * never reads half a file. */
static int ref_write(const char *path, const long d[3], redistribution_box b, const elem_t *a)
{
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp.%ld", path, (long)getpid());
    int err = ref_io(tmp, 1, d, b, (elem_t *)a);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0 && !err) err = rename(tmp, path) != 0;
    MPI_Bcast(&err, 1, MPI_INT, 0, MPI_COMM_WORLD);
    return err;
}

/* --------------------------------------------------------------- buffers */

static elem_t **buffer_sets(int sets, long n)
{
    elem_t **b = malloc((size_t)sets * sizeof(*b));
    int bad = b == NULL;
    for (int s = 0; !bad && s < sets; s++) {
        b[s] = malloc((size_t)(n ? n : 1) * sizeof(elem_t));
        bad = b[s] == NULL;
        if (!bad) memset(b[s], 0, (size_t)n * sizeof(elem_t));   /* touch the pages */
    }
    if (bad) {
        fprintf(stderr, "out of memory for %d buffer sets (lower --rot-k)\n", sets);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return b;
}

static void free_sets(elem_t **b, int sets)
{
    for (int s = 0; s < sets; s++) free(b[s]);
    free(b);
}

/* ----------------------------------------------------------------- main */

enum { IO_NATIVE, IO_BLOCK, IO_ROOT, IO_ROOT_SLAB };

/* METHOD_* of a method name: M1-M3, or shm (T8; only for --io-method with a root mode); -1 otherwise */
static int method_id(const char *name)
{
    return !strcmp(name, "alltoallv") ? METHOD_ALLTOALLV : !strcmp(name, "p2p") ? METHOD_P2P
         : !strcmp(name, "alltoallw") ? METHOD_ALLTOALLW : !strcmp(name, "shm") ? METHOD_SHM : -1;
}

/* A stage from rank 0's whole tensor to a layout (scatter) or back: method m, or T8's shared-memory window
 * for shm */
static redistribution_plan *root_plan(redist_method m, const long dims[3], const redistribution_box *src,
                                      const redistribution_box *dst, int scatter, int sets)
{
    return m == METHOD_SHM ? shm_plan_create(MPI_COMM_WORLD, dims, src, dst, scatter, sets, NULL)
                           : box_plan_create(MPI_COMM_WORLD, MPI_COMM_WORLD, m, dims, src, dst, sets);
}

/* With --io-method shm, rank 0's whole tensors (input, output and backward result) are the sets of the
 * windows of the shm stages: replace rank 0's buffers by them (no-op on the other ranks). */
static void use_shm_window(elem_t **b, int sets, const redistribution_plan *plan, int input_side, long n)
{
    for (int s = 0; s < sets; s++) {
        elem_t *w = redistribution_plan_shared_buffer(plan, s, input_side);
        if (!w) continue;
        free(b[s]);
        b[s] = w;
        memset(w, 0, (size_t)n * sizeof(elem_t));   /* touch the pages */
    }
}

static const char *swap_in_out(const char *name)
{
    static const char *pairs[][2] = {{"block_in", "block_out"}, {"root_in", "root_out"}, {"slab_in", "slab_out"}};
    for (int i = 0; i < 3; i++) {
        if (!strcmp(name, pairs[i][0])) return pairs[i][1];
        if (!strcmp(name, pairs[i][1])) return pairs[i][0];
    }
    return name;
}

static void usage(void)
{
    fprintf(stderr,
            "usage: fft3d --decomp slab|pencil --method alltoallv|p2p|alltoallw [--pr a --pc b]\n"
            "             [--io native|block|root|root-slab] [--io-method m|shm] [--grid gx,gy,gz]\n"
            "             -N n | --Nx a --Ny b --Nz c\n"
            "             [--stages FILE] [--ref DIR [--write-ref] [--ref-only]] [common.h options]\n");
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig config = parse_input(argc, argv);
    const char *decomp = "pencil", *method = "alltoallv", *io = "native", *io_method = NULL;
    const char *stages_file = NULL, *ref_dir = NULL;
    int grid[3] = {0, 0, 0}, write_ref = 0, ref_only = 0, bad_opt = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--decomp") && i + 1 < argc) decomp = argv[++i];
        else if (!strcmp(argv[i], "--method") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "--io") && i + 1 < argc) io = argv[++i];
        else if (!strcmp(argv[i], "--io-method") && i + 1 < argc) io_method = argv[++i];
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc)
            bad_opt |= sscanf(argv[++i], "%d,%d,%d", &grid[0], &grid[1], &grid[2]) != 3;
        else if (!strcmp(argv[i], "--stages") && i + 1 < argc) stages_file = argv[++i];
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) ref_dir = argv[++i];
        else if (!strcmp(argv[i], "--write-ref")) write_ref = 1;
        else if (!strcmp(argv[i], "--ref-only")) ref_only = 1;
    }
    const int pencil = !strcmp(decomp, "pencil");
    const int io_mode = !strcmp(io, "native") ? IO_NATIVE : !strcmp(io, "block") ? IO_BLOCK
                      : !strcmp(io, "root") ? IO_ROOT : !strcmp(io, "root-slab") ? IO_ROOT_SLAB : -1;
    const int block = io_mode == IO_BLOCK;
    if (!io_method) io_method = method;
    bad_opt |= !pencil && strcmp(decomp, "slab");
    bad_opt |= io_mode < 0 || method_id(method) < 0 || method_id(method) == METHOD_SHM || method_id(io_method) < 0;
    bad_opt |= method_id(io_method) == METHOD_SHM && io_mode != IO_ROOT && io_mode != IO_ROOT_SLAB;
    bad_opt |= (write_ref || ref_only) && !ref_dir;
    bad_opt |= write_ref && P != 1;
    const long dims[3] = {config.Nx, config.Ny, config.Nz};
    config.N = lround(cbrt((double)dims[0] * dims[1] * dims[2]));   /* as fft/fft_bench.c */

    /* process grid: slab 1 x P; pencil: --pr/--pc, default as square as possible with pr <= pc */
    if (!pencil) {
        bad_opt |= (config.pr > 0 && config.pr != 1) || (config.pc > 0 && config.pc != P);
        config.pr = 1;
        config.pc = P;
    } else if (config.pr <= 0 && config.pc <= 0) {
        int pr = (int)sqrt((double)P);
        while (P % pr) pr--;
        config.pr = pr;
        config.pc = P / pr;
    } else if (config.pr <= 0) {
        config.pr = config.pc > 0 && P % config.pc == 0 ? P / config.pc : 0;
    } else if (config.pc <= 0) {
        config.pc = P % config.pr == 0 ? P / config.pr : 0;
    }
    bad_opt |= config.pr * config.pc != P;
    if (config.help || bad_opt || config.iterations < 1 || config.warmup < 0) {
        if (rank == 0) usage();
        MPI_Finalize();
        return config.help ? 0 : 1;
    }
    const int sets = config.rot_k, iters = config.iterations;
    const int pgrid[2] = {config.pr, config.pc};

    /* ---- the FFT's own transposes (--method) */
    redistribution_plan *plans[16];   /* every plan, in the order of creation; destroyed in reverse */
    int nplans = 0;
#define KEEP(p) (plans[nplans++] = (p))
    redistribution_plan *tA = NULL, *tB = NULL;
    int bad;
    if (pencil) {
        bad = redistribution_plan_create(MPI_COMM_WORLD, "pencil_xy", method, dims, NULL, pgrid, sets, &tA);
        bad |= redistribution_plan_create(MPI_COMM_WORLD, "ypencil_zpencil", method, dims, NULL, pgrid, sets, &tB);
    } else {
        bad = redistribution_plan_create(MPI_COMM_WORLD, "slab_zy", method, dims, NULL, NULL, sets, &tA);
    }
    if (redist_any_rank_failed(MPI_COMM_WORLD, bad != 0)) {
        if (rank == 0)
            fprintf(stderr, "cannot create the transposes: %ldx%ldx%ld cannot be cut on the grid %dx%d\n",
                    dims[0], dims[1], dims[2], pgrid[0], pgrid[1]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    KEEP(tA);
    if (pencil) KEEP(tB);
    const redistribution_plan *last = pencil ? tB : tA;

    /* ---- input and output stages (--io-method): pre[] before the FFT, post[] after it.
     *   block      block -> first layout              | last layout -> block
     *   root       root -> first layout               | last layout -> root
     *   root-slab  root -> z-slabs [-> x-pencils]     | last layout -> z-slabs -> root
     * root: rank 0 holds the whole tensor, every other rank an empty box. The backward FFT uses the
     * same stages reversed. With --io-method shm (T8) only the stages to and from root use the shared
     * window; the stages between two layouts (slab_in, slab_out) use --method. */
    const redist_method iom = (redist_method)method_id(io_method);
    const int shm = iom == METHOD_SHM;
    const char *mid_method = shm ? method : io_method;
    const redist_method mid = (redist_method)method_id(mid_method);
    redistribution_plan *pre[2] = {NULL, NULL}, *post[2] = {NULL, NULL};
    const char *pre_name[2] = {NULL, NULL}, *post_name[2] = {NULL, NULL};
    int npre = 0, npost = 0;
    redistribution_box *root_boxes = calloc((size_t)P, sizeof(*root_boxes));   /* empty boxes */
    root_boxes[0] = (redistribution_box){0, dims[0], 0, dims[1], 0, dims[2]};
    bad = 0;
    if (io_mode == IO_BLOCK) {
        redistribution_plan *bin = NULL;
        bad = redistribution_plan_create(MPI_COMM_WORLD, pencil ? "block_xpencil" : "block_zslab", io_method, dims,
                                         grid, pencil ? pgrid : NULL, sets, &bin) != 0;
        if (!bad) {
            KEEP(bin);
            redistribution_plan_get_grids(bin, grid, NULL);
            pre[npre] = bin; pre_name[npre++] = "block_in";
            post[npost] = KEEP(box_plan_create(MPI_COMM_WORLD, MPI_COMM_WORLD, iom, dims, last->destination_boxes,
                                               bin->source_boxes, sets));
            post_name[npost++] = "block_out";
        }
    } else if (io_mode == IO_ROOT) {
        pre[npre] = KEEP(root_plan(iom, dims, root_boxes, tA->source_boxes, 1, sets));
        pre_name[npre++] = "root_in";
        post[npost] = KEEP(root_plan(iom, dims, last->destination_boxes, root_boxes, 0, sets));
        post_name[npost++] = "root_out";
    } else if (io_mode == IO_ROOT_SLAB) {
        const redistribution_box *zslabs = tA->source_boxes;   /* slab FFT: it starts in z-slabs */
        redistribution_plan *sx = NULL;
        if (pencil) {
            bad = redistribution_plan_create(MPI_COMM_WORLD, "slab_xpencil", mid_method, dims, NULL, pgrid, sets,
                                             &sx) != 0;
            if (!bad) {
                KEEP(sx);
                zslabs = sx->source_boxes;
            }
        }
        if (!bad) {
            pre[npre] = KEEP(root_plan(iom, dims, root_boxes, zslabs, 1, sets));
            pre_name[npre++] = "root_in";
            if (pencil) { pre[npre] = sx; pre_name[npre++] = "slab_in"; }
            post[npost] = KEEP(box_plan_create(MPI_COMM_WORLD, MPI_COMM_WORLD, mid, dims, last->destination_boxes,
                                               zslabs, sets));
            post_name[npost++] = "slab_out";
            post[npost] = KEEP(root_plan(iom, dims, zslabs, root_boxes, 0, sets));
            post_name[npost++] = "root_out";
        }
    }
    for (int k = 0; k < npost; k++) bad |= post[k] == NULL;
    for (int k = 0; k < npre; k++) bad |= pre[k] == NULL;
    if (redist_any_rank_failed(MPI_COMM_WORLD, bad)) {
        if (rank == 0)
            fprintf(stderr, "cannot create the input/output transposes for --io %s (block grid %d,%d,%d)\n", io,
                    grid[0], grid[1], grid[2]);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    free(root_boxes);

    /* ---- reverse transposes for the backward FFT. With shm, the forward output on rank 0 is the backward
     * input, so the reverse of root_out uses root_out's window; the reverse of root_in has its own (the
     * backward result). */
    redistribution_plan *rA = KEEP(reverse_plan_create(tA, sets, NULL));
    redistribution_plan *rB = pencil ? KEEP(reverse_plan_create(tB, sets, NULL)) : NULL;
    redistribution_plan *rpre[2] = {NULL, NULL}, *rpost[2] = {NULL, NULL};
    for (int k = 0; k < npre; k++) rpre[k] = KEEP(reverse_plan_create(pre[k], sets, NULL));
    for (int k = 0; k < npost; k++)
        rpost[k] = KEEP(reverse_plan_create(post[k], sets, post[k]->method == METHOD_SHM ? post[k] : NULL));
    bad = !rA || (pencil && !rB);
    for (int k = 0; k < npre; k++) bad |= rpre[k] == NULL;
    for (int k = 0; k < npost; k++) bad |= rpost[k] == NULL;
    if (redist_any_rank_failed(MPI_COMM_WORLD, bad)) {
        if (rank == 0) fprintf(stderr, "cannot create the reverse transposes\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* ---- the two pipelines */
    pipeline fw = {.forward = 1}, bw = {.forward = 0};
    for (int k = 0; k < npre; k++) add_transpose(&fw, pre_name[k], C_IO_IN + k, pre[k]);
    if (pencil) {
        add_fft(&fw, "fft_x", C_FFT1, FFT_X);
        add_transpose(&fw, "t_xy", C_TR1, tA);
        add_fft(&fw, "fft_y", C_FFT2, FFT_Y);
        add_transpose(&fw, "t_yz", C_TR2, tB);
        add_fft(&fw, "fft_z", C_FFT3, FFT_Z);
    } else {
        add_fft(&fw, "fft_xy", C_FFT1, FFT_XY);
        add_transpose(&fw, "t_zy", C_TR1, tA);
        add_fft(&fw, "fft_z", C_FFT2, FFT_Z);
    }
    for (int k = 0; k < npost; k++) add_transpose(&fw, post_name[k], C_IO_OUT + k, post[k]);

    /* backward: the output stages reversed come first, the input stages reversed last; a reversed stage
     * is named after its forward stage with _in and _out swapped (the reverse of root_out is root_in) */
    for (int k = 0; k < npost; k++)
        add_transpose(&bw, swap_in_out(post_name[npost - 1 - k]), C_IO_IN + k, rpost[npost - 1 - k]);
    if (pencil) {
        add_fft(&bw, "fft_z", C_FFT1, FFT_Z);
        add_transpose(&bw, "t_zy", C_TR1, rB);
        add_fft(&bw, "fft_y", C_FFT2, FFT_Y);
        add_transpose(&bw, "t_yx", C_TR2, rA);
        add_fft(&bw, "fft_x", C_FFT3, FFT_X);
    } else {
        add_fft(&bw, "fft_z", C_FFT1, FFT_Z);
        add_transpose(&bw, "t_yz", C_TR1, rA);
        add_fft(&bw, "fft_xy", C_FFT2, FFT_XY);
    }
    for (int k = 0; k < npre; k++)
        add_transpose(&bw, swap_in_out(pre_name[npre - 1 - k]), C_IO_OUT + k, rpre[npre - 1 - k]);

    redistribution_plan_local_boxes(npre ? pre[0] : tA, &fw.in_box, NULL);
    bad = pipeline_finish(&fw);
    bw.in_box = fw.out_box;
    bad |= pipeline_finish(&bw);
    bad |= !box_equal(bw.out_box, fw.in_box);
    if (redist_any_rank_failed(MPI_COMM_WORLD, bad)) {
        if (rank == 0) fprintf(stderr, "[boxes] a transpose does not start from the box the previous stage ended in\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    if (rank == 0 && config.verbose) {
        printf("[boxes] ok on all %d ranks: ", P);
        for (int i = 0; i < fw.n; i++) printf("%s%s", i ? " -> " : "", fw.st[i].name);
        printf(" | ");
        for (int i = 0; i < bw.n; i++) printf("%s%s", i ? " -> " : "", bw.st[i].name);
        printf("\n");
    }

    /* ---- buffers: input, output, backward result, two work buffers; each in `sets` sets */
    const long n_in = box_count(fw.in_box), n_out = box_count(fw.out_box);
    const long n_work = fw.max_elems > bw.max_elems ? fw.max_elems : bw.max_elems;
    elem_t **in = buffer_sets(sets, n_in), **out = buffer_sets(sets, n_out), **back = buffer_sets(sets, n_in);
    elem_t **w1 = buffer_sets(sets, n_work), **w2 = buffer_sets(sets, n_work);
    if (shm) {   /* root_in is pre[0], root_out post[npost - 1] */
        use_shm_window(in, sets, pre[0], 1, n_in);
        use_shm_window(out, sets, post[npost - 1], 0, n_out);
        use_shm_window(back, sets, rpre[0], 0, n_in);
    }
    const double total = (double)dims[0] * dims[1] * dims[2], tol = 1e-9 * total;
    double sec[MAX_STAGES], ph[3];

    /* ---- error against a P = 1 run: pseudo-random input, each direction separately */
    double ref_err[2][2] = {{-1, -1}, {-1, -1}};   /* [fwd, bwd][max, l2] */
    if (ref_dir) {
        char path[2][1024];
        for (int k = 0; k < 2; k++)
            snprintf(path[k], sizeof path[k], "%s/ref_%s_%ldx%ldx%ld_%s.bin", ref_dir, decomp, dims[0], dims[1],
                     dims[2], k ? "bwd" : "fwd");
        /* Each direction from its own noise: the forward result is written or compared first, then out[0]
         * (the backward input, as in the timing; with shm it must be in root_out's window) gets the noise. */
        int err = 0;
        fill(dims, fw.in_box, in[0], noise, 1.0);
        pipeline_run(&fw, (elem_t *[NBUF]){in[0], out[0], w1[0], w2[0]}, sec, ph);
        if (write_ref) err |= ref_write(path[0], dims, fw.out_box, out[0]);
        else ref_compare(path[0], dims, fw.out_box, out[0], ref_err[0]);
        fill(dims, bw.in_box, out[0], noise, 1.0);
        pipeline_run(&bw, (elem_t *[NBUF]){out[0], back[0], w1[0], w2[0]}, sec, ph);
        if (write_ref) err |= ref_write(path[1], dims, bw.out_box, back[0]);
        else ref_compare(path[1], dims, bw.out_box, back[0], ref_err[1]);
        if (write_ref) {
            if (err) {
                if (rank == 0) fprintf(stderr, "cannot write the reference to %s\n", ref_dir);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            ref_err[0][0] = ref_err[0][1] = ref_err[1][0] = ref_err[1][1] = 0;
            if (rank == 0) printf("[ref] wrote %s and %s\n", path[0], path[1]);
        } else {
            if (rank == 0)
                printf("[ref] error against P = 1: forward max %.2e l2 %.2e, backward max %.2e l2 %.2e%s\n",
                       ref_err[0][0], ref_err[0][1], ref_err[1][0], ref_err[1][1],
                       ref_err[0][0] < 0 ? " (no reference found)" : "");
        }
    }

    /* ---- plane-wave check, before anything is timed */
    for (int s = 0; s < sets; s++) fill(dims, fw.in_box, in[s], wave, 1.0);
    memset(out[0], 0, (size_t)n_out * sizeof(elem_t));
    memset(back[0], 0, (size_t)n_in * sizeof(elem_t));
    pipeline_run(&fw, (elem_t *[NBUF]){in[0], out[0], w1[0], w2[0]}, sec, ph);
    double errs[2] = {wave_fwd_error(dims, fw.out_box, out[0]), 0}, wave_err[2];
    pipeline_run(&bw, (elem_t *[NBUF]){out[0], back[0], w1[0], w2[0]}, sec, ph);
    errs[1] = wave_back_error(dims, bw.out_box, back[0]);
    MPI_Allreduce(errs, wave_err, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const int correct = wave_err[0] < tol && wave_err[1] < tol;
    if (rank == 0 && (config.verbose || !correct))
        printf("[check] %s %s %s %dx%d: forward error %.2e, round trip %.2e (limit %.2e): %s\n", decomp, method,
               io, pgrid[0], pgrid[1], wave_err[0], wave_err[1], tol, correct ? "ok" : "WRONG");

    /* ---- timing: forward and backward separately, each from a barrier */
    if (!ref_only) {
        double *tt[2][4], *st[2][MAX_STAGES];
        for (int d = 0; d < 2; d++) {
            for (int k = 0; k < 4; k++) tt[d][k] = calloc((size_t)iters, sizeof(double));
            for (int k = 0; k < MAX_STAGES; k++) st[d][k] = calloc((size_t)iters, sizeof(double));
        }
        for (int it = correct ? -config.warmup : iters; it < iters; it++) {
            const int s = buffer_rotation_index(it, sets);
            for (int d = 0; d < 2; d++) {
                const pipeline *p = d ? &bw : &fw;
                elem_t *bufs[NBUF] = {d ? out[s] : in[s], d ? back[s] : out[s], w1[s], w2[s]};
                MPI_Barrier(MPI_COMM_WORLD);
                const double t0 = MPI_Wtime();
                pipeline_run(p, bufs, sec, ph);
                const double t1 = MPI_Wtime();
                if (it >= 0) {
                    for (int k = 0; k < 3; k++) tt[d][k][it] = 1e6 * ph[k];
                    tt[d][3][it] = 1e6 * (t1 - t0);
                    for (int k = 0; k < p->n; k++) st[d][k][it] = 1e6 * sec[k];
                }
            }
        }

        /* ---- output */
        const int nodes = count_nodes(MPI_COMM_WORLD);
        char method_name[64], from[48], to[48];
        /* ours-<method>[-<io>][-io_<io-method>], e.g. ours-alltoallv, ours-p2p-root-slab-io_alltoallw */
        const int own_io_method = io_mode != IO_NATIVE && strcmp(io_method, method);
        snprintf(method_name, sizeof method_name, "ours-%s%s%s%s%s", method, io_mode == IO_NATIVE ? "" : "-",
                 io_mode == IO_NATIVE ? "" : io, own_io_method ? "-io_" : "", own_io_method ? io_method : "");
        if (io_mode == IO_ROOT || io_mode == IO_ROOT_SLAB) {
            snprintf(from, sizeof from, "root");
            snprintf(to, sizeof to, "root");
        } else if (block) {
            snprintf(from, sizeof from, "block-%dx%dx%d", grid[0], grid[1], grid[2]);
            snprintf(to, sizeof to, "%s", from);
        } else if (pencil) {
            snprintf(from, sizeof from, "xpencil-%dx%d", pgrid[0], pgrid[1]);
            snprintf(to, sizeof to, "zpencil-%dx%d", pgrid[0], pgrid[1]);
        } else {
            snprintf(from, sizeof from, "zslab-%d", P);
            snprintf(to, sizeof to, "yslab-%d", P);
        }
        for (int d = 0; d < 2; d++) {
            const pipeline *p = d ? &bw : &fw;
            char case_name[32];
            snprintf(case_name, sizeof case_name, "fft_%s_%s", decomp, d ? "bwd" : "fwd");
            long mine[2], most[2];
            mine[0] = pipeline_remote_bytes(p, &mine[1]);
            MPI_Reduce(mine, most, 2, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
            double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
            const double *times[4] = {tt[d][0], tt[d][1], tt[d][2], tt[d][3]};
            finalize_timing(&config, case_name, method_name, P, config.N, times, MPI_COMM_WORLD, med, lo, hi);
            double stage_med[MAX_STAGES] = {0};
            for (int k = 0; k < p->n; k++) {
                double *slowest = malloc((size_t)iters * sizeof(double)), l, h;
                MPI_Reduce(st[d][k], slowest, iters, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                if (rank == 0) median_ci(slowest, iters, &stage_med[k], &l, &h);
                free(slowest);
            }
            if (rank != 0) continue;
            emit_csv(&config, case_name, method_name, P, config.N, from, to, config.placement, nodes, med, lo, hi,
                     most[0], most[1], correct);
            FILE *f = correct && stages_file ? fopen(stages_file, "a") : NULL;
            if (!f) continue;
            if (fseek(f, 0, SEEK_END) == 0 && ftell(f) == 0) {
                fprintf(f, "id,case,method,P,Nx,Ny,Nz,pr,pc,block_grid,rot_k,iters,stages");
                for (int c = 0; c < NCOLS; c++) fprintf(f, ",%s_us", col_names[c]);
                fprintf(f, ",total_us,wave_err,p1_err_max,p1_err_l2,host,job\n");
            }
            char names[128] = "", cols[NCOLS][24];
            for (int c = 0; c < NCOLS; c++) cols[c][0] = 0;
            for (int k = 0; k < p->n; k++) {
                snprintf(names + strlen(names), sizeof names - strlen(names), "%s%s", k ? ";" : "", p->st[k].name);
                snprintf(cols[p->st[k].col], sizeof cols[0], "%.1f", stage_med[k]);
            }
            char host[MPI_MAX_PROCESSOR_NAME + 1] = "";
            int hl;
            MPI_Get_processor_name(host, &hl);
            host[strcspn(host, ".")] = 0;
            const char *job = getenv("SLURM_JOB_ID");
            fprintf(f, "%s,%s,%s,%d,%ld,%ld,%ld,%d,%d,", config.id && config.id[0] ? config.id : "?", case_name,
                    method_name, P, dims[0], dims[1], dims[2], pgrid[0], pgrid[1]);
            if (block) fprintf(f, "%dx%dx%d", grid[0], grid[1], grid[2]);
            fprintf(f, ",%d,%d,%s", sets, iters, names);
            for (int c = 0; c < NCOLS; c++) fprintf(f, ",%s", cols[c]);
            fprintf(f, ",%.1f,%.3e,%.3e,%.3e,%s,%s\n", med[3], wave_err[d], ref_err[d][0], ref_err[d][1], host,
                    job ? job : "");
            fclose(f);
        }
        for (int d = 0; d < 2; d++) {
            for (int k = 0; k < 4; k++) free(tt[d][k]);
            for (int k = 0; k < MAX_STAGES; k++) free(st[d][k]);
        }
    }

    /* ---- cleanup: plans that borrow a communicator first */
    pipeline_free(&fw);
    pipeline_free(&bw);
    for (int s = 0; shm && rank == 0 && s < sets; s++) in[s] = out[s] = back[s] = NULL;   /* the windows' */
    for (int k = 0; k < npost; k++)
        if (post[k]->method == METHOD_SHM) shm_plan_unshare(rpost[k]);
    free_sets(in, sets);
    free_sets(out, sets);
    free_sets(back, sets);
    free_sets(w1, sets);
    free_sets(w2, sets);
    while (nplans > 0) redistribution_plan_destroy(plans[--nplans]);   /* borrowers first */
    MPI_Finalize();
    return correct ? 0 : 2;
}
