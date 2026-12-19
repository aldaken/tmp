/* Shared part of the library FFT drivers (T4, run in T11): input, correctness check, timing and CSV.
 *
 * A driver (heffte_fft.cpp, decomp_fft.c, cdft_fft.c) sets up its library, describes this rank's input
 * and output boxes and two functions (forward, backward) in an fft_driver, and calls fft_bench_run.
 * Everything that must be identical between the libraries happens here:
 *   - input: a plane wave exp(2 pi i (kx x/Nx + ky y/Ny + kz z/Nz)), whose forward FFT is Nx*Ny*Nz at
 *     (kx, ky, kz) and 0 elsewhere, so the check needs no reference run;
 *   - check before timing: forward result and backward(forward(in)) = Nx*Ny*Nz*in; a wrong run is
 *     reported as correct=NO and not timed (the program exits with an error). A library that overwrites
 *     its input (MKL's Cluster FFT does) gets each input set restored after its run, outside the timing;
 *   - timing as in common.h: warm-up, then groups of timed runs with buffer rotation (each run uses its
 *     own input/output set, so large data does not come from the cache), forward and backward timed
 *     separately, each from a barrier; the per-run time is the maximum over the ranks;
 *   - CSV: common.h's format, one row for the forward and one for the backward FFT
 *     (case fft_<decomposition>_fwd / _bwd). The libraries do not expose their stages, so pack,
 *     exchange and unpack are 0 and only total_us is measured. max_bytes/msgs are -1 (not known).
 */
#ifndef FFT_BENCH_H
#define FFT_BENCH_H

#include "../common.h"

#ifdef __cplusplus
#include <complex>
typedef std::complex<double> fft_cplx;   /* same memory layout as C's double _Complex and Fortran complex(8) */
extern "C" {
#else
#include <complex.h>
typedef double _Complex fft_cplx;
#endif

/* One rank's part of the global Nx x Ny x Nz array. Axis 0 = x, 1 = y, 2 = z.
 * order[0] is the axis that varies fastest in memory, order[2] the slowest. */
typedef struct {
    long lo[3], n[3];
    int order[3];
} fft_box;

typedef struct {
    const char *method;     /* CSV method, e.g. heffte-alltoallv-pencils */
    const char *decomp;     /* slab or pencil: CSV case fft_<decomp>_fwd / _bwd */
    const char *in_grid;    /* CSV from_grid / to_grid, e.g. xpencil-2x4, zpencil-2x4 */
    const char *out_grid;
    fft_box in, out;
    size_t in_alloc, out_alloc;   /* elements to allocate per buffer (>= box size if the library needs more) */
    void (*forward)(void *ctx, fft_cplx *in, fft_cplx *out);    /* unscaled, exp(-i ...) */
    void (*backward)(void *ctx, fft_cplx *out, fft_cplx *back); /* unscaled, exp(+i ...) */
    void *ctx;
} fft_driver;

static inline long fft_box_size(const fft_box *b) { return b->n[0] * b->n[1] * b->n[2]; }

/* Global coordinates of local element i. */
static inline void fft_box_coords(const fft_box *b, long i, long g[3]) {
    for (int d = 0; d < 3; d++) {
        int a = b->order[d];
        g[a] = b->lo[a] + i % b->n[a];
        i /= b->n[a];
    }
}

/* A box that covers the whole of axes `full` and splits the other two axes over a grid
 * pr x pc: the first split axis (in x, y, z order) over pr, the second over pc.
 * Rank r has grid position (r / pc, r % pc). Parts differ by at most one in size.
 * Memory order: x fastest, then y, then z. */
static inline fft_box fft_pencil_box(const long N[3], int full, int pr, int pc, int rank) {
    fft_box b = {{0, 0, 0}, {N[0], N[1], N[2]}, {0, 1, 2}};
    int split[2], k = 0;
    for (int a = 0; a < 3; a++)
        if (a != full) split[k++] = a;
    int parts[2] = {pr, pc}, pos[2] = {rank / pc, rank % pc};
    for (int s = 0; s < 2; s++) {
        long len = N[split[s]], q = len / parts[s], r = len % parts[s];
        b.lo[split[s]] = pos[s] * q + (pos[s] < r ? pos[s] : r);
        b.n[split[s]] = q + (pos[s] < r ? 1 : 0);
    }
    return b;
}

/* Runs the check and the timing and writes two CSV rows (fft_bench.c). Returns 0 if the check passed. */
int fft_bench_run(struct RunConfig *c, const fft_driver *d, MPI_Comm comm);

/* Options on top of common.h's: buffer rotation by total size, default grid pr x pc (fft_bench.c). */
void fft_bench_config(struct RunConfig *c, int argc, char **argv, int P);

#ifdef __cplusplus
}
#endif
#endif
