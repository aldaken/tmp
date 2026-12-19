/* 3D complex FFT with 2DECOMP&FFT (MKL backend), timed by fft_bench (T4 driver, run in T11).
 *
 *   mpirun -np P fft/decomp_fft --decomp pencil|slab -N n [--Nx --Ny --Nz] [--pr p_row --pc p_col]
 *          [common.h options]
 *
 * pencil: x-pencils in, z-pencils out on p_row x p_col; slab: p_row = 1 (z-slabs in, y-slabs out).
 * 2DECOMP splits y and z over p_row and p_col in the x-pencil, x and y in the z-pencil. */
#include "fft_bench.h"

#include <stdio.h>
#include <string.h>

void d2d_fft_init(long nx, long ny, long nz, int *prow, int *pcol);
void d2d_fft_boxes(long in_lo[3], long in_n[3], long out_lo[3], long out_n[3]);
void d2d_fft_forward(fft_cplx *in, fft_cplx *out);
void d2d_fft_backward(fft_cplx *out, fft_cplx *back);
void d2d_fft_finalize(void);

static void forward(void *ctx, fft_cplx *in, fft_cplx *out) { (void)ctx; d2d_fft_forward(in, out); }
static void backward(void *ctx, fft_cplx *out, fft_cplx *back) { (void)ctx; d2d_fft_backward(out, back); }

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig c = parse_input(argc, argv);
    if (c.help) {
        if (rank == 0) printf("see the comment at the top of fft/decomp_fft.c and fft/README.md\n");
        MPI_Finalize();
        return 0;
    }
    const char *decomp = "pencil";
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--decomp")) decomp = argv[i + 1];
    int slab = !strcmp(decomp, "slab");
    if (slab) c.pr = 1, c.pc = P;
    fft_bench_config(&c, argc, argv, P);
    if (c.pr * c.pc != P || (!slab && strcmp(decomp, "pencil"))) {
        if (rank == 0) fprintf(stderr, "need --decomp slab|pencil and pr x pc = P (got %d x %d, P = %d)\n",
                               c.pr, c.pc, P);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    d2d_fft_init(c.Nx, c.Ny, c.Nz, &c.pr, &c.pc);
    fft_driver d = {0};
    d2d_fft_boxes(d.in.lo, d.in.n, d.out.lo, d.out.n);
    for (int a = 0; a < 3; a++) d.in.order[a] = d.out.order[a] = a;   /* Fortran arrays: x fastest */
    char ing[32], outg[32];
    snprintf(ing, sizeof ing, slab ? "zslab-%d" : "xpencil-%dx%d", slab ? P : c.pr, c.pc);
    snprintf(outg, sizeof outg, slab ? "yslab-%d" : "zpencil-%dx%d", slab ? P : c.pr, c.pc);
    d.method = "2decomp";
    d.decomp = decomp;
    d.in_grid = ing;
    d.out_grid = outg;
    d.in_alloc = (size_t)fft_box_size(&d.in);
    d.out_alloc = (size_t)fft_box_size(&d.out);
    d.forward = forward;
    d.backward = backward;
    int status = fft_bench_run(&c, &d, MPI_COMM_WORLD);
    d2d_fft_finalize();
    MPI_Finalize();
    return status;
}
