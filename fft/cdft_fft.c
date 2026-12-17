/* 3D complex FFT with oneMKL's Cluster FFT, timed by fft_bench (T4 driver, run in T11).
 *
 *   mpirun -np P fft/cdft_fft -N n [--Nx --Ny --Nz] [--transpose 1|0] [common.h options]
 *
 * Slab decomposition only: z-slabs in. --transpose 1 (default) lets MKL return the result transposed,
 * in y-slabs, as T9's slab FFT does (one global transpose); --transpose 0 makes MKL return z-slabs,
 * which costs a second transpose. */
#include "fft_bench.h"

#include <mkl_cdft.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void forward(void *ctx, fft_cplx *in, fft_cplx *out) {
    DftiComputeForwardDM(*(DFTI_DESCRIPTOR_DM_HANDLE *)ctx, in, out);
}
static void backward(void *ctx, fft_cplx *out, fft_cplx *back) {
    DftiComputeBackwardDM(*(DFTI_DESCRIPTOR_DM_HANDLE *)ctx, out, back);
}

static void check(MKL_LONG st, const char *what) {
    if (st) {
        fprintf(stderr, "MKL Cluster FFT: %s failed: %s\n", what, DftiErrorMessage(st));
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig c = parse_input(argc, argv);
    if (c.help) {
        if (rank == 0) printf("see the comment at the top of fft/cdft_fft.c and fft/README.md\n");
        MPI_Finalize();
        return 0;
    }
    int transpose = 1;
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--transpose")) transpose = atoi(argv[i + 1]) != 0;
    c.pr = 1;
    c.pc = P;
    fft_bench_config(&c, argc, argv, P);

    /* C order {Nz, Ny, Nx}: x fastest, MKL distributes the first dimension (z) */
    MKL_LONG len[3] = {c.Nz, c.Ny, c.Nx};
    DFTI_DESCRIPTOR_DM_HANDLE h;
    check(DftiCreateDescriptorDM(MPI_COMM_WORLD, &h, DFTI_DOUBLE, DFTI_COMPLEX, 3, len), "create");
    check(DftiSetValueDM(h, DFTI_PLACEMENT, DFTI_NOT_INPLACE), "placement");
    if (transpose) check(DftiSetValueDM(h, DFTI_TRANSPOSE, DFTI_ALLOW), "transpose");
    check(DftiCommitDescriptorDM(h), "commit");
    /* Without a workspace of its own, MKL uses the input array as scratch space (seen with P > 1). */
    MKL_LONG wsize;
    check(DftiGetValueDM(h, CDFT_LOCAL_SIZE, &wsize), "local size");
    fft_cplx *work = malloc((size_t)wsize * sizeof *work);
    check(DftiSetValueDM(h, CDFT_WORKSPACE, work), "workspace");

    MKL_LONG size, nz, z0, ny_out = 0, y0_out = 0;
    check(DftiGetValueDM(h, CDFT_LOCAL_SIZE, &size), "local size");
    check(DftiGetValueDM(h, CDFT_LOCAL_NX, &nz), "local nx");
    check(DftiGetValueDM(h, CDFT_LOCAL_X_START, &z0), "local x start");
    if (transpose) {
        check(DftiGetValueDM(h, CDFT_LOCAL_OUT_NX, &ny_out), "local out nx");
        check(DftiGetValueDM(h, CDFT_LOCAL_OUT_X_START, &y0_out), "local out x start");
    }

    fft_driver d = {0};
    /* input: z-slab, memory order x, y, z */
    d.in = (fft_box){{0, 0, z0}, {c.Nx, c.Ny, nz}, {0, 1, 2}};
    /* output: transposed = y-slab stored as [y][x][z], i.e. z fastest, then x, then y (found by test:
     * MKL moves the distributed dimension to the end), otherwise the same z-slab as the input */
    d.out = transpose ? (fft_box){{0, y0_out, 0}, {c.Nx, ny_out, c.Nz}, {2, 0, 1}} : d.in;
    char ing[32], outg[32];
    snprintf(ing, sizeof ing, "zslab-%d", P);
    snprintf(outg, sizeof outg, "%s-%d", transpose ? "yslab" : "zslab", P);
    d.method = transpose ? "mkl-cdft" : "mkl-cdft-notranspose";
    d.decomp = "slab";
    d.in_grid = ing;
    d.out_grid = outg;
    d.in_alloc = d.out_alloc = (size_t)size;   /* MKL may need more than the box (CDFT_LOCAL_SIZE) */
    d.forward = forward;
    d.backward = backward;
    d.ctx = &h;
    int status = fft_bench_run(&c, &d, MPI_COMM_WORLD);
    DftiFreeDescriptorDM(&h);
    free(work);
    MPI_Finalize();
    return status;
}
