/* 3D complex FFT with oneMKL on one rank: the single-rank baseline (T5), timed by fft_bench.
 *
 *   mpirun -np 1 fft/mkl_fft -N n [--Nx --Ny --Nz] [--threads T] [common.h options]
 *
 * The whole array is on the one rank (no decomposition, no communication). --threads T (default 1)
 * sets MKL's OpenMP threads. With T > 1 the rank must be bound to T cores, not to one:
 * jobs/run_list.sbatch does that for runs with --threads (--map-by slot:PE=T, OMP_PLACES=cores).
 * Same input, check, timing protocol and CSV as the library drivers; case fft_serial_fwd / _bwd,
 * method mkl-<T>t. */
#include "fft_bench.h"

#include <mkl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void forward(void *ctx, fft_cplx *in, fft_cplx *out) {
    DftiComputeForward(*(DFTI_DESCRIPTOR_HANDLE *)ctx, in, out);
}
static void backward(void *ctx, fft_cplx *out, fft_cplx *back) {
    DftiComputeBackward(*(DFTI_DESCRIPTOR_HANDLE *)ctx, out, back);
}

static void check(MKL_LONG st, const char *what) {
    if (st && !DftiErrorClass(st, DFTI_NO_ERROR)) {
        fprintf(stderr, "oneMKL FFT: %s failed: %s\n", what, DftiErrorMessage(st));
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int P;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig c = parse_input(argc, argv);
    if (c.help) {
        printf("see the comment at the top of fft/mkl_fft.c and fft/README.md\n");
        MPI_Finalize();
        return 0;
    }
    if (P != 1) {
        fprintf(stderr, "fft/mkl_fft runs on one rank (got %d): use --threads for more cores\n", P);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    int threads = 1;
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], "--threads")) threads = atoi(argv[i + 1]);
    if (threads < 1) threads = 1;
    mkl_set_num_threads(threads);   /* overrides MKL_NUM_THREADS=1 from tools/env.sh */
    c.pr = c.pc = 1;
    fft_bench_config(&c, argc, argv, P);

    /* C order {Nz, Ny, Nx}: x fastest, as fft_box order {0, 1, 2} */
    MKL_LONG len[3] = {c.Nz, c.Ny, c.Nx};
    DFTI_DESCRIPTOR_HANDLE h;
    check(DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 3, len), "create");
    check(DftiSetValue(h, DFTI_PLACEMENT, DFTI_NOT_INPLACE), "placement");
    check(DftiCommitDescriptor(h), "commit");

    char method[32];
    snprintf(method, sizeof method, "mkl-%dt", threads);
    fft_driver d = {0};
    d.in = d.out = (fft_box){{0, 0, 0}, {c.Nx, c.Ny, c.Nz}, {0, 1, 2}};
    d.method = method;
    d.decomp = "serial";
    d.in_grid = d.out_grid = "whole-1";
    d.in_alloc = d.out_alloc = (size_t)c.Nx * c.Ny * c.Nz;
    d.forward = forward;
    d.backward = backward;
    d.ctx = &h;
    if (c.verbose) printf("[mkl_fft] %d MKL threads (mkl_get_max_threads)\n", mkl_get_max_threads());
    int status = fft_bench_run(&c, &d, MPI_COMM_WORLD);
    DftiFreeDescriptor(&h);
    MPI_Finalize();
    return status;
}
