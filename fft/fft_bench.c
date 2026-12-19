/* Shared part of the library FFT drivers: see fft_bench.h. */
#include "fft_bench.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The plane wave and the wave vector. */
static void fft_wave_k(const long N[3], long k[3]) {
    k[0] = 1 % N[0];
    k[1] = 2 % N[1];
    k[2] = 3 % N[2];
}

static fft_cplx fft_wave(const long N[3], const long k[3], const long g[3]) {
    double ph = 0;
    for (int a = 0; a < 3; a++) ph += (double)((k[a] * g[a]) % N[a]) / (double)N[a];
    return cexp(2.0 * 3.14159265358979323846 * I * ph);
}

/* Runs the check and the timing, writes two CSV rows. Returns 0 if the check passed. */
int fft_bench_run(struct RunConfig *c, const fft_driver *d, MPI_Comm comm) {
    int rank, P;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    const long N[3] = {c->Nx, c->Ny, c->Nz};
    const double total = (double)N[0] * N[1] * N[2];
    long kv[3];
    fft_wave_k(N, kv);
    const long nin = fft_box_size(&d->in), nout = fft_box_size(&d->out);
    const int K = c->rot_k;

    /* K input and output sets, one buffer for the backward result */
    fft_cplx **in = (fft_cplx **)malloc((size_t)K * sizeof *in);
    fft_cplx **out = (fft_cplx **)malloc((size_t)K * sizeof *out);
    fft_cplx *back = (fft_cplx *)malloc((d->in_alloc ? d->in_alloc : 1) * sizeof(fft_cplx));
    int oom = !in || !out || !back;
    for (int s = 0; !oom && s < K; s++) {
        in[s] = (fft_cplx *)malloc((d->in_alloc ? d->in_alloc : 1) * sizeof(fft_cplx));
        out[s] = (fft_cplx *)malloc((d->out_alloc ? d->out_alloc : 1) * sizeof(fft_cplx));
        oom = !in[s] || !out[s];
    }
    int oom_any;
    MPI_Allreduce(&oom, &oom_any, 1, MPI_INT, MPI_MAX, comm);
    if (oom_any) {
        if (rank == 0)
            fprintf(stderr, "out of memory for %d buffer sets of %ld + %ld elements per rank (reduce --rot-k)\n",
                    K, nin, nout);
        MPI_Abort(comm, 2);
    }
    for (int s = 0; s < K; s++) {
        for (long i = 0; i < nin; i++) {
            long g[3];
            fft_box_coords(&d->in, i, g);
            in[s][i] = fft_wave(N, kv, g);
        }
        for (size_t i = 0; i < d->out_alloc; i++) out[s][i] = 0;   /* touch the pages */
    }
    for (size_t i = 0; i < d->in_alloc; i++) back[i] = 0;

    /* ---- check: forward result, round trip, and whether the library overwrote its input ---- */
    const double tol = 1e-9 * total;
    double err_fwd = 0, err_in = 0, err_back = 0;
    d->forward(d->ctx, in[0], out[0]);
    for (long i = 0; i < nout; i++) {
        long g[3];
        fft_box_coords(&d->out, i, g);
        int peak = g[0] == kv[0] && g[1] == kv[1] && g[2] == kv[2];
        err_fwd = fmax(err_fwd, cabs(out[0][i] - (peak ? total : 0)));
    }
    for (long i = 0; i < nin; i++) {
        long g[3];
        fft_box_coords(&d->in, i, g);
        err_in = fmax(err_in, cabs(in[0][i] - fft_wave(N, kv, g)));
    }
    d->backward(d->ctx, out[0], back);
    for (long i = 0; i < nin; i++) {   /* against the original wave, not the (maybe overwritten) input */
        long g[3];
        fft_box_coords(&d->in, i, g);
        err_back = fmax(err_back, cabs(back[i] - total * fft_wave(N, kv, g)));
    }
    double errs[3] = {err_fwd, err_in, err_back}, maxerr[3];
    MPI_Allreduce(errs, maxerr, 3, MPI_DOUBLE, MPI_MAX, comm);
    const bool correct = maxerr[0] < tol && maxerr[2] < tol;
    /* Some libraries (MKL's Cluster FFT) use the input as scratch space. Then each set's input is
     * restored right after its run, outside the timing; by the time the set is used again, the other
     * sets have pushed it out of the cache, so it is as cold as for the other libraries. */
    const bool restore = maxerr[1] != 0;
    fft_cplx *orig = NULL;
    if (restore) {
        orig = (fft_cplx *)malloc((nin ? nin : 1) * sizeof(fft_cplx));
        for (long i = 0; i < nin; i++) {
            long g[3];
            fft_box_coords(&d->in, i, g);
            orig[i] = fft_wave(N, kv, g);
        }
        memcpy(in[0], orig, (size_t)nin * sizeof(fft_cplx));
    }
    if (rank == 0 && (c->verbose || !correct))
        printf("[check] %s: forward error %.2e, round-trip error %.2e (limit %.2e), input %s: %s\n",
               d->method, maxerr[0], maxerr[2], tol,
               restore ? "overwritten by the library (restored after each run, untimed)" : "unchanged",
               correct ? "ok" : "WRONG");

    /* ---- timing ---- */
    const int iters = c->iterations;
    double *zero = (double *)calloc((size_t)iters, sizeof(double));
    double *tf = (double *)malloc((size_t)iters * sizeof(double));
    double *tb = (double *)malloc((size_t)iters * sizeof(double));
    if (correct) {
        for (int it = -c->warmup; it < iters; it++) {
            int s = buffer_rotation_index(it, K);
            MPI_Barrier(comm);
            double t0 = MPI_Wtime();
            d->forward(d->ctx, in[s], out[s]);
            double t1 = MPI_Wtime();
            MPI_Barrier(comm);
            double t2 = MPI_Wtime();
            d->backward(d->ctx, out[s], back);
            double t3 = MPI_Wtime();
            if (restore) memcpy(in[s], orig, (size_t)nin * sizeof(fft_cplx));
            if (it >= 0) {
                tf[it] = (t1 - t0) * 1e6;
                tb[it] = (t3 - t2) * 1e6;
            }
        }
    } else {
        for (int it = 0; it < iters; it++) tf[it] = tb[it] = 0;
    }

    /* ---- CSV: one row per direction ---- */
    char case_name[64];
    const char *dir[2] = {"fwd", "bwd"};
    double *times[2] = {tf, tb};
    for (int k = 0; k < 2; k++) {
        const double *t[4] = {zero, zero, zero, times[k]};
        double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
        snprintf(case_name, sizeof case_name, "fft_%s_%s", d->decomp, dir[k]);
        finalize_timing(c, case_name, d->method, P, c->N, t, comm, med, lo, hi);
        if (rank == 0)
            emit_csv(c, case_name, d->method, P, c->N, d->in_grid, d->out_grid, c->placement,
                     count_nodes(comm), med, lo, hi, -1, -1, correct);
        else
            count_nodes(comm);   /* collective */
    }

    for (int s = 0; s < K; s++) {
        free(in[s]);
        free(out[s]);
    }
    free(in);
    free(out);
    free(back);
    free(orig);
    free(zero);
    free(tf);
    free(tb);
    return correct ? 0 : 1;
}

/* Options shared by all drivers, on top of common.h's (-N, --Nx/--Ny/--Nz, --pr/--pc, --iters, ...). */
void fft_bench_config(struct RunConfig *c, int argc, char **argv, int P) {
    /* N = cube root of the number of elements, also when the shape is given with --Nx/--Ny/--Nz
     * (otherwise the CSV's N column, the only size in the raw CSV, keeps common.h's default).
     * The shapes 2048x256x256 and 1024x1024x128 have as many elements as 512^3: N = 512, and they
     * get the same number of buffer sets */
    c->N = lround(cbrt((double)c->Nx * c->Ny * c->Nz));
    int user_k = 0;
    for (int i = 1; i < argc; i++) user_k |= !strcmp(argv[i], "--rot-k");
    if (!user_k) c->rot_k = buffer_rotation_k(c->N, 16);
    if (c->pr <= 0 && c->pc <= 0) {   /* default grid: as square as possible, pr <= pc */
        int pr = (int)sqrt((double)P);
        while (P % pr) pr--;
        c->pr = pr;
        c->pc = P / pr;
    } else if (c->pr <= 0) {
        c->pr = P / c->pc;
    } else if (c->pc <= 0) {
        c->pc = P / c->pr;
    }
}
