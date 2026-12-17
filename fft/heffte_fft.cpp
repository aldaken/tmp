// 3D complex FFT with heFFTe (MKL backend), timed by fft_bench (T4 driver, run in T11).
//
//   mpirun -np P fft/heffte_fft --decomp pencil|slab -N n [--Nx --Ny --Nz] [--pr r --pc c]
//          [--algo alltoall|alltoallv|p2p|p2p_plined] [--pencils 0|1] [--reorder 0|1] [common.h options]
//
// Layouts as in T9: pencil = x-pencils in, z-pencils out, both on the grid pr x pc;
// slab = z-slabs in, y-slabs out (P parts). Defaults are heFFTe's own (alltoallv, pencils, reorder).
#include <heffte.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "fft_bench.h"

using fft_t = heffte::fft3d<heffte::backend::mkl>;

static heffte::box3d<> to_heffte(const fft_box &b) {
    return heffte::box3d<>({(int)b.lo[0], (int)b.lo[1], (int)b.lo[2]},
                           {(int)(b.lo[0] + b.n[0] - 1), (int)(b.lo[1] + b.n[1] - 1), (int)(b.lo[2] + b.n[2] - 1)});
}

static void forward(void *ctx, fft_cplx *in, fft_cplx *out) { static_cast<fft_t *>(ctx)->forward(in, out); }
static void backward(void *ctx, fft_cplx *out, fft_cplx *back) {
    static_cast<fft_t *>(ctx)->backward(out, back, heffte::scale::none);
}

static const char *arg(int argc, char **argv, const char *name, const char *def) {
    for (int i = 1; i + 1 < argc; i++)
        if (!strcmp(argv[i], name)) return argv[i + 1];
    return def;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    RunConfig c = parse_input(argc, argv);
    if (c.help) {
        if (rank == 0) std::printf("see the comment at the top of fft/heffte_fft.cpp and fft/README.md\n");
        MPI_Finalize();
        return 0;
    }
    std::string decomp = arg(argc, argv, "--decomp", "pencil");
    std::string algo = arg(argc, argv, "--algo", "alltoallv");
    bool pencils = atoi(arg(argc, argv, "--pencils", "1")) != 0;
    bool reorder = atoi(arg(argc, argv, "--reorder", "1")) != 0;
    if (decomp == "slab") c.pr = 1, c.pc = P;
    fft_bench_config(&c, argc, argv, P);
    if (c.pr * c.pc != P || (decomp != "slab" && decomp != "pencil")) {
        if (rank == 0) std::fprintf(stderr, "need --decomp slab|pencil and pr x pc = P (got %d x %d, P = %d)\n",
                                    c.pr, c.pc, P);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    heffte::plan_options opts = heffte::default_options<heffte::backend::mkl>();
    if (algo == "alltoall") opts.algorithm = heffte::reshape_algorithm::alltoall;
    else if (algo == "alltoallv") opts.algorithm = heffte::reshape_algorithm::alltoallv;
    else if (algo == "p2p") opts.algorithm = heffte::reshape_algorithm::p2p;
    else if (algo == "p2p_plined") opts.algorithm = heffte::reshape_algorithm::p2p_plined;
    else {
        if (rank == 0) std::fprintf(stderr, "unknown --algo %s\n", algo.c_str());
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    opts.use_pencils = pencils;
    opts.use_reorder = reorder;

    const long N[3] = {c.Nx, c.Ny, c.Nz};
    // pencil: x-pencils (y over pr, z over pc) -> z-pencils (x over pr, y over pc)
    // slab:   the same with pr = 1: z-slabs (z over P) -> y-slabs (y over P)
    fft_box in = fft_pencil_box(N, 0, c.pr, c.pc, rank);
    fft_box out = fft_pencil_box(N, 2, c.pr, c.pc, rank);

    int status;
    {   // heFFTe objects must be destroyed before MPI_Finalize
        fft_t fft(to_heffte(in), to_heffte(out), MPI_COMM_WORLD, opts);
        char method[96], ing[32], outg[32];
        std::snprintf(method, sizeof method, "heffte-%s-%s-%s", algo.c_str(), pencils ? "pencils" : "slabs",
                      reorder ? "reorder" : "noreorder");
        std::snprintf(ing, sizeof ing, decomp == "slab" ? "zslab-%d" : "xpencil-%dx%d",
                      decomp == "slab" ? P : c.pr, c.pc);
        std::snprintf(outg, sizeof outg, decomp == "slab" ? "yslab-%d" : "zpencil-%dx%d",
                      decomp == "slab" ? P : c.pr, c.pc);
        fft_driver d{};
        d.method = method;
        d.decomp = decomp.c_str();
        d.in_grid = ing;
        d.out_grid = outg;
        d.in = in;
        d.out = out;
        d.in_alloc = fft.size_inbox();
        d.out_alloc = fft.size_outbox();
        d.forward = forward;
        d.backward = backward;
        d.ctx = &fft;
        status = fft_bench_run(&c, &d, MPI_COMM_WORLD);
    }
    MPI_Finalize();
    return status;
}
