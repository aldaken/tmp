// tools/install.sh check: a 3D complex FFT with heFFTe's MKL backend, forward and back.
// The result must equal the input up to rounding.
#include <heffte.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int me, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    const int n = 32;
    double maxerr;
    {   // heFFTe objects must be destroyed before MPI_Finalize
        heffte::box3d<> all({0, 0, 0}, {n - 1, n - 1, n - 1});
        auto boxes = heffte::split_world(all, heffte::proc_setup_min_surface(all, nprocs));
        heffte::fft3d<heffte::backend::mkl> fft(boxes[me], boxes[me], MPI_COMM_WORLD);

        std::vector<std::complex<double>> in(fft.size_inbox()), out(fft.size_outbox()), back(fft.size_inbox());
        for (size_t i = 0; i < in.size(); i++) in[i] = {std::sin(0.1 * i + me), std::cos(0.3 * i)};
        fft.forward(in.data(), out.data());
        fft.backward(out.data(), back.data(), heffte::scale::full);

        double err = 0;
        for (size_t i = 0; i < in.size(); i++) err = std::fmax(err, std::abs(back[i] - in[i]));
        MPI_Allreduce(&err, &maxerr, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
    const bool ok = maxerr < 1e-12;
    if (me == 0) std::printf("heFFTe %d.%d.%d, MKL backend, %d^3 FFT on %d ranks: max error %.1e %s\n",
                             Heffte_VERSION_MAJOR, Heffte_VERSION_MINOR, Heffte_VERSION_PATCH,
                             n, nprocs, maxerr, ok ? "ok" : "WRONG");
    MPI_Finalize();
    return !ok;
}
