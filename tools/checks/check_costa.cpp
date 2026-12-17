// tools/install.sh check: COSTA redistributes an n x n matrix from row blocks (rank r owns rows of block r)
// to column blocks (rank r owns columns of block r). Every element must arrive at its global position.
#include <costa/grid2grid/transform.hpp>
#include <costa/layout.hpp>

#include <complex>
#include <cstdio>
#include <vector>

#include <mpi.h>

using cd = std::complex<double>;
static cd val(int i, int j) { return {double(i), double(100 * j)}; }

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int me, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    const int b = 5, n = b * P;   // block size b, so every rank owns one block in both layouts
    std::vector<int> split(P + 1), whole = {0, n}, owners(P);
    for (int r = 0; r <= P; r++) split[r] = r * b;
    for (int r = 0; r < P; r++) owners[r] = r;

    // source: P x 1 blocks, rank me owns rows [me*b, me*b+b), all columns; row-major, ld = n
    std::vector<cd> rows((size_t)b * n), cols((size_t)n * b);
    for (int i = 0; i < b; i++)
        for (int j = 0; j < n; j++) rows[(size_t)i * n + j] = val(me * b + i, j);
    costa::block_t src_blk{rows.data(), n, me, 0};
    auto src = costa::custom_layout<cd>(P, 1, split.data(), whole.data(), owners.data(), 1, &src_blk, 'R');

    // destination: 1 x P blocks, rank me owns columns [me*b, me*b+b), all rows; row-major, ld = b
    costa::block_t dst_blk{cols.data(), b, 0, me};
    auto dst = costa::custom_layout<cd>(1, P, whole.data(), split.data(), owners.data(), 1, &dst_blk, 'R');

    costa::transform<cd>(src, dst, MPI_COMM_WORLD);

    int nbad = 0, nbad_all;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < b; j++) nbad += cols[(size_t)i * b + j] != val(i, me * b + j);
    MPI_Allreduce(&nbad, &nbad_all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0) std::printf("COSTA transform, %d x %d rows -> columns on %d ranks: %s\n",
                             n, n, P, nbad_all ? "WRONG" : "ok");
    MPI_Finalize();
    return nbad_all != 0;
}
