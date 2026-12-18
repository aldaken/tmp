// costa_wrap.cpp - C-callable layer over COSTA (github.com/eth-cscs/COSTA) for redist_yz.c (method "costa").
//
// COSTA redistributes distributed matrices between arbitrary block layouts. The N x N x N tensor is viewed
// as an N x N^2 matrix: row = z, column = y*N + x. This keeps the benchmark's memory order (x fastest, then y,
// then z), so no data is copied to set it up. Every rank's box from redist_yz.c (the same boxes M1-M3 use)
// becomes a set of matrix blocks: one block per (z range, y value, x range), stored row-major with
// leading dimension nx*ny. COSTA's generic transform() does no rank relabeling, so the rank mapping is the
// same as for M1-M3.
//
// costa_setup builds both layouts once (timed as setup); costa_run performs one redistribution (timed).
#include <costa/layout.hpp>
#include <costa/grid2grid/transform.hpp>

#include <algorithm>
#include <complex>
#include <vector>

#include <mpi.h>

extern "C" {
typedef struct { long x0, x1, y0, y1, z0, z1; } costa_box_t;   // same layout as box_t in redist_yz.c
void *costa_setup(long N, int P, int rank, const costa_box_t *src, const costa_box_t *dst,
                  void *in, void *out, MPI_Comm comm);
void costa_run(void *plan);
void costa_free(void *plan);
}

using cd = std::complex<double>;

namespace {

costa::grid_layout<cd> make_layout(long N, int P, int rank, const costa_box_t *boxes, void *data) {
    // global block grid: row splits at all z bounds, column splits at y*N + (all x bounds) for every y
    std::vector<int> rs, xb;
    for (int r = 0; r < P; r++) {
        rs.push_back((int)boxes[r].z0); rs.push_back((int)boxes[r].z1);
        xb.push_back((int)boxes[r].x0); xb.push_back((int)boxes[r].x1);
    }
    std::sort(rs.begin(), rs.end()); rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
    std::sort(xb.begin(), xb.end()); xb.erase(std::unique(xb.begin(), xb.end()), xb.end());
    std::vector<int> cs;
    for (long y = 0; y < N; y++)
        for (size_t k = 0; k + 1 < xb.size(); k++) cs.push_back((int)(y * N + xb[k]));
    cs.push_back((int)(N * N));
    const int nr = (int)rs.size() - 1, nc = (int)cs.size() - 1;

    // owner of each block = the rank whose box contains the block's first element
    std::vector<int> owners((size_t)nr * nc, -1);
    std::vector<costa::block_t> local;
    const costa_box_t &me = boxes[rank];
    const long nx = me.x1 - me.x0, ny = me.y1 - me.y0;
    for (int i = 0; i < nr; i++) {
        const long z = rs[i];
        for (int j = 0; j < nc; j++) {
            const long y = cs[j] / N, x = cs[j] % N;
            int o = -1;
            for (int r = 0; r < P; r++) {
                const costa_box_t &b = boxes[r];
                if (x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 && z >= b.z0 && z < b.z1) { o = r; break; }
            }
            owners[(size_t)i * nc + j] = o;
            if (o == rank) {
                costa::block_t blk;
                blk.data = static_cast<cd *>(data) + (x - me.x0) + nx * ((y - me.y0) + ny * (z - me.z0));
                blk.ld = (int)(nx * ny);            // next z (= next matrix row) is nx*ny elements further
                blk.row = i;
                blk.col = j;
                local.push_back(blk);
            }
        }
    }
    return costa::custom_layout<cd>(nr, nc, rs.data(), cs.data(), owners.data(),
                                    (int)local.size(), local.data(), 'R');
}

struct plan_t {
    costa::grid_layout<cd> in, out;
    MPI_Comm comm;
};

}  // namespace

void *costa_setup(long N, int P, int rank, const costa_box_t *src, const costa_box_t *dst,
                  void *in, void *out, MPI_Comm comm) {
    return new plan_t{make_layout(N, P, rank, src, in), make_layout(N, P, rank, dst, out), comm};
}

void costa_run(void *plan) {
    plan_t *p = static_cast<plan_t *>(plan);
    costa::transform<cd>(p->in, p->out, p->comm);
}

void costa_free(void *plan) { delete static_cast<plan_t *>(plan); }
