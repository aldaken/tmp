// M4: redistribution by heFFTe, COSTA or 2DECOMP&FFT (see m4.h).
//
// heFFTe: reshape3d between the two box lists (as Personal/Maximilian/exp_p07_08.cpp, P07): use_reorder
//   off (no local transpose), so it moves exactly what M1-M3 move. Algorithm alltoallv by default.
// COSTA: the Nx x Ny x Nz tensor is an Nz x (Ny*Nx) matrix (row = z, column = y*Nx + x), which keeps the
//   memory order, so no data is copied to set it up (as saksham's costa_wrap.cpp, P17, generalised to
//   Nx != Ny != Nz). A rank's box is a set of blocks, one per (z range, y, x range), row-major with leading
//   dimension nx*ny. The layouts hold data pointers: with buffer rotation, exec moves them to the new
//   buffers (a pointer update per block, inside the timing; negligible against the transform).
// 2DECOMP: transpose_x_to_y (pencil_xy) or transpose_y_to_z (ypencil_zpencil) on a p_row x p_col grid.
//   Its ranks are renumbered so that its grid position of a rank is the plan's: (rank % pr, rank / pr).
//   Create checks that 2DECOMP's pencils are exactly the plan's boxes, and fails otherwise.
#include "m4.h"

#include <heffte.h>
#include <costa/layout.hpp>
#include <costa/grid2grid/transform.hpp>

#include <algorithm>
#include <complex>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

extern "C" {
void m4d_init(long nx, long ny, long nz, int prow, int pcol, int fcomm, long lo[9], long n[9]);
void m4d_x_to_y(const void *a, void *b);
void m4d_y_to_z(const void *a, void *b);
void m4d_finalize(void);
}

using cd = std::complex<double>;

namespace {

long count(const m4_box &b) {
    return std::max(0L, b.x1 - b.x0) * std::max(0L, b.y1 - b.y0) * std::max(0L, b.z1 - b.z0);
}

// ---------------------------------------------------------------- heFFTe
heffte::box3d<int> to_heffte(const m4_box &b) {   // inclusive upper corner; empty if high < low
    return heffte::box3d<int>({(int)b.x0, (int)b.y0, (int)b.z0}, {(int)b.x1 - 1, (int)b.y1 - 1, (int)b.z1 - 1});
}

// ---------------------------------------------------------------- COSTA
struct costa_side {
    costa::grid_layout<cd> layout;
    std::vector<long> offsets;   // element offset of each local block in this rank's buffer
    cd *base = nullptr;
};

void costa_build(costa_side &s, const long dims[3], int P, int rank, const m4_box *boxes, cd *data) {
    const long Nx = dims[0], Ny = dims[1];
    std::vector<int> rs, xb;
    for (int r = 0; r < P; r++) {
        if (count(boxes[r]) == 0) continue;
        rs.push_back((int)boxes[r].z0);
        rs.push_back((int)boxes[r].z1);
        xb.push_back((int)boxes[r].x0);
        xb.push_back((int)boxes[r].x1);
    }
    std::sort(rs.begin(), rs.end());
    rs.erase(std::unique(rs.begin(), rs.end()), rs.end());
    std::sort(xb.begin(), xb.end());
    xb.erase(std::unique(xb.begin(), xb.end()), xb.end());
    std::vector<int> cs;
    for (long y = 0; y < Ny; y++)
        for (size_t k = 0; k + 1 < xb.size(); k++) cs.push_back((int)(y * Nx + xb[k]));
    cs.push_back((int)(Nx * Ny));
    const int nr = (int)rs.size() - 1, nc = (int)cs.size() - 1;

    const m4_box &me = boxes[rank];
    const long nx = me.x1 - me.x0, ny = me.y1 - me.y0;
    std::vector<int> owners((size_t)nr * nc, -1);
    std::vector<costa::block_t> local;
    for (int i = 0; i < nr; i++) {
        const long z = rs[i];
        for (int j = 0; j < nc; j++) {
            const long y = cs[j] / Nx, x = cs[j] % Nx;
            int o = -1;
            for (int r = 0; r < P && o < 0; r++) {
                const m4_box &b = boxes[r];
                if (x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 && z >= b.z0 && z < b.z1) o = r;
            }
            owners[(size_t)i * nc + j] = o;
            if (o == rank) {
                const long off = (x - me.x0) + nx * ((y - me.y0) + ny * (z - me.z0));
                costa::block_t blk;
                blk.data = data + off;
                blk.ld = (int)(nx * ny);   // next z (next matrix row) is nx*ny elements further
                blk.row = i;
                blk.col = j;
                local.push_back(blk);
            }
        }
    }
    s.layout = costa::custom_layout<cd>(nr, nc, rs.data(), cs.data(), owners.data(), (int)local.size(),
                                        local.data(), 'R');
    // offsets in COSTA's own block order, from each block's position in the matrix
    s.offsets.clear();
    for (int i = 0; i < s.layout.blocks.num_blocks(); i++) {
        const auto &b = s.layout.blocks.get_block(i);
        const long z = b.rows_interval.start, y = b.cols_interval.start / Nx, x = b.cols_interval.start % Nx;
        s.offsets.push_back((x - me.x0) + nx * ((y - me.y0) + ny * (z - me.z0)));
    }
    s.base = data;
}

void costa_point(costa_side &s, cd *data) {   // move the layout to another buffer set
    if (data == s.base) return;
    for (int i = 0; i < s.layout.blocks.num_blocks(); i++) s.layout.blocks.get_block(i).data = data + s.offsets[i];
    s.base = data;
}

// ---------------------------------------------------------------- plan
bool decomp_in_use = false;

struct plan_t {
    int library = 0, pencil_case = 0;
    MPI_Comm comm = MPI_COMM_NULL, decomp_comm = MPI_COMM_NULL;
    long dims[3] = {0, 0, 0};
    // heFFTe
    std::unique_ptr<heffte::reshape3d_base<int>> shaper;
    std::vector<cd> workspace;
    long in_count = 0;
    // COSTA
    costa_side in, out;
};

int fail_all(MPI_Comm comm, int local) {
    int any = 0;
    MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, comm);
    return any;
}

}  // namespace

extern "C" int m4_create(int library, int algorithm, int pencil_case, MPI_Comm base_comm, MPI_Comm comm,
                         const long dims[3], const int pgrid[2], const m4_box *src, const m4_box *dst,
                         void **out) {
    *out = nullptr;
    int base_rank, rank, P;
    MPI_Comm_rank(base_comm, &base_rank);
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &P);
    auto *p = new plan_t();
    p->library = library;
    p->pencil_case = pencil_case;
    p->comm = comm;
    std::memcpy(p->dims, dims, sizeof p->dims);
    p->in_count = count(src[rank]);

    if (library == M4_HEFFTE) {
        std::vector<heffte::box3d<int>> ib, ob;
        for (int r = 0; r < P; r++) {
            ib.push_back(to_heffte(src[r]));
            ob.push_back(to_heffte(dst[r]));
        }
        heffte::plan_options opts(heffte::backend::stock{});
        opts.use_reorder = false;   // no local transpose: move the boxes as they are
        opts.use_pencils = true;
        switch (algorithm) {
        case 1: opts.algorithm = heffte::reshape_algorithm::alltoall; break;
        case 2: opts.algorithm = heffte::reshape_algorithm::p2p; break;
        case 3: opts.algorithm = heffte::reshape_algorithm::p2p_plined; break;
        default: opts.algorithm = heffte::reshape_algorithm::alltoallv; break;
        }
        // stream_type is void* for every CPU backend. An empty pointer means the layouts are equal
        // (P = 1): exec is then a plain copy.
        p->shaper = heffte::make_reshape3d<heffte::backend::stock>(nullptr, ib, ob, comm, opts);
        if (p->shaper) p->workspace.resize(p->shaper->size_workspace());
    } else if (library == M4_COSTA) {
        // the layouts are built on dummy pointers and moved to the real buffers by exec
        static cd dummy;
        costa_build(p->in, dims, P, rank, src, &dummy);
        costa_build(p->out, dims, P, rank, dst, &dummy);
    } else if (library == M4_2DECOMP) {
        int bad = pencil_case == M4_OTHER || decomp_in_use;
        if (fail_all(base_comm, bad)) {
            if (base_rank == 0)
                std::fprintf(stderr, "2decomp: only pencil_xy and ypencil_zpencil, and one 2decomp plan at a time\n");
            delete p;
            return -1;
        }
        const int pr = pgrid[0], pc = pgrid[1];
        const int key = (base_rank % pr) * pc + base_rank / pr;   // 2DECOMP's cart rank (row, col) = (a, b)
        MPI_Comm_split(base_comm, 0, key, &p->decomp_comm);
        long lo[9], n[9];
        m4d_init(dims[0], dims[1], dims[2], pr, pc, (int)MPI_Comm_c2f(p->decomp_comm), lo, n);
        decomp_in_use = true;
        const int si = pencil_case == M4_PENCIL_XY ? 0 : 3, di = si + 3;   // x->y or y->z pencils
        auto same = [](const m4_box &b, const long *l, const long *s) {
            return b.x0 == l[0] && b.x1 == l[0] + s[0] && b.y0 == l[1] && b.y1 == l[1] + s[1] && b.z0 == l[2] &&
                   b.z1 == l[2] + s[2];
        };
        bad = !same(src[rank], lo + si, n + si) || !same(dst[rank], lo + di, n + di);
        if (fail_all(base_comm, bad)) {
            if (base_rank == 0) std::fprintf(stderr, "2decomp: its pencils differ from the plan's boxes\n");
            m4_destroy(p);
            return -1;
        }
    } else {
        delete p;
        return -1;
    }
    *out = p;
    return 0;
}

extern "C" int m4_exec(void *plan, const void *input, void *output) {
    auto *p = static_cast<plan_t *>(plan);
    const cd *in = static_cast<const cd *>(input);
    cd *out = static_cast<cd *>(output);
    switch (p->library) {
    case M4_HEFFTE:
        if (p->shaper)
            p->shaper->apply(1, in, out, p->workspace.data());
        else
            std::memcpy(out, in, (size_t)p->in_count * sizeof(cd));
        return 0;
    case M4_COSTA:
        costa_point(p->in, const_cast<cd *>(in));   // COSTA only reads the input layout
        costa_point(p->out, out);
        costa::transform<cd>(p->in.layout, p->out.layout, p->comm);
        return 0;
    case M4_2DECOMP:
        if (p->pencil_case == M4_PENCIL_XY)
            m4d_x_to_y(in, out);
        else
            m4d_y_to_z(in, out);
        return 0;
    }
    return -1;
}

extern "C" void m4_destroy(void *plan) {
    auto *p = static_cast<plan_t *>(plan);
    if (!p) return;
    if (p->library == M4_2DECOMP && decomp_in_use) {
        m4d_finalize();
        decomp_in_use = false;
    }
    if (p->decomp_comm != MPI_COMM_NULL) MPI_Comm_free(&p->decomp_comm);
    delete p;
}
