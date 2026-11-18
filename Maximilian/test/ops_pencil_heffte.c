/**
 * ops_pencil_heffte.c - P07 / P08: x-pencils -> y-pencils, M4 = heFFTe reshape
 * (exp_p07_08.cpp, used through its extern "C" API)
 *
 * Same grid, same boxes, same memory order as P05/P06 (both sides use
 * pencilxy_geometry() from exp_pencil.h), so the two experiments measure the
 * same redistribution. Buffers come from the driver (slab_alloc) exactly as
 * for M3; only heFFTe's internal workspace is extra.
 */
#include <limits.h>
#include <stdlib.h>

#include "ops_pencil_common.h"

/* exp_p07_08.cpp, extern "C" */
void  *pencilxy_lib_create(MPI_Comm world, long Nx, long Ny, long Nz,
                           int Pr, int Pc, int grid_map, int algorithm);
void   pencilxy_lib_exchange(void *h, const double *src, double *dst);
size_t pencilxy_lib_src_elems(const void *h);
size_t pencilxy_lib_dst_elems(const void *h);
void   pencilxy_lib_destroy(void *h);

typedef struct { Pencil g; void *h; } State;
#define G(c) (&((const State *)(c)->state)->g)

static int setup(ExpCtx *c)
{
    State *s = calloc(1, sizeof *s);
    if (!s) test_fatal("calloc failed");
    c->state = s;
    if (grid_pick(c->P, c->cfg->grid, &c->Pr, &c->Pc) != 0) return 2;
    const GridMap map = c->cfg->grid_map ? GRID_COL_MAJOR : GRID_ROW_MAJOR;
    if (pencilxy_geometry(&s->g, c->P, c->rank, c->cfg->nx, c->cfg->ny, c->cfg->nz,
                          c->Pr, c->Pc, map) != 0)
        return 2;
    /* heFFTe keeps its offsets as int ELEMENT counts (heffte_reshape3d.cpp). */
    if (s->g.nz_loc * s->g.ny_loc * s->g.Nx > (long)INT_MAX ||
        s->g.nz_loc * s->g.Ny * s->g.nx_loc > (long)INT_MAX) {
        c->skip_reason = "heFFTe uses int element offsets: > 2^31 elements on one rank";
        return 1;
    }
    s->h = pencilxy_lib_create(MPI_COMM_WORLD, c->cfg->nx, c->cfg->ny, c->cfg->nz,
                               c->Pr, c->Pc, c->cfg->grid_map, c->cfg->algorithm);
    if (!s->h) return 2;
    c->src_elems = pencilxy_lib_src_elems(s->h);
    c->dst_elems = pencilxy_lib_dst_elems(s->h);
    if (c->src_elems != (size_t)(s->g.nz_loc * s->g.ny_loc * s->g.Nx) ||
        c->dst_elems != (size_t)(s->g.nz_loc * s->g.Ny * s->g.nx_loc))
        test_fatal("heFFTe boxes differ from the M3 geometry");
    return 0;
}

static void fill_src(const ExpCtx *c, double *src)          { pencil_fill_src(G(c), src); }
static long verify_dst(const ExpCtx *c, const double *dst)  { return pencil_verify_dst(G(c), dst); }
static long bytes_sent(const ExpCtx *c)                     { return pencil_bytes_sent(G(c)); }
static long msgs_sent(const ExpCtx *c)                      { return pencil_msgs_sent(G(c)); }

static void exchange(const ExpCtx *c, const double *src, double *dst)
{
    pencilxy_lib_exchange(((const State *)c->state)->h, src, dst);
}

static void teardown(ExpCtx *c)
{
    State *s = c->state;
    if (!s) return;
    if (s->h) pencilxy_lib_destroy(s->h);
    free(s);
    c->state = NULL;
}

const ExpOps EXP_OPS = { "pencil_xy", 1, setup, fill_src, verify_dst, exchange,
                         bytes_sent, msgs_sent, pencil_grids, teardown };
