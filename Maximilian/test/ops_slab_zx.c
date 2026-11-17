/**
 * ops_slab_zx.c - S11 / S12: z-slabs -> x-slabs, M3 (exp_slab_zx_m3.c)
 *
 *   source       [nz_loc][Ny][Nx]   z cut over P
 *   destination  [Nz][Ny][nx_loc]   x cut over P
 *
 * The core keeps the destination x-range in the Slab fields y0 / ny_loc.
 * slabzy_init() fills them from Ny, so they are recomputed here from Nx -
 * otherwise every shape with Nx != Ny would be decomposed wrongly.
 */
#include <stdlib.h>

#include "exp_slab.h"
#include "test_helpers.h"

typedef struct { Slab g; ExchangePlan plan; } State;

static int setup(ExpCtx *c)
{
    State *s = calloc(1, sizeof *s);
    if (!s) test_fatal("calloc failed");
    c->state = s;
    c->Pr = 1;
    c->Pc = c->P;
    Slab *g = &s->g;
    slabzy_init(g, c->cfg->nx, c->cfg->ny, c->cfg->nz, c->P, c->rank);
    block_range(g->Nx, g->P, g->rank, &g->y0, &g->ny_loc); /* = x0, nx_loc */
    if (slabzx_plan_create(g, MPI_COMM_WORLD, &s->plan) != 0) return 1;
    c->src_elems = slabzx_src_elems(g);
    c->dst_elems = slabzx_dst_elems(g);
    return 0;
}

static void fill_src(const ExpCtx *c, double *src)
{
    const Slab *g = &((const State *)c->state)->g;
    box_fill(src, 0, g->Nx, 0, g->Ny, g->z0, g->nz_loc, g->Nx, g->Ny);
}

static long verify_dst(const ExpCtx *c, const double *dst)
{
    const Slab *g = &((const State *)c->state)->g;
    return box_verify(dst, g->y0, g->ny_loc, 0, g->Ny, 0, g->Nz, g->Nx, g->Ny);
}

static void exchange(const ExpCtx *c, const double *src, double *dst)
{
    slab_exchange(&((const State *)c->state)->plan, src, dst);
}

static double moved_bytes(const ExpCtx *c)
{
    const Slab *g = &((const State *)c->state)->g;
    return (double)g->nz_loc * (double)g->Ny * (double)(g->Nx - g->ny_loc) * sizeof(double);
}

static void teardown(ExpCtx *c)
{
    State *s = c->state;
    if (!s) return;
    plan_destroy(&s->plan);
    free(s);
    c->state = NULL;
}

const ExpOps EXP_OPS = { "slab_zx", "M3_alltoallw", 0,
                         setup, fill_src, verify_dst, exchange, moved_bytes, teardown };
