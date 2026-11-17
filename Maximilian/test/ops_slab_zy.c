/**
 * ops_slab_zy.c - S05 / S06: z-slabs -> y-slabs, M3 (exp_slab_zy_m3.c)
 *
 *   source       [nz_loc][Ny][Nx]   z cut over P
 *   destination  [Nz][ny_loc][Nx]   y cut over P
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
    slabzy_init(&s->g, c->cfg->nx, c->cfg->ny, c->cfg->nz, c->P, c->rank);
    if (slabzy_plan_create(&s->g, MPI_COMM_WORLD, &s->plan) != 0) return 1;
    c->src_elems = slabzy_src_elems(&s->g);
    c->dst_elems = slabzy_dst_elems(&s->g);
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
    return box_verify(dst, 0, g->Nx, g->y0, g->ny_loc, 0, g->Nz, g->Nx, g->Ny);
}

static void exchange(const ExpCtx *c, const double *src, double *dst)
{
    slab_exchange(&((const State *)c->state)->plan, src, dst);
}

static double moved_bytes(const ExpCtx *c)
{
    const Slab *g = &((const State *)c->state)->g;
    return (double)g->nz_loc * (double)(g->Ny - g->ny_loc) * (double)g->Nx * sizeof(double);
}

static void teardown(ExpCtx *c)
{
    State *s = c->state;
    if (!s) return;
    plan_destroy(&s->plan); /* safe on a plan that was never (or not fully) created */
    free(s);
    c->state = NULL;
}

const ExpOps EXP_OPS = { "slab_zy", "M3_alltoallw", 0,
                         setup, fill_src, verify_dst, exchange, moved_bytes, teardown };
