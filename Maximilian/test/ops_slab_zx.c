/**
 * ops_slab_zx.c - S11 / S12: z-slabs -> x-slabs, M3 (exp_slab_zx_m3.c)
 *
 *   source       [nz_loc][Ny][Nx]   z cut over P     grid 1x1xP
 *   destination  [Nz][Ny][nx_loc]   x cut over P     grid Px1x1
 *
 * The core keeps the destination x-range in the Slab fields y0 / ny_loc.
 * slabzy_init() fills them from Ny, so they are recomputed here from Nx -
 * otherwise every shape with Nx != Ny would be decomposed wrongly.
 */
#include <stdio.h>
#include <stdlib.h>

#include "exp_slab.h"
#include "test_helpers.h"

typedef struct { Slab g; ExchangePlan plan; } State;
#define G(c) (&((const State *)(c)->state)->g)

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
    if (slabzx_plan_create(g, MPI_COMM_WORLD, &s->plan) != 0) {
        c->skip_reason = "local buffer > 2 GiB (int displacements of MPI_Alltoallw)";
        return 1;
    }
    c->src_elems = slabzx_src_elems(g);
    c->dst_elems = slabzx_dst_elems(g);
    return 0;
}

static void fill_src(const ExpCtx *c, double *src)
{
    const Slab *g = G(c);
    box_fill(src, 0, g->Nx, 0, g->Ny, g->z0, g->nz_loc, g->Nx, g->Ny);
}

static long verify_dst(const ExpCtx *c, const double *dst)
{
    const Slab *g = G(c);
    return box_verify(dst, g->y0, g->ny_loc, 0, g->Ny, 0, g->Nz, g->Nx, g->Ny);
}

static void exchange(const ExpCtx *c, const double *src, double *dst)
{
    slab_exchange(&((const State *)c->state)->plan, src, dst);
}

static long bytes_sent(const ExpCtx *c)
{
    const Slab *g = G(c);
    return g->nz_loc * g->Ny * (g->Nx - g->ny_loc) * (long)sizeof(double);
}

static long msgs_sent(const ExpCtx *c)
{
    const Slab *g = G(c);
    long n = 0;
    for (int q = 0; q < g->P; q++) {
        long x0, nx;
        block_range(g->Nx, g->P, q, &x0, &nx);
        if (q != g->rank && g->nz_loc > 0 && nx > 0) n++;
    }
    return n;
}

static void grids(const ExpCtx *c, char *from, char *to, size_t len)
{
    snprintf(from, len, "1x1x%d", c->P);
    snprintf(to, len, "%dx1x1", c->P);
}

static void teardown(ExpCtx *c)
{
    State *s = c->state;
    if (!s) return;
    plan_destroy(&s->plan);
    free(s);
    c->state = NULL;
}

const ExpOps EXP_OPS = { "slab_zx", 0, setup, fill_src, verify_dst, exchange,
                         bytes_sent, msgs_sent, grids, teardown };
