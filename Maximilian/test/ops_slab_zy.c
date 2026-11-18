/**
 * ops_slab_zy.c - S05 / S06: z-slabs -> y-slabs, M3 (exp_slab_zy_m3.c)
 *
 *   source       [nz_loc][Ny][Nx]   z cut over P     grid 1x1xP
 *   destination  [Nz][ny_loc][Nx]   y cut over P     grid 1xPx1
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
    slabzy_init(&s->g, c->cfg->nx, c->cfg->ny, c->cfg->nz, c->P, c->rank);
    if (slabzy_plan_create(&s->g, MPI_COMM_WORLD, &s->plan) != 0) {
        c->skip_reason = "local buffer > 2 GiB (int displacements of MPI_Alltoallw)";
        return 1;
    }
    c->src_elems = slabzy_src_elems(&s->g);
    c->dst_elems = slabzy_dst_elems(&s->g);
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
    return box_verify(dst, 0, g->Nx, g->y0, g->ny_loc, 0, g->Nz, g->Nx, g->Ny);
}

static void exchange(const ExpCtx *c, const double *src, double *dst)
{
    slab_exchange(&((const State *)c->state)->plan, src, dst);
}

static long bytes_sent(const ExpCtx *c)
{
    const Slab *g = G(c);
    return g->nz_loc * (g->Ny - g->ny_loc) * g->Nx * (long)sizeof(double);
}

static long msgs_sent(const ExpCtx *c)
{
    const Slab *g = G(c);
    long n = 0;
    for (int q = 0; q < g->P; q++) {
        long y0, ny;
        block_range(g->Ny, g->P, q, &y0, &ny);
        if (q != g->rank && g->nz_loc > 0 && ny > 0) n++;
    }
    return n;
}

static void grids(const ExpCtx *c, char *from, char *to, size_t len)
{
    snprintf(from, len, "1x1x%d", c->P);
    snprintf(to, len, "1x%dx1", c->P);
}

static void teardown(ExpCtx *c)
{
    State *s = c->state;
    if (!s) return;
    plan_destroy(&s->plan); /* safe on a plan that was never (or not fully) created */
    free(s);
    c->state = NULL;
}

const ExpOps EXP_OPS = { "slab_zy", 0, setup, fill_src, verify_dst, exchange,
                         bytes_sent, msgs_sent, grids, teardown };
