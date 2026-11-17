/**
 * ops_pencil_m3.c - P05 / P06: x-pencils -> y-pencils, M3 (exp_p05_06.c)
 *
 *   grid         Pr x Pc from grid_pick() (--grid wide|tall|square)
 *   source       [nz_loc][ny_loc][Nx]   z over Pr, y over Pc
 *   destination  [nz_loc][Ny][nx_loc]   z over Pr, x over Pc
 */
#include <stdlib.h>

#include "exp_pencil.h"
#include "test_helpers.h"

typedef struct { Pencil g; PencilPlan plan; int have_comm; } State;

static int setup(ExpCtx *c)
{
    State *s = calloc(1, sizeof *s);
    if (!s) test_fatal("calloc failed");
    c->state = s;
    if (grid_pick(c->P, c->cfg->grid, &c->Pr, &c->Pc) != 0) return 2;
    const GridMap map = c->cfg->grid_map ? GRID_COL_MAJOR : GRID_ROW_MAJOR;
    if (pencilxy_init(&s->g, MPI_COMM_WORLD, c->cfg->nx, c->cfg->ny, c->cfg->nz,
                      c->Pr, c->Pc, map) != 0)
        return 2;
    s->have_comm = 1;
    if (pencilxy_plan_create(&s->g, &s->plan) != 0) return 1;
    c->src_elems = pencilxy_src_elems(&s->g);
    c->dst_elems = pencilxy_dst_elems(&s->g);
    return 0;
}

static void fill_src(const ExpCtx *c, double *src)
{
    const Pencil *g = &((const State *)c->state)->g;
    box_fill(src, 0, g->Nx, g->y0, g->ny_loc, g->z0, g->nz_loc, g->Nx, g->Ny);
}

static long verify_dst(const ExpCtx *c, const double *dst)
{
    const Pencil *g = &((const State *)c->state)->g;
    return box_verify(dst, g->x0, g->nx_loc, 0, g->Ny, g->z0, g->nz_loc, g->Nx, g->Ny);
}

static void exchange(const ExpCtx *c, const double *src, double *dst)
{
    pencil_exchange(&((const State *)c->state)->plan, src, dst);
}

static double moved_bytes(const ExpCtx *c)
{
    const Pencil *g = &((const State *)c->state)->g;
    return (double)g->nz_loc * (double)g->ny_loc * (double)(g->Nx - g->nx_loc) * sizeof(double);
}

static void teardown(ExpCtx *c)
{
    State *s = c->state;
    if (!s) return;
    pencil_plan_destroy(&s->plan);
    if (s->have_comm) pencilxy_free(&s->g);
    free(s);
    c->state = NULL;
}

const ExpOps EXP_OPS = { "pencil_xy", "M3_alltoallw", 1,
                         setup, fill_src, verify_dst, exchange, moved_bytes, teardown };
