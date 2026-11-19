/**
 * ops_pencil_m3.c - P05 / P06: x-pencils -> y-pencils, M3 (exp_p05_06.c)
 * Grid Pr x Pc from grid_pick() (--grid wide|tall|square).
 */
#include <stdlib.h>

#include "ops_pencil_common.h"

typedef struct { Pencil g; PencilPlan plan; int have_comm; } State;
#define G(c) (&((const State *)(c)->state)->g)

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
    if (pencilxy_plan_create(&s->g, &s->plan) != 0) {
        c->skip_reason = "local buffer > 2 GiB (int displacements of MPI_Alltoallw)";
        return 1;
    }
    c->src_elems = pencilxy_src_elems(&s->g);
    c->dst_elems = pencilxy_dst_elems(&s->g);
    return 0;
}

static void fill_src(const ExpCtx *c, elem_t *src)          { pencil_fill_src(G(c), src); }
static long verify_dst(const ExpCtx *c, const elem_t *dst)  { return pencil_verify_dst(G(c), dst); }
static long bytes_sent(const ExpCtx *c)                     { return pencil_bytes_sent(G(c)); }
static long msgs_sent(const ExpCtx *c)                      { return pencil_msgs_sent(G(c)); }

static void exchange(const ExpCtx *c, const elem_t *src, elem_t *dst)
{
    pencil_exchange(&((const State *)c->state)->plan, src, dst);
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

const ExpOps EXP_OPS = { "pencil_xy", 0, setup, fill_src, verify_dst, exchange,
                         bytes_sent, msgs_sent, pencil_grids, teardown };
