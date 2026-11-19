/**
 * ops_pencil_common.h - the parts of P05-P08 that only depend on the geometry
 * (exp_pencil.h), shared by the M3 and the heFFTe test so both use the same
 * reference data, byte/message counts and grid names.
 *
 *   source       [nz_loc][ny_loc][Nx]   z over Pr, y over Pc   grid 1 x Pc x Pr
 *   destination  [nz_loc][Ny][nx_loc]   z over Pr, x over Pc   grid Pc x 1 x Pr
 */
#ifndef OPS_PENCIL_COMMON_H
#define OPS_PENCIL_COMMON_H

#include <stdio.h>

#include "exp_pencil.h"
#include "test_helpers.h"

static inline void pencil_fill_src(const Pencil *g, elem_t *src)
{
    box_fill(src, 0, g->Nx, g->y0, g->ny_loc, g->z0, g->nz_loc, g->Nx, g->Ny);
}

static inline long pencil_verify_dst(const Pencil *g, const elem_t *dst)
{
    return box_verify(dst, g->x0, g->nx_loc, 0, g->Ny, g->z0, g->nz_loc, g->Nx, g->Ny);
}

/* Everything except my own x-range leaves the rank (to the Pc-1 row partners). */
static inline long pencil_bytes_sent(const Pencil *g)
{
    return g->nz_loc * g->ny_loc * (g->Nx - g->nx_loc) * (long)sizeof(elem_t);
}

static inline long pencil_msgs_sent(const Pencil *g)
{
    long n = 0;
    for (int q = 0; q < g->Pc; q++) {
        long x0, nx;
        block_range(g->Nx, g->Pc, q, &x0, &nx);
        if (q != g->c && g->nz_loc > 0 && g->ny_loc > 0 && nx > 0) n++;
    }
    return n;
}

static inline void pencil_grids(const ExpCtx *c, char *from, char *to, size_t len)
{
    snprintf(from, len, "1x%dx%d", c->Pc, c->Pr);
    snprintf(to, len, "%dx1x%d", c->Pc, c->Pr);
}

#endif /* OPS_PENCIL_COMMON_H */
