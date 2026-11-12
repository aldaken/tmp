/**
 * common.h - minimal basis for the experiments
 *
 *   - 1D-slabs of one axis on P-processors
 *   - Geometrie der Umverteilung z-Slab -> y-Slab (wer besitzt welche Ebenen)
 *
 *
 * Header-only (static inline)
 *
 * ---------------------------------------------------------------------------
 *  memory layout (row-major, C-convention, x fast axis)
 * ---------------------------------------------------------------------------
 *  Element (x, y, z) of the global tensor Nx x Ny x Nz:
 *
 *      source  (z-Slab, local [nz_loc][Ny][Nx]):
 *          src[ ((z - z0) * Ny + y) * Nx + x ]       for z in [z0, z0+nz_loc)
 *
 *      target    (y-Slab, local [Nz][ny_loc][Nx]):
 *          dst[ (z * ny_loc + (y - y0)) * Nx + x ]   for y in [y0, y0+ny_loc)
 *
 *  Block that rank p sends to rank q:  shape (nz_p, ny_q, Nx)
 *    - in the SOURCE it is strided        (nz_p pieces of length ny_q*Nx,
 *                                          stride Ny*Nx)
 *    - in the DESTINATION it is contiguous (one piece)
 */
#ifndef TRB_COMMON_H
#define TRB_COMMON_H

#include <stddef.h>

/**
 * Block decomposition of N indices over P processes. Rank p receives
 * [*start, *start + *count). The first (N % P) ranks get one extra
 * element, so N does NOT have to be divisible by P. If N < P, some
 * ranks are empty (count = 0).
 */
static inline void block_range(long N, int P, int p, long *start, long *count)
{
    const long base = N / P;
    const long rem  = N % P;
    *count = base + (p < rem ? 1 : 0);
    *start = (long)p * base + (p < rem ? p : rem);
}

typedef struct {
    int  P, rank;
    long Nx, Ny, Nz;
    long nz_loc, z0;  /* source: own z-plain [z0, z0 + nz_loc) */
    long ny_loc, y0;  /* target: own y-plain [y0, y0 + ny_loc) */
} SlabZY;

/** Compute the distribution for `rank` of `P`. */
static inline void slabzy_init(SlabZY *g, long Nx, long Ny, long Nz, int P, int rank)
{
    g->P = P;
    g->rank = rank;
    g->Nx = Nx;
    g->Ny = Ny;
    g->Nz = Nz;
    block_range(Nz, P, rank, &g->z0, &g->nz_loc); /* Quelle: z wird zerlegt */
    block_range(Ny, P, rank, &g->y0, &g->ny_loc); /* Ziel:   y wird zerlegt */
}

static inline size_t slabzy_src_elems(const SlabZY *g)
{
    return (size_t)g->nz_loc * (size_t)g->Ny * (size_t)g->Nx;
}

static inline size_t slabzy_dst_elems(const SlabZY *g)
{
    return (size_t)g->Nz * (size_t)g->ny_loc * (size_t)g->Nx;
}

#endif /* TRB_COMMON_H */
