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
 *  Every element is a complex double (elem_t, 16 bytes; MPI type ELEM_MPI).
 *
 *  Block that rank p sends to rank q:  shape (nz_p, ny_q, Nx)
 *    - in the SOURCE it is strided        (nz_p pieces of length ny_q*Nx,
 *                                          stride Ny*Nx)
 *    - in the DESTINATION it is contiguous (one piece)
 */
#ifndef TRB_COMMON_H
#define TRB_COMMON_H

/** Alignment of all data buffers: one cache line (64 bytes). */
#define SLAB_ALIGN 64

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

/**
 * Element of the tensor: complex double, 16 bytes, the same in C and C++.
 * std::complex<double> and C's double _Complex have the same memory layout
 * (two doubles, real part first), so buffers pass between the C cores and the
 * C++ heFFTe reference unchanged. ELEM_MPI is the matching MPI datatype.
 * Changing the element type of every experiment = changing these lines.
 */
#ifdef __cplusplus
#include <complex>
typedef std::complex<double> elem_t;
#else
#include <complex.h>
typedef double complex elem_t;
#endif
#define ELEM_MPI MPI_C_DOUBLE_COMPLEX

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
} Slab;

/** Compute the distribution for `rank` of `P`. */
static inline void slabzy_init(Slab *g, long Nx, long Ny, long Nz, int P, int rank)
{
    g->P = P;
    g->rank = rank;
    g->Nx = Nx;
    g->Ny = Ny;
    g->Nz = Nz;
    block_range(Nz, P, rank, &g->z0, &g->nz_loc); /* Quelle: z wird zerlegt */
    block_range(Ny, P, rank, &g->y0, &g->ny_loc); /* Ziel:   y wird zerlegt */
}

typedef struct {
    MPI_Comm comm;
    int P;
    int *sendcounts;           /* pro Partner: Anzahl Elemente vom Typ sendtypes[q] */
    int *sdispls;              /* pro Partner: Offset im Sendepuffer in BYTE        */
    MPI_Datatype *sendtypes;   /* pro Partner: strided Muster (MPI_Type_vector)     */
    int *recvcounts;
    int *rdispls;              /* in BYTE */
    MPI_Datatype *recvtypes;
    int *owns_sendtype;        /* 1 = selbst erzeugt, muss freigegeben werden       */
} ExchangePlan;

/** Frees datatypes and arrays (also allowed for an empty plan). */
void plan_destroy(ExchangePlan *plan);

/** The exchange z-slab (src) -> y-slab (dst): a single MPI_Alltoallw. */
void slab_exchange(const ExchangePlan *plan, const elem_t *src, elem_t *dst);

/**
 * 64-byte alignment: buffers start at a cache-line boundary. This means no
 * accesses straddle a cache line at the start of a buffer, and the copy
 * loops inside MPI (datatype engine, shared-memory transport) can work
 * at full vector width. For empty ranks (0 bytes) a valid pointer is
 * still returned.
 */
void *slab_alloc(size_t bytes);

void *xmalloc(size_t n);

#endif /* TRB_COMMON_H */
