/* M4: the redistribution done by a library (T4), behind the same plan interface as M1-M3.
 *
 *   heffte[_alltoall|_p2p|_p2p_plined]  heFFTe's reshape3d (default algorithm alltoallv): any boxes
 *   costa                              COSTA's transform, the tensor seen as an Nz x (Ny*Nx) matrix: any boxes
 *   2decomp                            2DECOMP&FFT's transpose_x_to_y / y_to_z: pencil_xy, ypencil_zpencil
 *
 * Plain C (no complex type) so that C, C++ and the stub share it. Boxes as redistribution_box: half-open
 * [x0, x1) x [y0, y1) x [z0, z1), x fastest in memory. Built from m4.cpp + m4_decomp.f90 when the
 * libraries are installed (tools/install.sh), otherwise from m4_stub.c, whose create always fails. */
#ifndef DPHPC_M4_H
#define DPHPC_M4_H

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct { long x0, x1, y0, y1, z0, z1; } m4_box;   /* same layout as redistribution_box */

enum { M4_HEFFTE = 1, M4_COSTA = 2, M4_2DECOMP = 3 };
enum { M4_PENCIL_XY = 1, M4_YPENCIL_ZPENCIL = 2, M4_OTHER = 0 };

/* Collective over comm (heFFTe, COSTA) and base_comm (2DECOMP). src/dst: the boxes of every rank of
 * comm, indexed by its rank in comm; base_rank/pgrid: for 2DECOMP's grid. Returns 0 on success; on
 * failure (method not available for the case, libraries not built) *out stays NULL and why is printed
 * by rank 0 of base_comm. */
int m4_create(int library, int algorithm, int pencil_case, MPI_Comm base_comm, MPI_Comm comm,
              const long dims[3], const int pgrid[2], const m4_box *src, const m4_box *dst, void **out);
int m4_exec(void *plan, const void *input, void *output);
void m4_destroy(void *plan);

#ifdef __cplusplus
}
#endif
#endif
