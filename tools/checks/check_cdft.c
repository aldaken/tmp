/* tools/install.sh check: oneMKL Cluster FFT (the slab FFT of T11), a 2D complex FFT of a unit impulse.
 * Every output element must be 1. */
#include <mpi.h>
#include <mkl_cdft.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int me;
    MPI_Comm_rank(MPI_COMM_WORLD, &me);

    const MKL_LONG n = 64, len[2] = {n, n};
    DFTI_DESCRIPTOR_DM_HANDLE d;
    MKL_LONG st = DftiCreateDescriptorDM(MPI_COMM_WORLD, &d, DFTI_DOUBLE, DFTI_COMPLEX, 2, len);
    MKL_LONG size = 0, nx = 0, x0 = 0;
    if (!st) st = DftiGetValueDM(d, CDFT_LOCAL_SIZE, &size);
    if (!st) st = DftiGetValueDM(d, CDFT_LOCAL_NX, &nx);
    if (!st) st = DftiGetValueDM(d, CDFT_LOCAL_X_START, &x0);
    MKL_Complex16 *a = calloc(size > 0 ? size : 1, sizeof *a);
    if (x0 == 0 && nx > 0) a[0].real = 1;   /* the impulse sits on the rank that owns row 0 */
    if (!st) st = DftiCommitDescriptorDM(d);
    if (!st) st = DftiComputeForwardDM(d, a);

    int nbad = st != 0, nbad_all;
    for (MKL_LONG i = 0; !st && i < nx * n; i++) nbad += a[i].real != 1.0 || a[i].imag != 0.0;
    MPI_Allreduce(&nbad, &nbad_all, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (me == 0) printf("oneMKL Cluster FFT, %ld^2 2D FFT: %s\n", (long)n, nbad_all ? "WRONG" : "ok");
    DftiFreeDescriptorDM(&d);
    free(a);
    MPI_Finalize();
    return nbad_all != 0;
}
