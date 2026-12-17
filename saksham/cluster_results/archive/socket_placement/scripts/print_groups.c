/* print_groups.c - which ranks exchange data in 2DECOMP&FFT's y->z transpose.
 * Ranks whose y-pencils cover the same x range are partners. Prints one group per line. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
void yz_init(int nx, int ny, int nz, int prow, int pcol);
void yz_boxes(int ys[3], int ysz[3], int zs[3], int zsz[3]);
void yz_finalize(void);
int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &P);
    int px = atoi(argv[1]), pc = atoi(argv[2]), N = 64;
    int ys[3], ysz[3], zs[3], zsz[3];
    yz_init(N, N, N, px, pc); yz_boxes(ys, ysz, zs, zsz);
    int *x0 = malloc(P * sizeof(int));
    MPI_Gather(&ys[0], 1, MPI_INT, x0, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        int *done = calloc(P, sizeof(int));
        for (int r = 0; r < P; r++) if (!done[r]) {
            for (int q = r; q < P; q++) if (x0[q] == x0[r]) { printf("%d ", q); done[q] = 1; }
            printf("\n");
        }
    }
    yz_finalize(); MPI_Finalize(); return 0;
}
