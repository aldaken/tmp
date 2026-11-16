#include "pencil_y_to_z.h"

// Pencil Y->Z, Method M1 (MPI_Alltoall)
int main(int argc, char **argv) {
    return pencil_y2z_run(Y2Z_M1, argc, argv);
}