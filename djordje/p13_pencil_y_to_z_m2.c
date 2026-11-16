#include "pencil_y_to_z.h"

// Pencil Y->Z, Method M2 (MPI_Isend/Irecv)
int main(int argc, char **argv) {
    return pencil_y2z_run(Y2Z_M2, argc, argv);
}