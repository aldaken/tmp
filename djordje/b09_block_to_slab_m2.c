#include "block_to_slab.h"

// Block -> Z-slab, Method M2 (MPI_Isend/Irecv)
int main(int argc, char **argv) {
    return block_b2s_run(B2S_M2, argc, argv);
}
