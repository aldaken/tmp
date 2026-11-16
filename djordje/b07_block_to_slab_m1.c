#include "block_to_slab.h"

// Block -> Z-slab, Method M1 (MPI_Alltoallv)
int main(int argc, char **argv) {
    return block_b2s_run(B2S_M1, argc, argv);
}
