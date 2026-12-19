/* M4 without the libraries (Source built without tools/install.sh's heFFTe, COSTA and 2DECOMP):
 * every M4 method fails at plan creation with a message. See m4.h. */
#include "m4.h"

#include <stdio.h>

int m4_create(int library, int algorithm, int pencil_case, MPI_Comm base_comm, MPI_Comm comm,
              const long dims[3], const int pgrid[2], const m4_box *src, const m4_box *dst, void **out)
{
    (void)library; (void)algorithm; (void)pencil_case; (void)comm;
    (void)dims; (void)pgrid; (void)src; (void)dst;
    int rank;
    MPI_Comm_rank(base_comm, &rank);
    if (rank == 0)
        fprintf(stderr, "M4 (heffte, costa, 2decomp) is not built: install the libraries with "
                        "tools/install.sh, source tools/env.sh and rebuild\n");
    *out = NULL;
    return -1;
}

int m4_exec(void *plan, const void *input, void *output)
{
    (void)plan; (void)input; (void)output;
    return -1;
}

void m4_destroy(void *plan) { (void)plan; }
