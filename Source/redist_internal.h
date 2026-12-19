#ifndef DPHPC_REDIST_INTERNAL_H
#define DPHPC_REDIST_INTERNAL_H

#include "redist.h"

#include <stdbool.h>

typedef enum {
    CASE_SLAB_ZY,
    CASE_SLAB_ZX,
    CASE_PENCIL_XY,
    CASE_YPENCIL_ZPENCIL,
    CASE_BLOCK_XPENCIL,
    CASE_BLOCK_ZSLAB,
    CASE_SLAB_XPENCIL
} redist_case;

typedef enum {
    METHOD_ALLTOALLV, METHOD_P2P, METHOD_ALLTOALLW,
    METHOD_LIBRARY   /* M4: heFFTe, COSTA or 2DECOMP (m4.h); which one is m4_library */
} redist_method;

struct redistribution_plan {
    MPI_Comm base_comm;
    MPI_Comm comm;
    bool owns_comm;
    int rank, size, comm_rank, comm_size;

    long dims[3];
    redist_case case_id;
    redist_method method;
    int m4_library, m4_algorithm;   /* M4 only: M4_HEFFTE/COSTA/2DECOMP, heFFTe's algorithm */
    void *m4;                       /* M4 only: the library's plan */
    int grid[3];
    int pgrid[2];
    int rotation_sets;
    unsigned long run_index;

    redistribution_box *source_boxes;
    redistribution_box *destination_boxes;
    redistribution_box *send_boxes;
    redistribution_box *receive_boxes;
    int *peer_world;

    int *send_counts, *send_displacements;
    int *receive_counts, *receive_displacements;
    int *alltoallw_send_counts, *alltoallw_receive_counts;
    int *alltoallw_displacements;
    MPI_Datatype *send_types, *receive_types;

    long send_elements, receive_elements;
    long remote_bytes, remote_messages;
    size_t send_set_size, receive_set_size;
    elem_t *send_buffer, *receive_buffer;
    MPI_Request *requests;
    char from_grid[48], to_grid[48];
};

/* Layout setup is collective because pencil cases create exchange subcommunicators. */
int redist_configure_layout(redistribution_plan *plan, const char *case_name,
                            const char *method_name, const long dims[3],
                            const int grid[3], const int pgrid[2]);
void redist_build_rank_boxes(redistribution_plan *plan);
long redist_box_elements(redistribution_box box);
redistribution_box redist_intersect_boxes(redistribution_box a,
                                           redistribution_box b);

/* Method setup/execution is shared by the standalone benchmark and FFT clients. */
int redist_build_exchange_plan(redistribution_plan *plan);
void redist_free_exchange_plan(redistribution_plan *plan);
int redist_execute_exchange(redistribution_plan *plan, const elem_t *input,
                            elem_t *output, double phase_seconds[3]);

int redist_any_rank_failed(MPI_Comm comm, int local_failure);

#endif
