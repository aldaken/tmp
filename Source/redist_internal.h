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
    CASE_SLAB_XPENCIL,
    CASE_ROOT_ZSLAB,
    CASE_ROOT_XPENCIL,
    CASE_ROOT_BLOCK,
    CASE_ZSLAB_ROOT,
    CASE_XPENCIL_ROOT,
    CASE_BLOCK_ROOT
} redist_case;

typedef enum {
    METHOD_ALLTOALLV, METHOD_P2P, METHOD_ALLTOALLW,
    METHOD_LIBRARY,  /* M4: heFFTe, COSTA or 2DECOMP (m4.h); which one is m4_library */
    METHOD_SHM       /* T8: shared-memory window on rank 0 (shm.c); root cases only */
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
    /* SHM only (shm.c) */
    MPI_Comm shm_comm;              /* the ranks of comm on this node (all of them, or SHM fails) */
    MPI_Win shm_window;             /* rank 0: header + rotation_sets whole tensors; others: 0 bytes */
    elem_t *shm_base;               /* rank 0's first tensor set, valid on every rank */
    size_t shm_set_size;            /* elements per rotation set: Nx * Ny * Nz */
    /* M1 root cases: rank 0's z-slabs are already contiguous in the right order, no pack/unpack */
    bool send_in_place, receive_in_place;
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
/* T8: rank 0 holds the whole tensor on one side (root_* scatter, *_root gather) */
bool redist_case_is_root(redist_case c);
bool redist_case_root_is_source(redist_case c);
long redist_box_elements(redistribution_box box);
redistribution_box redist_intersect_boxes(redistribution_box a,
                                           redistribution_box b);

/* Method setup/execution is shared by the standalone benchmark and FFT clients. */
int redist_build_exchange_plan(redistribution_plan *plan);
void redist_free_exchange_plan(redistribution_plan *plan);
int redist_execute_exchange(redistribution_plan *plan, const elem_t *input,
                            elem_t *output, double phase_seconds[3]);
/* Copy sub (inside own) between a local box and a contiguous buffer; shared with shm.c. */
elem_t *redist_pack_box(const elem_t *local, redistribution_box own,
                        redistribution_box sub, elem_t *buffer);
const elem_t *redist_unpack_box(elem_t *local, redistribution_box own,
                                redistribution_box sub, const elem_t *buffer);

/* T8 shared-memory method (shm.c) */
int redist_build_shm_plan(redistribution_plan *plan);
void redist_free_shm_plan(redistribution_plan *plan);
elem_t *redist_shm_root_set(const redistribution_plan *plan, int set);
int redist_execute_shm(redistribution_plan *plan, const elem_t *input,
                       elem_t *output, double phase_seconds[3]);

int redist_any_rank_failed(MPI_Comm comm, int local_failure);

#endif
