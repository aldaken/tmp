#ifndef DPHPC_REDIST_H
#define DPHPC_REDIST_H

#include <complex.h>
#include <mpi.h>
#include <stddef.h>

typedef double _Complex elem_t;

typedef struct {
    long x0, x1;
    long y0, y1;
    long z0, z1;
} redistribution_box;

typedef struct redistribution_plan redistribution_plan;

/*
 * Create a reusable redistribution plan. `dims` is [Nx, Ny, Nz]. Pass NULL or
 * zero-filled arrays for default grids. `grid` is the source 3-D block grid;
 * `pgrid` is the two-dimensional pencil grid. `rotation_sets` controls staging
 * buffer rotation for M1/M2 and the number of shared tensors for shm; it is ignored by M3.
 *
 * Plan creation is collective over `comm`. The plan owns any subcommunicator
 * it creates. Input/output buffers are rank-local contiguous boxes with x
 * fastest, then y, then z.
 */
int redistribution_plan_create(MPI_Comm comm, const char *case_name,
                               const char *method_name, const long dims[3],
                               const int grid[3], const int pgrid[2],
                               int rotation_sets, redistribution_plan **out);

/* Execute one redistribution. Optional phase times are seconds: pack, exchange,
 * unpack. Pass NULL when the caller does not need timing breakdowns. */
int redistribution_plan_exec(redistribution_plan *plan, const elem_t *input,
                             elem_t *output, double phase_seconds[3]);

void redistribution_plan_destroy(redistribution_plan *plan);
void redistribution_plan_local_boxes(const redistribution_plan *plan,
                                     redistribution_box *source,
                                     redistribution_box *destination);
void redistribution_plan_local_counts(const redistribution_plan *plan,
                                      size_t *source_elements,
                                      size_t *destination_elements);
void redistribution_plan_get_grids(const redistribution_plan *plan,
                                   int grid[3], int pgrid[2]);
void redistribution_plan_layout_names(const redistribution_plan *plan,
                                      char *from, size_t from_size,
                                      char *to, size_t to_size);
void redistribution_plan_remote_stats(const redistribution_plan *plan,
                                      long *bytes, long *messages);

/* Method "shm" (T8 root cases): rank 0's tensor must live in the plan's shared-memory window.
 * On rank 0, for the side that holds the whole tensor (input_side = 1: the input of root_*,
 * input_side = 0: the output of *_root), this returns rotation set `set` of the window, to be passed
 * to redistribution_plan_exec. NULL on every other rank, side or method: allocate as usual. The plan
 * owns the memory; do not free it. */
elem_t *redistribution_plan_shared_buffer(const redistribution_plan *plan, int set,
                                          int input_side);

/* Deterministic values for standalone correctness checks. */
void redistribution_fill_test_data(const redistribution_plan *plan,
                                   elem_t *input);
long redistribution_check_test_data(const redistribution_plan *plan,
                                    const elem_t *output);

#endif