#include "redist.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int run_one(const char *case_name, const char *method_name,
                   const int pgrid[2], int rank) {
    const long dims[3] = {16, 16, 16};
    const int block_grid[3] = {0, 0, 0};
    redistribution_plan *plan = NULL;
    if (redistribution_plan_create(MPI_COMM_WORLD, case_name, method_name,
                                   dims, block_grid, pgrid, 2, &plan) != 0) {
        if (rank == 0)
            fprintf(stderr, "plan creation failed: %s / %s\n", case_name, method_name);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }

    size_t input_count, output_count;
    redistribution_plan_local_counts(plan, &input_count, &output_count);
    /* shm: rank 0's whole tensor must be in the plan's shared window (owned by the plan) */
    elem_t *shared_input = redistribution_plan_shared_buffer(plan, 0, 1);
    elem_t *shared_output = redistribution_plan_shared_buffer(plan, 0, 0);
    elem_t *input = shared_input ? shared_input
                                 : malloc((input_count ? input_count : 1) * sizeof(*input));
    elem_t *output = shared_output ? shared_output
                                   : malloc((output_count ? output_count : 1) * sizeof(*output));
    int allocation_failed = !input || !output, any_allocation_failed = 0;
    MPI_Allreduce(&allocation_failed, &any_allocation_failed, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);
    if (any_allocation_failed) {
        if (rank == 0)
            fprintf(stderr, "test allocation failed\n");
        if (!shared_input) free(input);
        if (!shared_output) free(output);
        redistribution_plan_destroy(plan);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    redistribution_fill_test_data(plan, input);
    if (redistribution_plan_exec(plan, input, output, NULL) != 0) {
        if (rank == 0)
            fprintf(stderr, "execution failed: %s / %s\n", case_name, method_name);
        MPI_Abort(MPI_COMM_WORLD, 4);
    }
    long local_errors = redistribution_check_test_data(plan, output);
    long total_errors = 0;
    MPI_Allreduce(&local_errors, &total_errors, 1, MPI_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    if (!shared_input) free(input);
    if (!shared_output) free(output);
    redistribution_plan_destroy(plan);
    if (total_errors != 0) {
        if (rank == 0)
            fprintf(stderr, "incorrect result: %s / %s (%ld errors)\n",
                    case_name, method_name, total_errors);
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    static const char *cases[] = {
        "slab_zy", "slab_zx", "pencil_xy", "ypencil_zpencil",
        "block_xpencil", "block_zslab", "slab_xpencil"};
    static const char *methods[] = {"alltoallv", "p2p", "alltoallw"};
    int checks = 0;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        for (size_t m = 0; m < sizeof(methods) / sizeof(methods[0]); m++) {
            if (run_one(cases[c], methods[m], NULL, rank) != 0)
                MPI_Abort(MPI_COMM_WORLD, 5);
            checks++;
        }
    }

    if (size == 8) {
        static const int grids[2][2] = {{2, 4}, {4, 2}};
        static const char *pencil_cases[] = {
            "pencil_xy", "ypencil_zpencil", "block_xpencil", "slab_xpencil"};
        for (size_t g = 0; g < 2; g++) {
            for (size_t c = 0; c < sizeof(pencil_cases) / sizeof(pencil_cases[0]); c++) {
                for (size_t m = 0; m < sizeof(methods) / sizeof(methods[0]); m++) {
                    if (run_one(pencil_cases[c], methods[m], grids[g], rank) != 0)
                        MPI_Abort(MPI_COMM_WORLD, 6);
                    checks++;
                }
            }
        }
    }

    /* T8: rank 0 holds the whole tensor on one side; M1-M3 plus the shared-memory window */
    static const char *root_cases[] = {
        "root_zslab", "root_xpencil", "root_block",
        "zslab_root", "xpencil_root", "block_root"};
    static const char *root_methods[] = {"alltoallv", "p2p", "alltoallw", "shm"};
    for (size_t c = 0; c < sizeof(root_cases) / sizeof(root_cases[0]); c++) {
        for (size_t m = 0; m < sizeof(root_methods) / sizeof(root_methods[0]); m++) {
            if (run_one(root_cases[c], root_methods[m], NULL, rank) != 0)
                MPI_Abort(MPI_COMM_WORLD, 7);
            checks++;
        }
    }
    if (size == 8) {
        static const int grids[2][2] = {{2, 4}, {4, 2}};
        static const char *root_pencil_cases[] = {"root_xpencil", "xpencil_root"};
        for (size_t g = 0; g < 2; g++) {
            for (size_t c = 0; c < 2; c++) {
                for (size_t m = 0; m < sizeof(root_methods) / sizeof(root_methods[0]); m++) {
                    if (run_one(root_pencil_cases[c], root_methods[m], grids[g], rank) != 0)
                        MPI_Abort(MPI_COMM_WORLD, 8);
                    checks++;
                }
            }
        }
    }

    if (rank == 0)
        printf("P=%d: %d redistribution correctness checks passed\n", size, checks);
    MPI_Finalize();
    return 0;
}
