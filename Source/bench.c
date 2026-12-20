#include "redist.h"

#include <mpi.h>
#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "../common.h"

static void usage(FILE *stream)
{
    fprintf(stream,
            "usage: redist --case CASE --method alltoallv|p2p|alltoallw|shm|M4 -N n [options]\n"
            "cases: slab_zy slab_zx pencil_xy ypencil_zpencil block_xpencil block_zslab slab_xpencil\n"
            "       root_zslab root_xpencil root_block zslab_root xpencil_root block_root (T8; shm only here)\n"
            "options: --Nx n --Ny n --Nz n --grid gx,gy,gz --pgrid px,pz\n"
            "         --warmup 20 --iters 100 --rot-k k --id ROW --csv FILE --raw FILE\n");
}

/* One set of the local input or output tensor. For method shm, rank 0's whole tensor (the input of
 * root_*, the output of *_root) must be in the plan's shared window; everything else is malloc'd. */
static elem_t *alloc_tensor_set(redistribution_plan *plan, int set, size_t count, bool is_input)
{
    elem_t *shared = redistribution_plan_shared_buffer(plan, set, is_input);
    if (shared) return shared;
    return malloc((count ? count : 1) * sizeof(elem_t));
}

static void free_tensor_set(redistribution_plan *plan, int set, elem_t *tensor, bool is_input)
{
    if (tensor != redistribution_plan_shared_buffer(plan, set, is_input)) free(tensor);
}

static void parse_benchmark_args(int argc, char **argv,
                                 const char **case_name, const char **method_name,
                                 int grid[3], int pgrid[2])
{
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--case") && i + 1 < argc)
            *case_name = argv[++i];
        else if (!strcmp(argv[i], "--method") && i + 1 < argc)
            *method_name = argv[++i];
        else if (!strcmp(argv[i], "--grid") && i + 1 < argc)
            sscanf(argv[++i], "%d,%d,%d", &grid[0], &grid[1], &grid[2]);
        else if (!strcmp(argv[i], "--pgrid") && i + 1 < argc)
            sscanf(argv[++i], "%d,%d", &pgrid[0], &pgrid[1]);
        else if (!strcmp(argv[i], "--pr") && i + 1 < argc)
            pgrid[0] = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pc") && i + 1 < argc)
            pgrid[1] = atoi(argv[++i]);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    struct RunConfig config = parse_input(argc, argv);
    if (config.help) {
        if (rank == 0) usage(stdout);
        MPI_Finalize();
        return 0;
    }

    const char *case_name = NULL, *method_name = NULL;
    int grid[3] = {0, 0, 0}, pgrid[2] = {0, 0};
    parse_benchmark_args(argc, argv, &case_name, &method_name, grid, pgrid);
    if (!case_name || !method_name || config.Nx <= 0 || config.Ny <= 0 ||
        config.Nz <= 0 || config.iterations < 1 || config.warmup < 0) {
        if (rank == 0) usage(stderr);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    long dims[3] = {config.Nx, config.Ny, config.Nz};
    redistribution_plan *plan = NULL;
    int create_error = redistribution_plan_create(MPI_COMM_WORLD, case_name,
                                                  method_name, dims, grid, pgrid,
                                                  config.rot_k, &plan);
    int any_create_error = 0;
    MPI_Allreduce(&create_error, &any_create_error, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if (any_create_error != 0) {
        if (rank == 0)
            fprintf(stderr, "invalid redistribution case, method, or process grid\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    redistribution_plan_get_grids(plan, grid, pgrid);
    config.pr = pgrid[0];
    config.pc = pgrid[1];

    /* Buffer rotation (WORKPLAN, "Cache"): rot_k sets of input and output tensors, and run i uses
     * set i mod rot_k, so that small tensors do not stay in the cache from one run to the next. This
     * covers every method; M1/M2 also rotate their staging buffers inside the plan, M3 has none. */
    const int sets = config.rot_k > 0 ? config.rot_k : 1;
    size_t input_count, output_count;
    redistribution_plan_local_counts(plan, &input_count, &output_count);
    elem_t **inputs = calloc((size_t)sets, sizeof(*inputs));
    elem_t **outputs = calloc((size_t)sets, sizeof(*outputs));
    int memory_error = !inputs || !outputs;
    for (int set = 0; !memory_error && set < sets; set++) {
        inputs[set] = alloc_tensor_set(plan, set, input_count, true);
        outputs[set] = alloc_tensor_set(plan, set, output_count, false);
        memory_error = !inputs[set] || !outputs[set];
    }
    int any_memory_error = 0;
    MPI_Allreduce(&memory_error, &any_memory_error, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
    if (any_memory_error) {
        if (rank == 0)
            fprintf(stderr, "out of memory allocating %d sets of local tensor boxes (lower --rot-k)\n", sets);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int set = 0; set < sets; set++) {
        redistribution_fill_test_data(plan, inputs[set]);
        memset(outputs[set], 0, output_count * sizeof(**outputs));   /* touch the pages */
    }

    /* Check before timing (WORKPLAN, "Correctness"): a wrong run is reported, but not timed. */
    if (redistribution_plan_exec(plan, inputs[0], outputs[0], NULL) != 0) {
        if (rank == 0) fprintf(stderr, "redistribution execution failed\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    long local_errors = redistribution_check_test_data(plan, outputs[0]);
    long total_errors = 0;
    MPI_Allreduce(&local_errors, &total_errors, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    double *times[4];
    for (int phase = 0; phase < 4; phase++)
        times[phase] = malloc((size_t)config.iterations * sizeof(double));
    int timing_memory_error = !times[0] || !times[1] || !times[2] || !times[3];
    int any_timing_memory_error = 0;
    MPI_Allreduce(&timing_memory_error, &any_timing_memory_error, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);
    if (any_timing_memory_error) {
        if (rank == 0) fprintf(stderr, "out of memory allocating timing arrays\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    for (int phase = 0; phase < 4; phase++)
        memset(times[phase], 0, (size_t)config.iterations * sizeof(double));
    for (int iteration = -config.warmup; total_errors == 0 && iteration < config.iterations;
         iteration++) {
        const int set = buffer_rotation_index(iteration, sets);
        double phase_seconds[3];
        MPI_Barrier(MPI_COMM_WORLD);
        if (redistribution_plan_exec(plan, inputs[set], outputs[set], phase_seconds) != 0) {
            if (rank == 0) fprintf(stderr, "redistribution execution failed\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        if (iteration >= 0) {
            times[0][iteration] = 1.0e6 * phase_seconds[0];
            times[1][iteration] = 1.0e6 * phase_seconds[1];
            times[2][iteration] = 1.0e6 * phase_seconds[2];
            times[3][iteration] = 1.0e6 * (phase_seconds[0] + phase_seconds[1] +
                                           phase_seconds[2]);
        }
    }

    const double *timings[4] = {times[0], times[1], times[2], times[3]};
    double medians[4], ci_low[4], ci_high[4];
    finalize_timing(&config, case_name, method_name, size, config.N, timings,
                    MPI_COMM_WORLD, medians, ci_low, ci_high);

    long local_bytes = 0, local_messages = 0;
    long max_bytes = 0, max_messages = 0;
    redistribution_plan_remote_stats(plan, &local_bytes, &local_messages);
    MPI_Reduce(&local_bytes, &max_bytes, 1, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_messages, &max_messages, 1, MPI_LONG, MPI_MAX, 0,
               MPI_COMM_WORLD);

    int nodes = count_nodes(MPI_COMM_WORLD);
    char from_grid[48], to_grid[48];
    redistribution_plan_layout_names(plan, from_grid, sizeof(from_grid),
                                      to_grid, sizeof(to_grid));
    if (rank == 0) {
        emit_csv(&config, case_name, method_name, size, config.N,
                 from_grid, to_grid, config.placement, nodes,
                 medians, ci_low, ci_high, max_bytes, max_messages,
                 total_errors == 0);
        if (total_errors != 0)
            fprintf(stderr, "verification failed: %ld incorrect elements\n", total_errors);
    }

    for (int phase = 0; phase < 4; phase++) free(times[phase]);
    for (int set = 0; set < sets && inputs && outputs; set++) {
        free_tensor_set(plan, set, inputs[set], true);
        free_tensor_set(plan, set, outputs[set], false);
    }
    free(inputs);
    free(outputs);
    redistribution_plan_destroy(plan);
    MPI_Finalize();
    return total_errors ? 2 : 0;
}
