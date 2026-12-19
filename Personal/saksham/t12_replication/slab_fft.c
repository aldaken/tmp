/*
 * T12, FFT part: a 3D complex forward FFT on slabs, normal and with one copy of the input per socket.
 *
 *   mpirun -np P slab_fft -N n [--Nx --Ny --Nz] [--split both|x_yz|xy_z] [options]
 *
 * One transpose (Source/) between two local stages (sequential oneMKL). Two ways to split the FFT:
 *   x_yz   x-FFTs on z-slabs  -> transpose to x-slabs -> y- and z-FFTs
 *   xy_z   x- and y-FFTs on z-slabs -> transpose to y-slabs -> z-FFTs   (the layouts of fft/)
 *
 * Three versions of each, all with the same result (slabs over all P ranks):
 *   partitioned  the input is split over all P ranks; the transpose crosses the sockets
 *   shared       every socket holds the whole input, split over its P/2 ranks. Both sockets do the
 *                FFTs of the first stage on their own copy (redundant: every one is done twice), the
 *                transpose then stays on the socket (shared_plan_create), the second stage is done once
 *   copy+shared  starts from the partitioned input: the copy is made first
 *
 * Input and check as in fft/fft_bench.c: a plane wave, whose FFT is Nx*Ny*Nz at one point and 0
 * elsewhere. Every version is checked before it is timed; a wrong one gets correct=NO and no time.
 * Sockets: as in replicate.c (halves placement, checked).
 *
 * Output: common.h's CSV (case fft_slab_fwd, method ours-<split>-<method>-<version>); pack, exchange and
 * unpack are those of the transpose (plus those of the copy). --stages FILE adds one line per version
 * with the time of each step: copy, first stage, transpose, second stage.
 */
#include "replication.h"

#include <complex.h>
#include <math.h>
#include <mkl_dfti.h>

static void dfti(MKL_LONG status, const char *what)
{
    if (status && !DftiErrorClass(status, DFTI_NO_ERROR)) {
        fprintf(stderr, "oneMKL FFT: %s failed: %s\n", what, DftiErrorMessage(status));
        MPI_Abort(MPI_COMM_WORLD, 3);
    }
}

/* `howmany` forward FFTs over `dims` axes. len and stride: slowest axis first. */
static DFTI_DESCRIPTOR_HANDLE make_fft(int dims, const long len[2], const long stride[2], long howmany,
                                       long distance, int in_place)
{
    DFTI_DESCRIPTOR_HANDLE h;
    MKL_LONG n[2] = {len[0], len[1]}, s[3] = {0, stride[0], stride[1]};
    if (dims == 1) dfti(DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 1, n[0]), "create");
    else           dfti(DftiCreateDescriptor(&h, DFTI_DOUBLE, DFTI_COMPLEX, 2, n), "create");
    dfti(DftiSetValue(h, DFTI_PLACEMENT, in_place ? DFTI_INPLACE : DFTI_NOT_INPLACE), "placement");
    dfti(DftiSetValue(h, DFTI_FWD_STRIDES, s), "input strides");
    dfti(DftiSetValue(h, DFTI_BWD_STRIDES, s), "output strides");
    dfti(DftiSetValue(h, DFTI_NUMBER_OF_TRANSFORMS, (MKL_LONG)howmany), "number of transforms");
    dfti(DftiSetValue(h, DFTI_FWD_DISTANCE, (MKL_LONG)distance), "input distance");
    dfti(DftiSetValue(h, DFTI_BWD_DISTANCE, (MKL_LONG)distance), "output distance");
    dfti(DftiCommitDescriptor(h), "commit");
    return h;
}

/* First stage on a z-slab (x fastest, then y, then z), not in place: the input is kept. */
static DFTI_DESCRIPTOR_HANDLE first_stage(int xy, redistribution_box b)
{
    const long nx = b.x1 - b.x0, ny = b.y1 - b.y0, nz = b.z1 - b.z0;
    if (xy) return make_fft(2, (long[2]){ny, nx}, (long[2]){nx, 1}, nz, nx * ny, 0);
    return make_fft(1, (long[2]){nx, 0}, (long[2]){1, 0}, ny * nz, nx, 0);
}

/* Second stage, in place: z on a y-slab (xy_z), or y and z on an x-slab (x_yz). */
static DFTI_DESCRIPTOR_HANDLE second_stage(int xy, redistribution_box b)
{
    const long nx = b.x1 - b.x0, ny = b.y1 - b.y0, nz = b.z1 - b.z0;
    if (xy) return make_fft(1, (long[2]){nz, 0}, (long[2]){nx * ny, 0}, nx * ny, 1, 1);
    return make_fft(2, (long[2]){nz, ny}, (long[2]){nx * ny, nx}, nx, 1, 1);
}

/* ------------------------------------------------------------ input, check */

static const long WAVE[3] = {1, 2, 3};

static elem_t wave(const long d[3], long x, long y, long z)
{
    const double ph = (double)((WAVE[0] * x) % d[0]) / (double)d[0] +
                      (double)((WAVE[1] * y) % d[1]) / (double)d[1] +
                      (double)((WAVE[2] * z) % d[2]) / (double)d[2];
    return cexp(2.0 * 3.14159265358979323846 * I * ph);
}

static void fill_wave(const long d[3], redistribution_box b, elem_t *a)
{
    size_t i = 0;
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++) a[i++] = wave(d, x, y, z);
}

static double wave_fft_error(const long d[3], redistribution_box b, const elem_t *a)
{
    const double total = (double)d[0] * d[1] * d[2];
    double err = 0;
    size_t i = 0;
    for (long z = b.z0; z < b.z1; z++)
        for (long y = b.y0; y < b.y1; y++)
            for (long x = b.x0; x < b.x1; x++, i++) {
                const int peak = x == WAVE[0] && y == WAVE[1] && z == WAVE[2];
                const double e = cabs(a[i] - (peak ? total : 0.0));
                if (!(e <= err)) err = e;   /* also catches NaN */
            }
    return err;
}

static elem_t **buffer_sets(int sets, size_t n)
{
    elem_t **b = malloc((size_t)sets * sizeof(*b));
    int bad = b == NULL;
    for (int s = 0; !bad && s < sets; s++) {
        b[s] = malloc((n ? n : 1) * sizeof(elem_t));
        bad = b[s] == NULL;
        if (!bad) memset(b[s], 0, n * sizeof(elem_t));
    }
    if (bad) {
        fprintf(stderr, "out of memory for %d buffer sets (lower --rot-k)\n", sets);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return b;
}

static void free_sets(elem_t **b, int sets)
{
    for (int s = 0; s < sets; s++) free(b[s]);
    free(b);
}

/* ------------------------------------------------------------------- main */

enum { V_PART, V_SHARED, V_COPY_SHARED, NVERSIONS };
static const char *version_names[NVERSIONS] = {"partitioned", "shared", "copy+shared"};
enum { S_COPY, S_FFT1, S_TRANSPOSE, S_FFT2, NSTAGES };

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    struct RunConfig config = parse_input(argc, argv);
    const char *method = "alltoallv", *split = "both", *stages_file = NULL;
    int socket_check = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--method") && i + 1 < argc) method = argv[++i];
        else if (!strcmp(argv[i], "--split") && i + 1 < argc) split = argv[++i];
        else if (!strcmp(argv[i], "--stages") && i + 1 < argc) stages_file = argv[++i];
        else if (!strcmp(argv[i], "--no-socket-check")) socket_check = 0;
    }
    const long dims[3] = {config.Nx, config.Ny, config.Nz};
    config.N = lround(cbrt((double)dims[0] * dims[1] * dims[2]));   /* as fft/fft_bench.c */
    const int split_ok = !strcmp(split, "both") || !strcmp(split, "x_yz") || !strcmp(split, "xy_z");
    if (config.help || !split_ok || P < 2 || P % 2 || dims[0] < 4 || dims[1] < 4 || dims[2] < 4 ||
        config.iterations < 1 || config.warmup < 0) {
        if (rank == 0)
            fprintf(stderr, "usage: slab_fft -N n [--Nx --Ny --Nz] [--split both|x_yz|xy_z] "
                            "[--method alltoallv|p2p|alltoallw]\n"
                            "       [--stages FILE] [--no-socket-check] [common.h options]; P even\n");
        MPI_Finalize();
        return config.help ? 0 : 1;
    }
    const int group = rank < P / 2 ? 0 : 1;
    if (socket_check && !sockets_match(MPI_COMM_WORLD, group)) {
        if (rank == 0)
            fprintf(stderr, "the two halves of the ranks are not on two different sockets: use the halves "
                            "placement, or --no-socket-check for a local test\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Comm socket_comm;
    MPI_Comm_split(MPI_COMM_WORLD, group, rank, &socket_comm);
    const int sets = config.rot_k, iters = config.iterations, nodes = count_nodes(MPI_COMM_WORLD);
    const double tol = 1e-9 * (double)dims[0] * dims[1] * dims[2];
    int wrong = 0;

    for (int xy = 0; xy < 2; xy++) {
        const char *split_name = xy ? "xy_z" : "x_yz";
        if (strcmp(split, "both") && strcmp(split, split_name)) continue;

        /* ---- transposes */
        const char *case_name = xy ? "slab_zy" : "slab_zx";
        const int grid[3] = {0, 0, 0}, pgrid[2] = {0, 0};
        redistribution_plan *part = NULL, *rep = NULL, *shared = NULL;
        int bad = redistribution_plan_create(MPI_COMM_WORLD, case_name, method, dims, grid, pgrid, sets, &part) != 0;
        bad |= redistribution_plan_create(socket_comm, case_name, method, dims, grid, pgrid, 1, &rep) != 0;
        if (redist_any_rank_failed(MPI_COMM_WORLD, bad) || part->method == METHOD_LIBRARY) {
            if (rank == 0) fprintf(stderr, "invalid method, or the shape cannot be cut into %d slabs\n", P);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        shared = shared_plan_create(socket_comm, part, rep, sets);
        redistribution_box part_in_box, rep_in_box, out_box;
        redistribution_plan_local_boxes(part, &part_in_box, &out_box);
        redistribution_plan_local_boxes(rep, &rep_in_box, NULL);
        copy_plan cp;
        bad = shared == NULL || copy_plan_create(MPI_COMM_WORLD, part_in_box, rep_in_box, &cp) != 0;
        if (redist_any_rank_failed(MPI_COMM_WORLD, bad)) {
            if (rank == 0) fprintf(stderr, "could not create the plans for the copies\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        redistribution_plan_destroy(rep);   /* only its source layout was needed */

        /* ---- local FFTs and buffers */
        DFTI_DESCRIPTOR_HANDLE fft1_part = first_stage(xy, part_in_box);
        DFTI_DESCRIPTOR_HANDLE fft1_rep = first_stage(xy, rep_in_box);
        DFTI_DESCRIPTOR_HANDLE fft2 = second_stage(xy, out_box);
        const size_t n_part = (size_t)box_elements(part_in_box), n_rep = (size_t)box_elements(rep_in_box);
        const size_t n_out = (size_t)box_elements(out_box);
        elem_t **part_in = buffer_sets(sets, n_part), **rep_in = buffer_sets(sets, n_rep);
        elem_t **work = buffer_sets(sets, n_rep), **out = buffer_sets(sets, n_out);
        for (int s = 0; s < sets; s++) {
            fill_wave(dims, part_in_box, part_in[s]);
            fill_wave(dims, rep_in_box, rep_in[s]);
        }
        double *t[4], *st[NSTAGES];
        for (int k = 0; k < 4; k++) t[k] = calloc((size_t)iters, sizeof(double));
        for (int k = 0; k < NSTAGES; k++) st[k] = calloc((size_t)iters, sizeof(double));

        for (int v = 0; v < NVERSIONS; v++) {
            redistribution_plan *plan = v == V_PART ? part : shared;
            DFTI_DESCRIPTOR_HANDLE fft1 = v == V_PART ? fft1_part : fft1_rep;
            int correct = 0;
            /* it = -warmup - 1 is the check, before the warm-up and timed runs */
            for (int it = -config.warmup - 1; it < iters; it++) {
                const int checking = it == -config.warmup - 1;
                const int s = checking ? 0 : buffer_rotation_index(it, sets);
                if (checking) {
                    memset(out[0], 0, n_out * sizeof(elem_t));
                    /* copy+shared must work from the copy it makes itself */
                    if (v == V_COPY_SHARED) memset(rep_in[0], 0, n_rep * sizeof(elem_t));
                }
                double c[3] = {0, 0, 0}, x[3] = {0, 0, 0};
                MPI_Barrier(MPI_COMM_WORLD);
                const double t0 = MPI_Wtime();
                if (v == V_COPY_SHARED) copy_plan_exec(&cp, part_in[s], rep_in[s], c);
                const double t1 = MPI_Wtime();
                dfti(DftiComputeForward(fft1, v == V_PART ? part_in[s] : rep_in[s], work[s]), "first stage");
                const double t2 = MPI_Wtime();
                redistribution_plan_exec(plan, work[s], out[s], x);
                const double t3 = MPI_Wtime();
                dfti(DftiComputeForward(fft2, out[s]), "second stage");
                const double t4 = MPI_Wtime();
                if (checking) {
                    double err = wave_fft_error(dims, out_box, out[0]), max_err;
                    MPI_Allreduce(&err, &max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
                    correct = max_err < tol;
                    if (rank == 0 && (config.verbose || !correct))
                        printf("[check] %s %s: error %.2e (limit %.2e): %s\n", split_name, version_names[v],
                               max_err, tol, correct ? "ok" : "WRONG");
                    if (!correct) { wrong = 1; break; }
                } else if (it >= 0) {
                    for (int k = 0; k < 3; k++) t[k][it] = 1e6 * (c[k] + x[k]);
                    t[3][it] = 1e6 * (t4 - t0);
                    st[S_COPY][it] = 1e6 * (t1 - t0);
                    st[S_FFT1][it] = 1e6 * (t2 - t1);
                    st[S_TRANSPOSE][it] = 1e6 * (t3 - t2);
                    st[S_FFT2][it] = 1e6 * (t4 - t3);
                }
            }
            if (!correct)
                for (int k = 0; k < 4; k++) memset(t[k], 0, (size_t)iters * sizeof(double));

            /* ---- output */
            char name[96], from[48], to[48];
            snprintf(name, sizeof name, "ours-%s-%s-%s", split_name, method, version_names[v]);
            if (v == V_SHARED) snprintf(from, sizeof from, "2xzslab-%d", P / 2);
            else               snprintf(from, sizeof from, "zslab-%d", P);
            snprintf(to, sizeof to, "%s-%d", xy ? "yslab" : "xslab", P);
            long mine[2], most[2];
            redistribution_plan_remote_stats(plan, &mine[0], &mine[1]);
            if (v == V_COPY_SHARED) { mine[0] += cp.remote_bytes; mine[1] += cp.remote_messages; }
            MPI_Reduce(mine, most, 2, MPI_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
            config.pr = 1;
            config.pc = P;
            double med[4] = {0}, lo[4] = {0}, hi[4] = {0};
            const double *times[4] = {t[0], t[1], t[2], t[3]};
            finalize_timing(&config, "fft_slab_fwd", name, P, config.N, times, MPI_COMM_WORLD, med, lo, hi);
            double stage_med[NSTAGES] = {0};
            for (int k = 0; k < NSTAGES; k++) {
                double *slowest = malloc((size_t)iters * sizeof(double)), l, h;
                MPI_Reduce(st[k], slowest, iters, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                if (rank == 0) median_ci(slowest, iters, &stage_med[k], &l, &h);
                free(slowest);
            }
            if (rank == 0) {
                emit_csv(&config, "fft_slab_fwd", name, P, config.N, from, to, config.placement, nodes,
                         med, lo, hi, most[0], most[1], correct);
                FILE *f = correct && stages_file ? fopen(stages_file, "a") : NULL;
                if (f) {
                    const char *job = getenv("SLURM_JOB_ID");
                    if (fseek(f, 0, SEEK_END) == 0 && ftell(f) == 0)
                        fprintf(f, "split,method,version,P,Nx,Ny,Nz,iters,copy_us,first_stage_us,transpose_us,"
                                   "second_stage_us,total_us,job\n");
                    fprintf(f, "%s,%s,%s,%d,%ld,%ld,%ld,%d,%.1f,%.1f,%.1f,%.1f,%.1f,%s\n", split_name, method,
                            version_names[v], P, dims[0], dims[1], dims[2], iters, stage_med[S_COPY],
                            stage_med[S_FFT1], stage_med[S_TRANSPOSE], stage_med[S_FFT2], med[3], job ? job : "");
                    fclose(f);
                }
            }
        }

        for (int k = 0; k < 4; k++) free(t[k]);
        for (int k = 0; k < NSTAGES; k++) free(st[k]);
        free_sets(part_in, sets);
        free_sets(rep_in, sets);
        free_sets(work, sets);
        free_sets(out, sets);
        DftiFreeDescriptor(&fft1_part);
        DftiFreeDescriptor(&fft1_rep);
        DftiFreeDescriptor(&fft2);
        copy_plan_destroy(&cp);
        redistribution_plan_destroy(shared);
        redistribution_plan_destroy(part);
    }
    MPI_Comm_free(&socket_comm);
    MPI_Finalize();
    return wrong ? 2 : 0;
}
