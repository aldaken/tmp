/*
 * slab2pencil.c — rows X01–X03 of the DPHPC redistribution plan:
 * z-slabs (1 × P grid) → x-pencils (pr × pc grid), methods M1, M2, M3.
 *
 * Global cube N × N × N, stored [z][y][x] with x contiguous.
 *
 *   Source  z-slab, rank r : z in [r·Zl, (r+1)·Zl), all y, all x.   Zl = N/P
 *           local array [Zl][N][N]
 *   Target  x-pencil, grid coords (a, b): all x,
 *           y in [a·Yp, (a+1)·Yp)  (Yp = N/pr),  z in [b·Zp, (b+1)·Zp)  (Zp = N/pc)
 *           local array [Zp][Yp][N]
 *
 * Who talks to whom: a z-part of the pencil grid holds exactly pr slabs
 * (Zp = pr·Zl), so slab rank r lies inside z-part b = r / pr and sends one
 * piece to each of the pr pencils (a, b), a = 0..pr-1. Every piece has the same
 * size, Zl·Yp·N elements. Each pencil (a, b) receives from slab ranks b·pr + j,
 * j = 0..pr-1, and that piece is ONE contiguous block of its target array, at
 * offset j·Zl·Yp·N. So: √P partners per rank, x-lines never cut (long strips),
 * and no unpack step — data is received straight into place.
 *
 * Methods (as in the plan's Experiments sheet):
 *   M1 (X01)  pack, then MPI_Alltoallv (zero counts to non-partners)
 *   M2 (X02)  pack, then Isend/Irecv to the √P partners only
 *   M3 (X03)  MPI_Alltoallw with derived datatypes, no manual pack
 *
 * Rank → pencil-grid mapping (-r):
 *   cart     rank = a·pc + b  (row-major MPI Cartesian grid with dims {pr, pc},
 *            as 2DECOMP&FFT lays out x-pencils). A slab's partners are pc
 *            ranks apart, so with block placement they sit on other nodes.
 *   grouped  rank = b·pr + a. A slab's partners are the pr consecutive ranks
 *            around it, so with block placement the exchange can stay in-node.
 *
 * Timing follows the plan's Sweep sheet: warm-up runs, then timed runs; each
 * part (pack, exchange, unpack, total) is the slowest rank's time per run;
 * output is the median with a 95% confidence interval of the median
 * (order statistics, Le Boudec; as in Hoefler & Belli, SC'15).
 *
 * Output: CSV on stdout (rank 0); lines starting with '#' are metadata.
 * Exits non-zero if any method produces wrong data.
 *
 * Usage: slab2pencil [-n N[,N...]] [-m 1,2,3] [-p pr] [-r cart|grouped]
 *                    [-s samples] [-w warmup]
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Element type: double (8 B) by default, like Personal/vatsal/src/common.h.
 * Build with -DCOMPLEX_ELEM for complex double (16 B, the plan's Sweep sheet
 * and Personal/leo/redist.c). */
#ifdef COMPLEX_ELEM
#include <complex.h>
typedef double complex elem_t;         /* 16 B */
#define ELEM_MPI MPI_C_DOUBLE_COMPLEX
#define ELEM_MAKE(v) ((double)(v) - (double)(v) * I)
#define ELEM_OK(e, v) (creal(e) == (double)(v) && cimag(e) == -(double)(v))
#else
typedef double elem_t;                 /* 8 B */
#define ELEM_MPI MPI_DOUBLE
#define ELEM_MAKE(v) ((elem_t)(v))
#define ELEM_OK(e, v) ((e) == (double)(v))
#endif

#define TAG 7
#define MAX_LIST 16

/* ------------------------------------------------------------------ plan -- */

typedef struct {
    int N, P, pr, pc, rank, grouped;
    int Zl, Yp, Zp;     /* slab depth; pencil y and z extents */
    int a, b;           /* my pencil-grid coordinates */
    size_t chunk;       /* elements per message = Zl·Yp·N */
    size_t local;       /* elements per rank = N³/P (same for slab and pencil) */
    int *dst;           /* [pr] rank receiving my slab's y-part a */
    int *src;           /* [pr] rank whose slab lands at my block j */
} plan_t;

static int rank_of(const plan_t *p, int a, int b) {
    return p->grouped ? b * p->pr + a : a * p->pc + b;
}

static void plan_init(plan_t *p, int N, int P, int pr, int rank, int grouped) {
    p->N = N; p->P = P; p->pr = pr; p->pc = P / pr; p->rank = rank;
    p->grouped = grouped;
    p->Zl = N / P; p->Yp = N / pr; p->Zp = N / p->pc;
    p->a = grouped ? rank % pr : rank / p->pc;
    p->b = grouped ? rank / pr : rank % p->pc;
    p->chunk = (size_t)p->Zl * p->Yp * N;
    p->local = (size_t)N * N * N / P;
    p->dst = malloc(sizeof(int) * pr);
    p->src = malloc(sizeof(int) * pr);
    const int my_zpart = rank / pr;   /* z-part of the pencil grid holding my slab */
    for (int a = 0; a < pr; a++) p->dst[a] = rank_of(p, a, my_zpart);
    for (int j = 0; j < pr; j++) p->src[j] = p->b * pr + j;
}

static void plan_free(plan_t *p) { free(p->dst); free(p->src); }

/* ------------------------------------------------------- data + checking -- */

static double global_val(int z, int y, int x, int N) {
    return (double)z * N * N + (double)y * N + x;    /* exact in double for N ≤ 2^17 */
}

static void fill_slab(const plan_t *p, elem_t *s) {
    const int N = p->N;
    for (int zl = 0; zl < p->Zl; zl++)
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++)
                s[((size_t)zl * N + y) * N + x] =
                    ELEM_MAKE(global_val(p->rank * p->Zl + zl, y, x, N));
}

/* Returns the number of wrong elements in my x-pencil. */
static long check_pencil(const plan_t *p, const elem_t *d) {
    const int N = p->N;
    long bad = 0;
    for (int zp = 0; zp < p->Zp; zp++)
        for (int yp = 0; yp < p->Yp; yp++)
            for (int x = 0; x < N; x++) {
                double v = global_val(p->b * p->Zp + zp, p->a * p->Yp + yp, x, N);
                if (!ELEM_OK(d[((size_t)zp * p->Yp + yp) * N + x], v)) bad++;
            }
    return bad;
}

/* ------------------------------------------------------------- methods -- */

/* M1/M2 pack: send buffer = pr pieces in y-part order, each [Zl][Yp][N]. */
static void pack(const plan_t *p, const elem_t *slab, elem_t *sbuf) {
    const size_t row = (size_t)p->Yp * p->N, plane = (size_t)p->N * p->N;
    for (int a = 0; a < p->pr; a++)
        for (int zl = 0; zl < p->Zl; zl++)
            memcpy(sbuf + ((size_t)a * p->Zl + zl) * row,
                   slab + zl * plane + a * row, row * sizeof(elem_t));
}

typedef struct {        /* per-method MPI arguments, built once per N */
    int *scount, *sdispl, *rcount, *rdispl;     /* M1, in elements */
    int *wcount, *wdispl;                       /* M3: counts 0/1, displs 0 */
    MPI_Datatype *stype, *rtype;                /* M3 */
    MPI_Request *req;                           /* M2 */
} args_t;

static void args_init(const plan_t *p, args_t *g, int need_m3) {
    const int P = p->P;
    g->scount = calloc(P, sizeof(int)); g->sdispl = calloc(P, sizeof(int));
    g->rcount = calloc(P, sizeof(int)); g->rdispl = calloc(P, sizeof(int));
    for (int a = 0; a < p->pr; a++) {
        g->scount[p->dst[a]] = (int)p->chunk;
        g->sdispl[p->dst[a]] = (int)(a * p->chunk);
    }
    for (int j = 0; j < p->pr; j++) {
        g->rcount[p->src[j]] = (int)p->chunk;
        g->rdispl[p->src[j]] = (int)(j * p->chunk);
    }
    g->req = malloc(sizeof(MPI_Request) * 2 * p->pr);
    g->wcount = g->wdispl = NULL; g->stype = g->rtype = NULL;
    if (!need_m3) return;

    /* M3: byte offsets live inside the datatypes (MPI_Aint, 64-bit), so the
     * int displacements of MPI_Alltoallw stay 0 and cannot overflow at large N. */
    g->wcount = calloc(P, sizeof(int)); g->wdispl = calloc(P, sizeof(int));
    g->stype = malloc(sizeof(MPI_Datatype) * P);
    g->rtype = malloc(sizeof(MPI_Datatype) * P);
    for (int r = 0; r < P; r++) g->stype[r] = g->rtype[r] = MPI_BYTE;
    const MPI_Aint es = sizeof(elem_t);
    const size_t row = (size_t)p->Yp * p->N, plane = (size_t)p->N * p->N;
    MPI_Aint *off = malloc(sizeof(MPI_Aint) * p->Zl);
    for (int a = 0; a < p->pr; a++) {           /* send: Zl rows, stride one plane */
        for (int zl = 0; zl < p->Zl; zl++) off[zl] = (MPI_Aint)(zl * plane + a * row) * es;
        MPI_Type_create_hindexed_block(p->Zl, (int)row, off, ELEM_MPI, &g->stype[p->dst[a]]);
        MPI_Type_commit(&g->stype[p->dst[a]]);
        g->wcount[p->dst[a]] = 1;
    }
    for (int j = 0; j < p->pr; j++) {           /* receive: one contiguous block */
        MPI_Aint o = (MPI_Aint)(j * p->chunk) * es;
        MPI_Type_create_hindexed_block(1, (int)p->chunk, &o, ELEM_MPI, &g->rtype[p->src[j]]);
        MPI_Type_commit(&g->rtype[p->src[j]]);
    }
    free(off);
}

static void args_free(const plan_t *p, args_t *g) {
    if (g->stype)
        for (int r = 0; r < p->P; r++) {
            if (g->stype[r] != MPI_BYTE) MPI_Type_free(&g->stype[r]);
            if (g->rtype[r] != MPI_BYTE) MPI_Type_free(&g->rtype[r]);
        }
    free(g->scount); free(g->sdispl); free(g->rcount); free(g->rdispl);
    free(g->wcount); free(g->wdispl); free(g->stype); free(g->rtype); free(g->req);
}

/* M3 receive counts: 1 from each of my pr sources, 0 elsewhere. */
static int *m3_rcount(const plan_t *p) {
    int *c = calloc(p->P, sizeof(int));
    for (int j = 0; j < p->pr; j++) c[p->src[j]] = 1;
    return c;
}

/* One redistribution. t[0..3] = pack, exchange, unpack, total (this rank). */
static void run_once(int m, const plan_t *p, args_t *g, const int *m3rc,
                     const elem_t *slab, elem_t *sbuf, elem_t *pencil, double t[4]) {
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    if (m != 3) pack(p, slab, sbuf);
    double t1 = MPI_Wtime();
    if (m == 1) {
        MPI_Alltoallv(sbuf, g->scount, g->sdispl, ELEM_MPI,
                      pencil, g->rcount, g->rdispl, ELEM_MPI, MPI_COMM_WORLD);
    } else if (m == 2) {
        int n = 0;
        for (int j = 0; j < p->pr; j++)
            MPI_Irecv(pencil + j * p->chunk, (int)p->chunk, ELEM_MPI, p->src[j], TAG,
                      MPI_COMM_WORLD, &g->req[n++]);
        for (int i = 0; i < p->pr; i++) {       /* staggered start: spread the load */
            int a = (p->rank + i) % p->pr;
            MPI_Isend(sbuf + a * p->chunk, (int)p->chunk, ELEM_MPI, p->dst[a], TAG,
                      MPI_COMM_WORLD, &g->req[n++]);
        }
        MPI_Waitall(n, g->req, MPI_STATUSES_IGNORE);
    } else {
        MPI_Alltoallw(slab, g->wcount, g->wdispl, g->stype,
                      pencil, m3rc, g->wdispl, g->rtype, MPI_COMM_WORLD);
    }
    double t2 = MPI_Wtime();
    /* No unpack: every incoming piece is already a contiguous block of the pencil. */
    double t3 = MPI_Wtime();
    t[0] = t1 - t0; t[1] = t2 - t1; t[2] = t3 - t2; t[3] = t3 - t0;
}

/* ---------------------------------------------------------- statistics -- */

static int cmp_double(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

/* Median and 95% CI of the median of v[0..n-1] (sorts v). */
static void median_ci(double *v, int n, double *med, double *lo, double *hi) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    *med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
    double h = 1.96 * sqrt((double)n);
    int l = (int)floor((n - h) / 2.0), u = (int)ceil(1.0 + (n + h) / 2.0);   /* 1-based */
    if (l < 1) l = 1;
    if (u > n) u = n;
    *lo = v[l - 1]; *hi = v[u - 1];
}

/* ---------------------------------------------------------------- main -- */

static int parse_list(char *s, int *out) {
    int n = 0;
    for (char *tok = strtok(s, ","); tok && n < MAX_LIST; tok = strtok(NULL, ","))
        out[n++] = atoi(tok);
    return n;
}

/* Node id of every rank (world rank of the node's first rank). */
static int *node_ids(int P) {
    MPI_Comm node;
    int me, leader;
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, me, MPI_INFO_NULL, &node);
    leader = me;
    MPI_Bcast(&leader, 1, MPI_INT, 0, node);
    MPI_Comm_free(&node);
    int *ids = malloc(sizeof(int) * P);
    MPI_Allgather(&leader, 1, MPI_INT, ids, 1, MPI_INT, MPI_COMM_WORLD);
    return ids;
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    int Ns[MAX_LIST] = {64}, nN = 1, Ms[MAX_LIST] = {1, 2, 3}, nM = 3;
    int pr = 0, grouped = 0, samples = 50, warmup = 10, opt;
    while ((opt = getopt(argc, argv, "n:m:p:r:s:w:")) != -1) {
        switch (opt) {
        case 'n': nN = parse_list(optarg, Ns); break;
        case 'm': nM = parse_list(optarg, Ms); break;
        case 'p': pr = atoi(optarg); break;
        case 'r':
            grouped = strcmp(optarg, "grouped") == 0;
            if (!grouped && strcmp(optarg, "cart") != 0) {
                if (rank == 0) fprintf(stderr, "error: -r must be cart or grouped\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            break;
        case 's': samples = atoi(optarg); break;
        case 'w': warmup = atoi(optarg); break;
        default:
            if (rank == 0)
                fprintf(stderr, "usage: %s [-n N,..] [-m 1,2,3] [-p pr] [-r cart|grouped]"
                                " [-s samples] [-w warmup]\n", argv[0]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    if (pr == 0) {                                   /* default: square grid */
        pr = (int)lround(sqrt((double)P));
        if (pr * pr != P) {
            if (rank == 0) fprintf(stderr, "error: P=%d is not a square; give -p pr\n", P);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    if (pr < 1 || P % pr != 0) {
        if (rank == 0) fprintf(stderr, "error: pr=%d must divide P=%d\n", pr, P);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    for (int i = 0; i < nM; i++)
        if (Ms[i] < 1 || Ms[i] > 3) {
            if (rank == 0) fprintf(stderr, "error: methods are 1, 2, 3\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    for (int i = 0; i < nN; i++)
        if (Ns[i] < P || Ns[i] % P != 0) {
            if (rank == 0) fprintf(stderr, "error: P=%d must divide N=%d\n", P, Ns[i]);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    int need_m3 = 0, need_pack = 0;
    for (int i = 0; i < nM; i++) { need_m3 |= Ms[i] == 3; need_pack |= Ms[i] != 3; }

    /* Messages that cross nodes: depends on the mapping, not on N. */
    int *node = node_ids(P);
    plan_t p0;
    plan_init(&p0, P, P, pr, rank, grouped);
    int my_cross = 0, my_msgs = 0;
    for (int a = 0; a < pr; a++)
        if (p0.dst[a] != rank) { my_msgs++; my_cross += node[p0.dst[a]] != node[rank]; }
    int sum[2] = {my_cross, my_msgs}, tot[2], max_msgs;
    MPI_Reduce(sum, tot, 2, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_msgs, &max_msgs, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    int nodes = 0;
    for (int r = 0; r < P; r++) nodes += node[r] == r;
    plan_free(&p0);
    free(node);

    if (rank == 0) {
        printf("# X01-X03 z-slabs (1x%d) -> x-pencils (%dx%d), map=%s, nodes=%d, elem=%zu B,"
               " samples=%d, warmup=%d, timer resolution=%.0e s\n", P, pr, P / pr,
               grouped ? "grouped" : "cart", nodes, sizeof(elem_t), samples, warmup, MPI_Wtick());
        printf("id,method,N,P,grid,map,nodes,elem_bytes,msgs_per_rank,bytes_per_rank,"
               "cross_node_frac,pack_us,exchange_us,exchange_ci_lo,exchange_ci_hi,"
               "unpack_us,total_us,total_ci_lo,total_ci_hi\n");
        fflush(stdout);
    }

    int failed = 0;
    for (int in = 0; in < nN; in++) {
        plan_t p;
        args_t g;
        plan_init(&p, Ns[in], P, pr, rank, grouped);
        args_init(&p, &g, need_m3);
        int *m3rc = need_m3 ? m3_rcount(&p) : NULL;
        elem_t *slab = malloc(p.local * sizeof(elem_t));
        elem_t *pencil = malloc(p.local * sizeof(elem_t));
        elem_t *sbuf = need_pack ? malloc(p.local * sizeof(elem_t)) : NULL;
        if (!slab || !pencil || (need_pack && !sbuf)) {
            fprintf(stderr, "rank %d: out of memory at N=%d\n", rank, p.N);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        fill_slab(&p, slab);
        double *T = malloc(sizeof(double) * 4 * (samples > 0 ? samples : 1));

        for (int im = 0; im < nM; im++) {
            const int m = Ms[im];
            double t[4], tmax[4];

            /* Correctness run (untimed) on a poisoned target. */
            memset(pencil, 0xff, p.local * sizeof(elem_t));
            run_once(m, &p, &g, m3rc, slab, sbuf, pencil, t);
            long bad = check_pencil(&p, pencil), allbad;
            MPI_Allreduce(&bad, &allbad, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
            if (allbad) {
                if (rank == 0)
                    fprintf(stderr, "FAILED: M%d, N=%d, P=%d: %ld wrong elements\n",
                            m, p.N, P, allbad);
                failed = 1;
                continue;
            }

            for (int s = -warmup; s < samples; s++) {
                run_once(m, &p, &g, m3rc, slab, sbuf, pencil, t);
                MPI_Reduce(t, tmax, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                if (rank == 0 && s >= 0)
                    for (int k = 0; k < 4; k++) T[k * samples + s] = tmax[k] * 1e6;
            }

            if (rank == 0 && samples > 0) {
                double med[4], lo[4], hi[4];
                for (int k = 0; k < 4; k++) median_ci(T + k * samples, samples, &med[k], &lo[k], &hi[k]);
                printf("X%02d,M%d,%d,%d,%dx%d,%s,%d,%zu,%d,%zu,%.3f,"
                       "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                       m, m, p.N, P, pr, P / pr, grouped ? "grouped" : "cart", nodes,
                       sizeof(elem_t), max_msgs, max_msgs * p.chunk * sizeof(elem_t),
                       tot[1] ? (double)tot[0] / tot[1] : 0.0,
                       med[0], med[1], lo[1], hi[1], med[2], med[3], lo[3], hi[3]);
                fflush(stdout);
            }
        }
        free(T); free(slab); free(pencil); free(sbuf); free(m3rc);
        args_free(&p, &g);
        plan_free(&p);
    }

    MPI_Finalize();
    return failed;
}
