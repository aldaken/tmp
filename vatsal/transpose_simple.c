/* transpose_simple.c  -  a beginner version of transpose_2d.c
 *
 * We have an N x N matrix split across several ranks (processes).
 *
 *   BEFORE: each rank owns some complete ROWS.
 *   AFTER:  each rank owns some complete COLUMNS.
 *
 * Every value tells you where it came from:
 *   value = row * 10 + col      so   23  means  "row 2, column 3"
 * (That's why N must be 10 or less: it keeps the printout readable.)
 *
 * Build:  mpicc -std=c99 transpose_simple.c -o transpose_simple
 * Run:    mpirun -np 2 ./transpose_simple
 *         mpirun -np 4 ./transpose_simple
 */
#include <mpi.h>
#include <stdio.h>

#define N 4   /* matrix size: try 4 or 8 */

/* Print some lines (rows or columns) owned by each rank, in rank order.
 * The barrier makes ranks take turns, so the output doesn't get mixed up. */
void print_lines(const char *title, const char *kind, int rank, int size, int R, int lines[][N])
{
    for (int r = 0; r < size; r++) {
        if (r == rank) {
            printf("rank %d %s:\n", rank, title);
            for (int i = 0; i < R; i++) {
                printf("   %s %d: ", kind, rank * R + i);
                for (int k = 0; k < N; k++)
                    printf("%3d", lines[i][k]);
                printf("\n");
            }
            fflush(stdout);
        }
        MPI_Barrier(MPI_COMM_WORLD);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   /* who am I?          */
    MPI_Comm_size(MPI_COMM_WORLD, &size);   /* how many of us?    */

    if (N % size != 0) {
        if (rank == 0) printf("N=%d must be divisible by the number of ranks (%d)\n", N, size);
        MPI_Finalize();
        return 1;
    }

    int R = N / size;   /* each rank owns R rows before, and R columns after */

    int my_rows[R][N];     /* BEFORE: my_rows[i] is global row  rank*R + i      */
    int send[size][R][R];  /* send[d] = the R x R block I will send to rank d   */
    int recv[size][R][R];  /* recv[s] = the R x R block I received from rank s  */
    int my_cols[R][N];     /* AFTER:  my_cols[j] is global column  rank*R + j   */

    /* ---- Step 1: fill my rows ------------------------------------------- */
    for (int i = 0; i < R; i++) {
        int row = rank * R + i;               /* local row i -> global row */
        for (int col = 0; col < N; col++)
            my_rows[i][col] = row * 10 + col;
    }
    print_lines("BEFORE (I own these rows)", "row   ", rank, size, R, my_rows);

    /* ---- Step 2: pack ---------------------------------------------------
     * Rank d will own columns d*R ... d*R + R-1.
     * So from each of my rows, cut out those R columns and put them in send[d]. */
    for (int d = 0; d < size; d++)
        for (int i = 0; i < R; i++)
            for (int j = 0; j < R; j++)
                send[d][i][j] = my_rows[i][d * R + j];

    /* ---- Step 3: exchange ----------------------------------------------
     * One call: every rank sends send[d] to rank d, and receives
     * the block from rank s into recv[s]. Each block has R*R numbers. */
    MPI_Alltoall(send, R * R, MPI_INT,
                 recv, R * R, MPI_INT, MPI_COMM_WORLD);

    /* ---- Step 4: unpack -------------------------------------------------
     * recv[s][i][j] came from global row  s*R + i,  and is in my column j.
     * Store it so each of my columns is one contiguous line. */
    for (int s = 0; s < size; s++)
        for (int i = 0; i < R; i++)
            for (int j = 0; j < R; j++)
                my_cols[j][s * R + i] = recv[s][i][j];

    print_lines("AFTER (I own these columns)", "column", rank, size, R, my_cols);

    /* ---- Step 5: check --------------------------------------------------
     * Column c, position row, should hold the value  row*10 + c. */
    int errors = 0;
    for (int j = 0; j < R; j++) {
        int col = rank * R + j;
        for (int row = 0; row < N; row++)
            if (my_cols[j][row] != row * 10 + col)
                errors++;
    }
    printf("rank %d: %s\n", rank, errors == 0 ? "all correct" : "WRONG values!");

    MPI_Finalize();
    return 0;
}
