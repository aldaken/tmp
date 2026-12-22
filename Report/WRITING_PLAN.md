# Report: who writes what

8 pages, hard limit, references excluded. Each person writes about what they ran, as in the
"Report section" column of [WORKPLAN.md](../WORKPLAN.md).

| Who | Section | Content | Pages |
|---|---|---|---|
| **Leo** (A) | Introduction, motivation · Experimental setup | Why distributed 3D FFTs, and why redistribution is the bottleneck. Node, sockets, compiler and flags, library versions, the single-rank baseline, the timing protocol and its exceptions for large FFTs | 0.5 + 0.5 |
| **Djordje** (B) | Our method | The redistribution engine (a case = two lists of boxes), Alltoallv, Isend/Irecv, Alltoallw, the libraries, the shared-memory window, how correctness is checked | 1.25 |
| **Maximilian** (C) | Results: redistribution · data starting on one rank | T7: slab, pencil and block cases, grids, sizes, Alltoallw fastest and why. T8: distributing from rank 0, shared memory against MPI | 1.25 |
| **Vatsal** (D) | Background · Results: our FFT, end to end from one rank | Background is already drafted in `report.tex`. T9: time per stage, slabs against pencils. T10: when distributing pays off, against 16 threads | 0.75 + 1 |
| **Saksham** (E) | Related work · Results: libraries and replication | heFFTe, 2DECOMP&FFT, COSTA, oneMKL Cluster FFT, prior work on redistribution. T11: our FFT against the libraries. T12: the copy on each socket, and when it pays off | 0.5 + 0.75 |
| **Prathamesh** (F) | Guide · Conclusions · Abstract · final edit | The decision guide (as on the guide slide), the model if it is in, conclusions, the abstract (written last), one style and length pass over everything | 0.75 + editing |

## Reviews

Everyone reads one other section before the final edit:

- Leo → Saksham
- Djordje → Maximilian
- Maximilian → Vatsal
- Vatsal → Djordje
- Saksham → Prathamesh
- Prathamesh → Leo, then the whole report

## Order

1. Leo, Djordje and Vatsal (background) first, because the results sections refer to them.
2. The results sections next.
3. Prathamesh's sections last: guide, conclusions, abstract, final edit.

## Rules for everyone

- Write only in your own section of `report.tex`, to avoid merge conflicts, and commit often.
- Use one-column plots made with the shared script, so all figures look the same.
- Every figure answers one question, and the text states the answer.
- Use the same names as in the slides: Alltoallv, Isend/Irecv, Alltoallw, slabs, pencils, blocks,
  "redistribution" (not "transpose").
- Stay within your page budget. Prathamesh cuts anything over.
