# Report: who writes what

8 pages, hard limit, references excluded. Each person writes about what they ran, as in the
"Report section" column of [WORKPLAN.md](../WORKPLAN.md).

| Who | Section | Content | Pages |
|---|---|---|---|
| **Leo** (A) | Introduction, motivation · Experimental setup | Why distributed 3D FFTs, and why redistribution is the bottleneck. Node, sockets, compiler and flags, library versions, the single-rank baseline, the timing protocol and its exceptions for large FFTs. Also the `\section{Experimental Results}` heading and its 1–2 sentence overview | 0.5 + 0.5 |
| **Djordje** (B) | Our method | The redistribution engine (a case = two lists of boxes), Alltoallv, Isend/Irecv, Alltoallw, the libraries, the shared-memory window, how correctness is checked | 1.25 |
| **Maximilian** (C) | Results: redistribution · data starting on one rank | T7: slab, pencil and block cases, grids, sizes, Alltoallw fastest and why. T8: distributing from rank 0, shared memory against MPI | 1.25 |
| **Vatsal** (D) | Background · Results: our FFT, end to end from one rank | Background is already drafted in the old `report.tex`. T9: time per stage, slabs against pencils. T10: when distributing pays off, against 16 threads | 0.75 + 1 |
| **Saksham** (E) | Related work · Results: libraries and replication | heFFTe, 2DECOMP&FFT, COSTA, oneMKL Cluster FFT, prior work on redistribution. T11: our FFT against the libraries. T12: the copy on each socket, and when it pays off | 0.5 + 0.75 |
| **Prathamesh** (F) | Guide · Conclusions · Abstract · final edit | The decision guide (as on the guide slide), the model if it is in, conclusions, the abstract (written last), one style and length pass over everything | 0.75 + editing |

## Files (Overleaf)

Each person writes only in the files that start with their name. All files are in `sections/`.

| File | Contents | Author | Reviewer | Pages |
|---|---|---|---|---|
| `prathamesh_abstract.tex` | Abstract (written last) | Prathamesh | all | – |
| `leo_introduction.tex` | Motivation, contributions | Leo | Prathamesh | 0.5 |
| `saksham_related_work.tex` | Related work, part of the introduction | Saksham | Leo | 0.5 |
| `vatsal_background.tex` | 3D FFT, layouts, slabs and pencils | Vatsal | Maximilian | 0.75 |
| `djordje_method.tex` | Engine, Alltoallv, Isend/Irecv, Alltoallw, libraries, shared memory, checks | Djordje | Vatsal | 1.25 |
| `leo_setup.tex` | `\section{Experimental Results}` + overview, then the setup | Leo | Prathamesh | 0.5 |
| `maximilian_redistribution.tex` | T7 | Maximilian | Djordje | 0.75 |
| `maximilian_one_rank.tex` | T8: distributing from rank 0 | Maximilian | Djordje | 0.5 |
| `vatsal_fft.tex` | T9: our FFT | Vatsal | Maximilian | 0.6 |
| `vatsal_end_to_end.tex` | T10: data starting on one rank | Vatsal | Maximilian | 0.4 |
| `saksham_libraries.tex` | T11 | Saksham | Leo | 0.4 |
| `saksham_replication.tex` | T12 | Saksham | Leo | 0.35 |
| `prathamesh_guide.tex` | Decision guide (and model) | Prathamesh | Saksham | 0.4 |
| `prathamesh_conclusion.tex` | Conclusions | Prathamesh | all | 0.25 |

`report.tex` contains only these `\input` lines, in this order:

```latex
\input{sections/prathamesh_abstract}
\input{sections/leo_introduction}
\input{sections/saksham_related_work}
\input{sections/vatsal_background}
\input{sections/djordje_method}
\input{sections/leo_setup}
\input{sections/maximilian_redistribution}
\input{sections/maximilian_one_rank}
\input{sections/vatsal_fft}
\input{sections/vatsal_end_to_end}
\input{sections/saksham_libraries}
\input{sections/saksham_replication}
\input{sections/prathamesh_guide}
\input{sections/prathamesh_conclusion}
```

Headings:

- Files before the results start with `\section{...}`; `leo_setup.tex` starts with `\section{Experimental Results}`.
- Files after `leo_setup.tex` start with `\subsection{...}`.
- `saksham_related_work.tex` starts with `\mypar{Related work}`, because it is part of the introduction.

Each file begins with a short header:

```latex
% -----------------------------------------------------------------
% Results: library FFTs (T11)
% Author: Saksham      Reviewer: Leo      Budget: ~0.4 page
% Labels: sec:saksham-*, fig:saksham-*, tab:saksham-*
% -----------------------------------------------------------------
\subsection{Our FFT against the libraries}\label{sec:saksham-lib}
```

## Reviews

Everyone reads one other person's files before the final edit:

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

- Write only in your own files. For someone else's file, use Overleaf comments or track changes.
- Start every label with your name: `sec:vatsal-...`, `fig:vatsal-...`, `tab:vatsal-...`.
- Put your figures in `figures/<your name>/`.
- Use one-column plots (`width=\columnwidth`) made with the shared script, so all figures look the same.
- Every figure answers one question, and the text states the answer.
- Add references to the shared `bibl_conf.bib`; search it first so nobody adds the same entry twice.
- Use the same names as in the slides: Alltoallv, Isend/Irecv, Alltoallw, slabs, pencils, blocks,
  "redistribution" (not "transpose").
- Stay within your page budget. Prathamesh cuts anything over.
