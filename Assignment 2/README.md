# IE 58006, Assignment #2. Tabu Search for a 20-City Euclidean TSP

This folder contains a Tabu Search for the 20-city Euclidean TSP of the assignment
sheet, written from scratch, together with the hand calculations of Part A and
the controlled experiments of Parts C and D.

The deliverable is [`IE58006_Assignment2_TabuSearch_Report.pdf`](IE58006_Assignment2_TabuSearch_Report.pdf) (12 pages).

[`code/run_experiments.py`](code/run_experiments.py) produces every number, table
and figure in the report. None of them is typed by hand.

---

## Quick start

Install the two dependencies.

```bash
python3 -m pip install -r requirements.txt
```

Reproduce all results, tables and figures (about 2 s).

```bash
cd code && python3 run_experiments.py
```

Run the implementation check and the baseline run.

```bash
cd code && python3 ts_tsp.py
```

Rebuild the report PDF. Run `run_experiments.py` first, and run `pdflatex` twice
so the cross-references resolve.

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```

### Requirements

| | version used | role |
|---|---|---|
| Python | 3.14.3 | |
| numpy | 2.4.3 | array container and random number generator only |
| matplotlib | 3.10.9 | plotting only |
| pdfLaTeX | TeX Live 2026 | only needed to rebuild the PDF |

No optimization, TSP or tabu-search library is used anywhere. Part D(d) reads
two CSV files from `../Assignment 1/results/` to quote the simulated-annealing
numbers.

---

## Layout

```
.
├── IE58006_Assignment2_TabuSearch_Report.pdf   the submitted report
├── IE58006_Assignment2_Tabu_Search.pdf         the assignment sheet
├── README.md / requirements.txt / pytest.ini
├── code/
│   ├── ts_tsp.py              the algorithm (one class per assignment item)
│   └── run_experiments.py     produces every result, table and figure
├── tests/                     pytest suite (65 tests)
├── results/                   raw numbers (CSV, JSON, TXT)
├── figures/                   the 7 figures of the report (PDF)
└── report/
    ├── report.tex             the report source
    ├── val_*.tex              generated \newcommand values used in the prose
    └── tab_*.tex              generated table bodies
```

## The algorithm (`code/ts_tsp.py`)

| class | responsibility | part |
|---|---|---|
| `TSPInstance` | coordinates, rounded distance matrix, `tour_length` | B1 |
| `TwoOptNeighbourhood` | the 170 moves in lexicographic order, four-edge `delta`, `apply` | B2 |
| `TabuMemory` | `allowed_from[u][v]`, the iteration from which an edge may be inserted again | B3 |
| `FixedTenure` / `RandomTenure` | tabu duration *d*, or *d* drawn uniformly from {d_min, …, d_max} per move | B3 / C2 |
| `FrequencyMemory` | `c[u][v]`, how often an edge has been inserted | C3 |
| `TabuSearch` | best admissible move, aspiration and the main loop, with `s` and `s*` kept separately | B2–B4 |
| `TSResult` | the read-only outcome of one run | B5 |

```python
from ts_tsp import TSPInstance, TabuSearch, FixedTenure, RandomTenure

instance = TSPInstance()
result = TabuSearch(instance, FixedTenure(7), lmax=100).run()
print(f"{result.best_length:.2f}", result.best_iteration)   # 40.57 48
```

The conventions are listed below. Appendix A of the report gives all of them.

- **Tenure.** An edge removed at iteration *l* with duration *d* is tabu during
  iterations *l*+1, …, *l*+*d* and may be inserted again from *l*+*d*+1 on.
  This is the Part A1(c) convention.
- **Tabu moves.** A move is tabu if *either* of the two edges it inserts is tabu.
- **Aspiration.** A tabu move is admitted when its true length is strictly
  shorter than the best-so-far.
- **Ties.** Equal scores go to the smallest (*i*, *j*) in lexicographic order.

---

## Results at a glance

**Part A.** Removing (10,3) and (2,9) and inserting (10,2) and (3,9) gives
Δ = 2.61 + 1.79 − 1.91 − 2.33 = **+0.16**, so the new length is **41.31**.
The tour *s* is a strict 2-opt local optimum, and this is its cheapest move.
Executed at iteration 12 with d = 5, the move makes its removed edges tabu
during iterations 13 to 17, and the reverse move is allowed again at iteration
**18**.

In A2 the admissible moves are M1 (through aspiration), M2 and M3. **M1** is
selected, and both the current and the best-so-far length become **41.00**.

**Part B, baseline (d = 7, 100 iterations).** The length goes from 94.15 to
**40.57**, reached at iteration 48. Iterations 1 to 12 are a steepest descent
to the local optimum 41.15 of Part A1. After that the run behaves as follows.

- 52 of the 100 selected moves are worsening.
- Aspiration is used 3 times, at iterations 12, 15 and 47.
- No tour is visited twice.

Switching aspiration off gives 40.73 at d = 7 and 41.31 at d = 10.

**C1, fixed d.**

| d | 0 | 1 | 3 | 5 | 7 | 10 | 15 | 20 |
|---|---|---|---|---|---|---|---|---|
| best | 41.15 | 41.15 | 40.57 | 40.57 | 40.57 | 40.82 | 40.82 | 40.82 |
| repeated visits | 88 | 83 | 61 | 2 | 0 | 0 | 0 | 0 |
| % moves tabu | 0 | 1.7 | 5.5 | 9.3 | 13.3 | 18.7 | 27.2 | 34.6 |

A short tenure lets the search cycle, and d = 0 alternates between 41.15 and
41.31. A long tenure over-restricts the search, which stays at 40.82 from
iteration 15 on.

**C2, random d, seeds 0 to 9.**

| range | best | mean | std |
|---|---|---|---|
| [2,5] | 40.57 | **40.570** | 0.000 |
| [5,10] | 40.57 | 40.636 | 0.099 |
| [7,14] | 40.57 | 40.768 | 0.105 |
| [10,18] | 40.66 | 40.804 | 0.051 |

**C3, frequency penalty with d = 0.** As F goes from 0 to 0.40, the results
change as follows.

- The best length improves from 41.15 to 40.82 and then to 40.57.
- The number of distinct tours rises from 13 to 71.

Frequency memory diversifies the search and partly compensates for d = 0, but
it cannot stop the first cycle and it is slow.

**Part D.**

- **Worked example.** Iteration 13 of the baseline run takes a worsening move
  (+0.88) from the local optimum 41.15. Two iterations later, aspiration
  admits a tabu move that reaches the new best 40.82. With d = 0 the search
  cycles at the same point instead.
- **Recommendation for a budget of 100 iterations.** Random d in [2,5]. All 10
  seeds reach 40.57 by iteration 22.

---

## Tests

The tests need `pytest`. It is not listed in `requirements.txt` because the
report itself does not depend on it.

```bash
python3 -m pytest
```

`tests/test_tabu_search.py` contains an independent, deliberately naive tabu
search. It re-evaluates full tours, stores removal times in a dictionary, and
takes an explicit `(score, i, j)` minimum. The solver must select exactly the
same 100 moves as this reference in each of the following cases.

- d ∈ {0, 1, 3, 7, 20}
- F ∈ {0.05, 0.40}
- a random tenure
- no aspiration
- a grid instance full of ties

`tests/test_regression.py` recomputes the numbers in `results/`, so any change
that alters the report fails the suite.

## Reproducibility

- Every fixed-tenure run is deterministic.
- The randomized runs of C2 use `numpy.random.default_rng(seed)` with seeds 0 to 9.
- Running the script twice produces byte-identical `results/`,
  `report/val_*.tex` and `report/tab_*.tex`. This was checked by diffing two
  runs.

## Assignment constraints

- No library that implements tabu search or solves the TSP is used.
- No exact solver or known optimum is used to guide or tune the search.
  Steepest descent, TS without aspiration and the d = 0 counterfactual are
  reference curves only.
- Implementation choices that the assignment text leaves open are marked
  `CHOICE` in the source. They are listed in Appendix A of the report.
