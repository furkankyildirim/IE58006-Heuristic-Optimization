# IE 58006, Assignment #3. Genetic Algorithm for a 20-City Euclidean TSP

This folder contains a genetic algorithm for the 20-city Euclidean TSP of the
assignment sheet, written from scratch, together with the hand calculations of
Part A and the controlled experiments of Parts C and D.

The deliverable is [`IE58006_Assignment3_GeneticAlgorithm_Report.pdf`](IE58006_Assignment3_GeneticAlgorithm_Report.pdf) (12 pages).

[`code/run_experiments.py`](code/run_experiments.py) produces every number, table
and figure in the report. None of them is typed by hand.

---

## Quick start

Install the two dependencies.

```bash
python3 -m pip install -r requirements.txt
```

Reproduce all results, tables and figures (about one minute on all CPU cores).

```bash
cd code && python3 run_experiments.py
```

Run the implementation check and the baseline run.

```bash
cd code && python3 ga_tsp.py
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

No optimization, TSP or genetic-algorithm library is used anywhere. Part D reads
CSV files from `../Assignment 1/results/` and `../Assignment 2/results/` to quote
the earlier results.

---

## Layout

```
.
├── IE58006_Assignment3_GeneticAlgorithm_Report.pdf   the submitted report
├── IE58006_Assignment3_Genetic_Algorithm.pdf         the assignment sheet
├── README.md / requirements.txt / pytest.ini
├── code/
│   ├── ga_tsp.py              the algorithm (one class or function per assignment item)
│   └── run_experiments.py     produces every result, table and figure
├── tests/                     pytest suite (87 tests)
├── results/                   raw numbers (CSV, JSON, TXT)
├── figures/                   the 5 figures of the report (PDF)
└── report/
    ├── report.tex             the report source
    ├── val_*.tex              generated \newcommand values used in the prose
    └── tab_*.tex              generated table bodies
```

## The algorithm (`code/ga_tsp.py`)

| class or function | responsibility | part |
|---|---|---|
| `TSPInstance` | coordinates, distance matrix built once, lengths in exact hundredths | B1 |
| `RankSelection` | weights w_r = (mu − r + 1)^p, roulette wheel in rank order | A1, B2 |
| `order_crossover` | OX, segment first, scan of P2 after its last city, rotation to city 0 | A2, B2 |
| `swap_mutation` | swap of two non-zero positions | A2, B2 |
| `EvaluationBudget` | counts evaluations and refuses to exceed B | common protocol |
| `ElitistSurvival` | (mu + lambda), best mu of parents and children | B2 |
| `DistinctCycleSurvival` | best representative of each distinct cycle, fills if needed | C2 |
| `TwoOptNeighbourhood` / `PeriodicTwoOpt` | 170 moves, one best-improvement step on every fifth child | C3 |
| `GeneticAlgorithm` | the generational loop | B2, B3 |
| `GAResult` | the read-only outcome of one run | B3 |

```python
from ga_tsp import TSPInstance, GeneticAlgorithm, DistinctCycleSurvival

instance = TSPInstance()
result = GeneticAlgorithm(instance, seed=0).run()             # mu = 30, p_c = 0.9, p_m = 0.1
print(f"{result.best_length:.2f}", result.n_evaluations)      # 42.62 12000

result = GeneticAlgorithm(instance, mu=60, pm=0.30, seed=13,
                          survival=DistinctCycleSurvival()).run()
print(f"{result.best_length:.2f}")                            # 40.57
```

The conventions are listed below. Appendix A of the report gives all of them.

- **Lengths.** Every distance has two decimals, so lengths are stored as integers
  in hundredths. Ties are therefore exact.
- **Ties.** Individuals are sorted by length, then by the permutation in
  lexicographic order, then by input order (a stable sort).
- **Roulette wheel.** It is laid out in rank order, and rank r owns
  [W_{r−1}/W, W_r/W).
- **Random draws per child.** u for parent 1, u for parent 2, u for crossover,
  two cut positions if OX is applied, u for mutation, two swap positions if mutated.
- **Budget.** Initial tours and children cost one evaluation each, a 2-opt scan
  costs 170. The last partial batch goes through survival like a full one.

---

## Results at a glance

**Part A.** With p = 2 the probabilities are 16/30, 9/30, 4/30 and 1/30, and the
draws 0.38 and 0.86 select the tours of length **81.30** and **94.15**. With p = 1
they become 0.4, 0.3, 0.2 and 0.1 and the same parents are selected, but the
selection pressure falls (best-to-worst weight ratio 16 to 4). The OX child is
[0, 11, 5, 13, 16, 14, 15, 10, 1, 4, 17, 7, 3, 9, 2, 6, 8, 18, 19, 12] with length
**100.16**, and the swap of positions 3 and 12 gives **105.77** (Δ = +5.61).

**Part B, baseline (mu = 30, seed 0).** The best length goes from 85.96 in the
initial population to **42.62** after exactly 12,000 evaluations (30 + 11,970
children in 399 generations). The population is a single cycle after 900
evaluations, and the best-so-far last improves at 9,059. The audit re-checks
12,031 stored lengths.

**C1, joint tuning (seeds 0 to 9).** Mean final best length.

| | p_m = 0 | p_m = 0.10 | p_m = 0.30 |
|---|---|---|---|
| mu = 10 | 76.933 | 47.815 | 46.857 |
| mu = 30 | 56.876 | 44.465 | 45.974 |
| mu = 60 | 51.012 | 43.704 | **41.909** |

Every one of the 90 runs ends with a single cycle. The selected setting is
mu = 60, p_m = 0.30.

**C2 and C3, frozen setting (seeds 10 to 19).**

| variant | best | mean | std | final D | unique | offspring | 2-opt scans |
|---|---|---|---|---|---|---|---|
| plain GA | 40.66 | 42.392 | 1.448 | 0.000 | 1 | 11,940 | 0 |
| distinct-cycle GA | 40.57 | **41.533** | 0.985 | 0.302 | 60 | 11,940 | 0 |
| memetic GA | 51.52 | 57.762 | 3.196 | 0.687 | 50 | 380 | 68 |

Rejecting clones wins on 8 of 10 seeds (sign test p = 0.109). The memetic GA
spends 96% of the budget on 2-opt scans and loses on all 10 seeds.

**Robustness check (seeds 100 to 599, outside the protocol).** After every
decision was taken, all nine C1 settings and the two other variants at the
selected setting were rerun on 500 extra seeds (5,500 runs). None of the
decisions changes.

| configuration | mean, 500 seeds | ±95% |
|---|---|---|
| plain GA, mu = 60, p_m = 0.30 (selected) | 43.541 | 0.174 |
| plain GA, mu = 60, p_m = 0.10 (runner-up) | 43.722 | 0.191 |
| distinct-cycle GA, mu = 60, p_m = 0.30 | **40.989** | 0.067 |
| memetic GA, mu = 60, p_m = 0.30 | 56.925 | 0.244 |

- The selected setting is also the best on the extra seeds, but only by 0.181
  (sign test p = 0.261). The C1 rule applied to 50 blocks of ten seeds picks it
  29 times and the runner-up 20 times.
- Rejecting clones wins on 447 of the 500 seeds and loses on 40 (p < 1e-87), so
  the C2 conclusion holds beyond the ten held-out seeds.
- The memetic GA loses on all 500 seeds.

**Part D.** The recommendation is the distinct-cycle GA with mu = 60 and
p_m = 0.30. The comparison with simulated annealing and tabu search is
descriptive only, because the budgets, the cost of an evaluation and the
starting points differ.

---

## Tests

The tests need `pytest`. It is not listed in `requirements.txt` because the
report itself does not depend on it.

```bash
python3 -m pytest
```

`tests/test_ga.py` contains an independent, deliberately naive GA. It uses float
lengths rounded to two decimals, an explicit (length, permutation, input index)
sort key, a linear scan of the roulette wheel, an OX written as a plain walk and
a 2-opt scan that re-evaluates every neighbour in full. The solver must end with
exactly the same population as this reference for the plain, the distinct-cycle
and the memetic GA.

`tests/test_regression.py` recomputes the numbers in `results/`, so any change
that alters the report fails the suite.

## Reproducibility

- Every run uses `numpy.random.default_rng(seed)`, with seed 0 for the baseline,
  seeds 0 to 9 for C1, seeds 10 to 19 for C2 and C3, and seeds 100 to 599 for
  the robustness check of Part D (c) only.
- The robustness check runs in a `multiprocessing.Pool`. Each run is
  independent and seeded, so the results do not depend on the number of
  processes.
- Running the script twice gives identical `results/`, `report/val_*.tex` and
  `report/tab_*.tex` except for the runtimes. This was checked by diffing two runs.
- Runtimes are wall-clock times on an Apple M2 Pro and exclude the diagnostics.

## Assignment constraints

- No library that implements a genetic algorithm or solves the TSP is used.
- No exact solver or known optimum is used to guide or tune the search. The
  2-opt checks of final tours, the clone counts and the collapse times are
  diagnostics only.
- The budget of 12,000 evaluations is enforced by `EvaluationBudget`, which
  raises an error rather than overspend, and every run ends at exactly 12,000.
- Implementation choices that the assignment text leaves open are marked
  `CHOICE` in the source. They are listed in Appendix A of the report.
