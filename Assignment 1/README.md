# IE 58006 — Assignment #1: Simulated Annealing for a 20-City Euclidean TSP

Simulated annealing implemented from scratch for the 20-city Euclidean TSP of the
assignment sheet, together with the controlled experiments of Parts C and D.

**Deliverable:** [`IE58006_Assignment1_SimulatedAnnealing_Report.pdf`](IE58006_Assignment1_SimulatedAnnealing_Report.pdf) (11 pages)

Every number, table and figure in the report is produced by
[`code/run_experiments.py`](code/run_experiments.py). Nothing is typed by hand.

---

## Quick start

Install the two dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Reproduce all results, tables and figures (~8 s):

```bash
cd code && python3 run_experiments.py
```

Run the implementation check and a single baseline run:

```bash
cd code && python3 sa_tsp.py
```

Rebuild the report PDF (run `run_experiments.py` first; twice for the cross-references):

```bash
cd report && pdflatex report.tex && pdflatex report.tex
```

### Requirements

[`requirements.txt`](requirements.txt) states the Python dependencies as lower
bounds; the versions this submission was produced and verified with are:

| | version used |
|---|---|
| Python | 3.14.3 |
| numpy | 2.4.3 — array container and random number generator only |
| matplotlib | 3.10.9 — plotting only |
| pdfLaTeX | TeX Live 2026 — not a Python package; only needed to rebuild the PDF |

No optimization, TSP or simulated-annealing library is used anywhere.

---

## Layout

```
.
├── IE58006_Assignment1_SimulatedAnnealing_Report.pdf   the submitted report
├── IE58006_Assignment1_SimulatedAnnealing.pdf          the assignment sheet
├── README.md                  this file
├── requirements.txt           Python dependencies
├── .gitignore                 build artifacts only; generated results stay tracked
├── code/
│   ├── sa_tsp.py              the algorithm (5 classes, see below)
│   └── run_experiments.py     produces every result, table and figure
├── tests/                     pytest suite (unit and regression tests)
├── results/                   raw numbers (13 files: CSV, JSON, TXT)
├── figures/                   the 6 figures of the report (PDF)
└── report/
    ├── report.tex             the report source
    ├── val_*.tex              81 generated \newcommand values used in the prose
    └── tab_*.tex              8 generated table bodies
```

`report/val_*.tex` and `report/tab_*.tex` are **generated**, not edited by hand:
they are what keeps the report's numbers from drifting away from the code.

---

## The algorithm (`code/sa_tsp.py`)

One class per responsibility, each mapping to a part of the assignment:

| class | responsibility | part |
|---|---|---|
| `TSPInstance` | coordinates, rounded distance matrix, `tour_length` | B1 |
| `TwoOptNeighbourhood` | the 170 valid moves, `random_move`, four-edge `delta`, `apply` | B2 |
| `GeometricCooling` | `T_k = T0 · α^k`, cooled every 20 candidate moves | B3 |
| `SimulatedAnnealing` | `decide()` acceptance rule and the `run()` loop | B3–B4 |
| `SAResult` | the read-only outcome of one run | B5 |

`SimulatedAnnealing.run()` is a direct transcription of the eight-line SA frame;
the per-run bookkeeping (current tour, best-so-far tour, counters, trace,
history) lives in a separate `_RunState`, so the solver object carries only its
configuration and can be run repeatedly.

```python
from sa_tsp import TSPInstance, GeometricCooling, SimulatedAnnealing

instance = TSPInstance()
schedule = GeometricCooling(T0=3.0, Tmin=0.02, alpha=0.90, interval=20)
result   = SimulatedAnnealing(instance, schedule, seed=7).run()

print(f"{result.best_length:.2f}", result.n_moves)   # 40.80 960
```

**Baseline parameters (B3):** `T0 = 3.0`, `Tmin = 0.02`, `α = 0.90`, cooling every
20 candidate moves, seed 7. Parts C and D use seeds 0–9.

---

## Results at a glance

**Implementation check.** The baseline initial tour measures **94.15**, exactly the
value given in the assignment sheet.

**Part A — by hand.** Removing edges (4,1), (5,15) and adding (4,5), (1,15) gives
Δ = 2.11 + 6.26 − 4.39 − 2.83 = **+1.15**. With u = 0.65 the move is **accepted** at
T = 3 (p = 0.6816) and **rejected** at T = 0.5 (p = 0.1003). Temperatures after
20 / 100 / 200 moves: 2.7000 / 1.7715 / 1.0460.

**Part B — baseline run (seed 7).** 94.15 → **40.80** in 960 candidate moves
(48 temperature levels); 5.3 % of the proposed worsening moves were accepted.

**Part C1 — cooling factor α** (T0 = 3.0, 10 seeds):

| α | best | mean | std | candidate moves |
|---|---|---|---|---|
| 0.80 | 41.15 | 43.99 | 2.49 | 460 |
| 0.90 | 40.66 | 42.50 | 1.56 | 960 |
| 0.95 | 40.57 | 42.14 | 1.79 | 1 960 |
| 0.99 | 40.57 | **40.99** | **0.45** | 9 980 |

**Part C2 — initial temperature T₀** (α = 0.90, 10 seeds):

| T₀ | best | mean | std | candidate moves | worsening accepted |
|---|---|---|---|---|---|
| 1.0 | 40.57 | 42.58 | 1.75 | 760 | 1.4 % |
| 3.0 | 40.66 | 42.50 | 1.56 | 960 | 4.8 % |
| 6.0 | 40.57 | 42.48 | 1.56 | 1 100 | 8.7 % |

α dominates: it moves the mean by 3.00 and the spread by 2.04. T₀ barely changes
quality in these ten seeds (the three means differ by 0.10 against a std of ≈ 1.6) — it mainly
sets how permissive the search is early on.

**Part C3.** Combining the individually preferred values (T₀ = 6.0, α = 0.99) gives
mean 41.13 over 11 360 moves — but the supplementary α × T₀ grid shows this is *not*
grid-best: (T₀ = 1.0, α = 0.99) reaches mean **40.96** in 7 800 moves, 31 % less work.
Once α is large, the choice of T₀ makes little difference to quality.

**Part D.** The clear-cut case of a useful worsening move is one taken from a 2-opt
local optimum, which a pure descent can never leave. Such escapes are rare with the baseline schedule (**1** over seeds 0–9,
none on seed 7) and common with the recommended one (**11**); on seed 7 the search
leaves the locally optimal incumbent 41.71 with Δ = +0.85 (p = 0.206) and reaches
a new best of **40.80** fifty moves later. Rejecting every worsening move (same
seeds, same proposals) turns the procedure into a random-order 2-opt descent: at the
recommended setting it stalls at
mean 42.03 against SA's **41.13**, with its last improvement at iteration 536 versus
SA's 5 385.

---

## Tests

The tests need `pytest`, which is not listed in `requirements.txt`, since the report
itself does not depend on it.

```bash
python3 -m pytest
```

The suite covers the distance matrix and objective, the 2-opt move set (every
four-edge Δ against a full re-evaluation, uniformity of the move sampling), the
cooling schedule, the acceptance rule, a full replay of the baseline run with every
drawn `u`, and regression tests that recompute the numbers
in `results/` — a change that alters the report fails them.

## Reproducibility

Every run is seeded (`numpy.random.default_rng`) and the stopping rule is
deterministic (`T > Tmin`), so the whole experiment set is reproducible:

* `results/` and `report/val_*.tex`, `report/tab_*.tex` come out **byte-identical**
  across repeated runs;
* `figures/*.pdf` differ only in the creation timestamp matplotlib embeds in the
  PDF metadata — the drawn content is identical.

Both were verified by re-running the full script and diffing the output.

## Assignment constraints

* No library that implements simulated annealing or solves the TSP is used.
* No exact solver and no known optimal solution is used to guide or tune the search.
  The `accept_worsening=False` variant in Part D is a *reference curve* only; it never
  feeds back into the SA runs.
* Random seeds are fixed and stated: 7 for the baseline run, 0–9 for Parts C and D.
* Implementation choices not fixed by the assignment text are marked `CHOICE:` in the
  source and listed in Appendix A of the report.
