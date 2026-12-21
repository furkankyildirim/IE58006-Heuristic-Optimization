"""
IE 58006 -- Assignment #3: reproduce every number, table and figure of the report.

    python3 run_experiments.py

Writes
    ../results/*.csv, *.json, *.txt   raw numbers
    ../report/tab_*.tex               LaTeX table bodies included by the report
    ../report/val_*.tex               LaTeX macros holding every number in the prose
    ../figures/*.pdf                  figures
Nothing in the report is typed by hand; every value comes from this script.
Only the runtimes change from one execution to the next.
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from ga_tsp import (
    BASELINE_TOUR, BUDGET, CITY_COORDS, LS_EVERY, MU_BASELINE, PC_BASELINE, PM_BASELINE,
    DistinctCycleSurvival, GeneticAlgorithm, PeriodicTwoOpt, RankSelection, TSPInstance,
    TwoOptNeighbourhood, edge_distance, edge_set, order_crossover, population_diversity,
    swap_mutation, unique_cycles,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")
REPORT = os.path.join(HERE, "..", "report")
A1_RESULTS = os.path.join(HERE, "..", "..", "Assignment 1", "results")
A2_RESULTS = os.path.join(HERE, "..", "..", "Assignment 2", "results")
for _d in (RESULTS, FIGURES, REPORT):
    os.makedirs(_d, exist_ok=True)

MUS = [10, 30, 60]                                   # C1
PMS = [0.0, 0.10, 0.30]                              # C1
TUNE_SEEDS = list(range(10))                         # C1: seeds 0, ..., 9
TEST_SEEDS = list(range(10, 20))                     # C2, C3: seeds 10, ..., 19
EXTRA_SEEDS = list(range(100, 600))                  # Part D (c): robustness check only
BLOCK = len(TUNE_SEEDS)                              # one C1-sized tuning = 10 seeds
CHECKPOINTS = list(range(500, BUDGET + 1, 500))      # C3: 500, 1000, ..., 12000
VARIANTS = ("plain", "distinct", "memetic")
VARIANT_LABEL = {"plain": "plain GA", "distinct": "distinct-cycle GA (C2)",
                 "memetic": "memetic GA (C3)"}

INSTANCE = TSPInstance()
D = INSTANCE.D
NB = TwoOptNeighbourhood(INSTANCE)

# Matplotlib: keep every figure readable in print.
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})

# The first three categorical slots of a colour-blind-validated palette, used in
# fixed order (they validate for every pair), plus a neutral reference grey.
C1_, C2_, C3_, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"
VARIANT_COLOR = {"plain": C1_, "distinct": C2_, "memetic": C3_}
PM_COLOR = {0.0: C1_, 0.10: C2_, 0.30: C3_}
# Sequential single-hue ramps for the two heatmaps (light = small, dark = large).
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list(
    "oranges", ["#fde3d3", "#f7b48f", "#f47230", "#c4521b", "#8a3610"])


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def write_csv(name, fieldnames, rows):
    """Write one result table to `results/`.

    Args:
        name: File name, e.g. "c1_summary.csv".
        fieldnames: Column names, in the order they should appear.
        rows: One dict per row, keyed by `fieldnames`.

    Returns:
        None. The file is written and its path is printed.
    """
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, HERE)}")


def write_tex(name, body):
    r"""Write a LaTeX fragment that the report pulls in.

    Table bodies end with a commented newline: \input inside a tabular would
    otherwise turn the file's final newline into a space, and \bottomrule would
    then no longer follow \\ directly ("Misplaced \noalign").

    Args:
        name: File name under `report/`, e.g. "tab_c1.tex" or "val_a.tex".
        body: The fragment's contents.

    Returns:
        None. The file is written and its path is printed.
    """
    if name.startswith("tab_"):
        body = body.rstrip("\n") + "%\n"
    path = os.path.join(REPORT, name)
    with open(path, "w") as fh:
        fh.write(body)
    print(f"  wrote {os.path.relpath(path, HERE)}")


def macros(pairs):
    r"""Render (name, value) pairs as \newcommand lines.

    Args:
        pairs: Iterable of (macro name without backslash, already formatted value).

    Returns:
        The LaTeX source, one \newcommand per line.
    """
    return "".join(r"\newcommand{\%s}{%s}" % (k, v) + "\n" for k, v in pairs)


def fmt(x, nd=2):
    """Format a number for a table cell.

    Args:
        x: The value to format, or None.
        nd: Number of decimals.

    Returns:
        The value with `nd` decimals, or "--" for None and NaN.
    """
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def sgn(x, nd=2):
    """Returns: `x` with an explicit sign, e.g. +0.16 or -0.85."""
    return f"{x:+.{nd}f}"


def thousands(k):
    r"""Returns: An integer with LaTeX thin spaces as thousands separators."""
    return f"{int(k):,}".replace(",", "\\,")


def stats(values):
    """Summarise the final best lengths of a set of runs.

    Args:
        values: The per-seed final best lengths.

    Returns:
        A tuple (min, mean, std, max); "std" is the sample standard deviation
        (ddof = 1), since the ten seeds are a sample of runs.
    """
    a = np.asarray(values, dtype=float)
    return float(a.min()), float(a.mean()), float(a.std(ddof=1)), float(a.max())


def tour_str(tour):
    """Returns: The tour's cities separated by commas, with the return to the
    first city appended."""
    return ", ".join(str(c) for c in tour) + f", {tour[0]}"


def list_str(seq):
    """Returns: The items of `seq` separated by commas."""
    return ", ".join(str(c) for c in seq)


def edge_str(e):
    """Returns: An edge written as (u,v)."""
    return f"({e[0]},{e[1]})"


def ga(mu=MU_BASELINE, pm=PM_BASELINE, seed=0, variant="plain", **kw):
    """Perform one GA run on the assignment instance.

    Args:
        mu: Population size.
        pm: Mutation probability.
        seed: Seed of the run's generator.
        variant: "plain" (elitist survival), "distinct" (C2 survival) or
            "memetic" (elitist survival plus the C3 local search).
        **kw: Forwarded to `GeneticAlgorithm` (diagnostics, audit, budget).

    Returns:
        The `GAResult` of the run.
    """
    if variant == "distinct":
        kw["survival"] = DistinctCycleSurvival()
    elif variant == "memetic":
        kw["local_search"] = PeriodicTwoOpt(INSTANCE, LS_EVERY)
    return GeneticAlgorithm(INSTANCE, mu=mu, pc=PC_BASELINE, pm=pm, seed=seed, **kw).run()


def first_collapse_generation(res):
    """Returns: The first generation whose population holds a single cycle, or
    None if there is none."""
    idx = np.where(res.history["unique"] == 1)[0]
    return int(idx[0]) if len(idx) else None


def first_collapse(res):
    """Returns: The evaluations used when the population first holds a single
    cycle, or None if it never does."""
    g = first_collapse_generation(res)
    return int(res.history["evaluations"][g]) if g is not None else None


def mean_diversity(res):
    """Average population diversity over the run, weighted by evaluations.

    Each generation's diversity is held from its own evaluation count until
    the next generation's, so a long-lived state counts for as long as it lasts.

    Returns:
        The time-average of D over evaluations 0 ... B.
    """
    h = res.history
    ev = np.append(h["evaluations"], res.n_evaluations)
    return float(np.sum(h["diversity"] * np.diff(ev)) / (ev[-1] - ev[0]))


def last_improvement(res):
    """Returns: The evaluation count at which the best-so-far last improved."""
    return res.best_log[-1][0]


def sign_test(diffs):
    """Two-sided exact sign test on paired differences (zero differences dropped).

    Returns:
        A tuple (wins, ties, losses, p) where a win is a negative difference.
    """
    d = np.asarray(diffs, dtype=float)
    wins, losses = int(np.sum(d < -1e-9)), int(np.sum(d > 1e-9))
    ties = len(d) - wins - losses
    m, k = wins + losses, min(wins, losses)
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return wins, ties, losses, p


def p_text(p):
    """A p-value for the prose: three decimals, or an upper bound 10^-k if tiny."""
    if p >= 0.001:
        return f"p={p:.3f}"
    return f"p<10^{{{math.floor(math.log10(p)) + 1}}}"


# --------------------------------------------------------------------------- #
# Part A -- the hand calculations, recomputed so the report cannot drift
# --------------------------------------------------------------------------- #

A1_LENGTHS = [94.15, 104.46, 81.30, 89.70]
A1_U = (0.38, 0.86)
A2_P1 = [0, 4, 1, 7, 3, 9, 2, 6, 8, 5, 15, 12, 18, 10, 16, 13, 11, 17, 14, 19]
A2_P2 = [0, 11, 5, 13, 2, 16, 14, 9, 15, 6, 10, 1, 4, 17, 7, 8, 18, 19, 3, 12]
A2_CUT = (4, 8)
A2_SWAP = (3, 12)


def part_a():
    """Recompute the Part A hand calculations with the solver's own operators.

    A1: ranks, weights, probabilities and roulette intervals from
    `RankSelection`, for p = 2 and p = 1. A2: the OX child from
    `order_crossover`, the swap mutation from `swap_mutation`, and the change
    in length from the eight edges the swap touches.

    Returns:
        A dict with every value the report quotes for Part A.
    """
    print("Part A")
    out = {}

    # ---- A1: rank-based selection ------------------------------------------ #
    order = sorted(range(4), key=lambda k: (A1_LENGTHS[k], k))     # rank order
    a1 = {}
    for p in (2, 1):
        sel = RankSelection(4, p)
        probs, ivs = sel.probabilities(), sel.intervals()
        picks = [order[sel.pick(u)] for u in A1_U]
        a1[p] = {"weights": sel.weights, "total": sel.total, "probs": probs,
                 "intervals": ivs, "picks": picks,
                 "ratio": sel.weights[0] / sel.weights[-1],
                 "best_vs_uniform": probs[0] * 4,
                 "same_parent": sum(q * q for q in probs),
                 "top_two": probs[0] + probs[1]}
    out["a1"] = {str(p): {k: v for k, v in d.items()} for p, d in a1.items()}
    out["a1"]["rank_order_lengths"] = [A1_LENGTHS[k] for k in order]

    rows = []
    for r, k in enumerate(order):
        cells = [f"{A1_LENGTHS[k]:.2f}", str(r + 1)]
        for p in (2, 1):
            lo, hi = a1[p]["intervals"][r]
            close = "]" if r == 3 else ")"
            cells += [str(a1[p]["weights"][r]),
                      f"{a1[p]['weights'][r]}/{a1[p]['total']} $=$ {a1[p]['probs'][r]:.4f}",
                      f"$[{lo:.4f},\\,{hi:.4f}{close}$"]
        rows.append(" & ".join(cells) + r" \\")
    write_tex("tab_a1.tex", "\n".join(rows) + "\n")

    # ---- A2: OX crossover and swap mutation --------------------------------- #
    a, b = A2_CUT
    child, info = order_crossover(A2_P1, A2_P2, a, b, details=True)
    L1, L2, Lc = (INSTANCE.tour_length(t) for t in (A2_P1, A2_P2, child))
    i, j = A2_SWAP
    mutant = swap_mutation(child, i, j)
    Lm = INSTANCE.tour_length(mutant)
    # The eight edges a swap of two non-adjacent positions changes.
    assert abs(i - j) > 1
    n = len(child)
    removed = [(child[i - 1], child[i]), (child[i], child[i + 1]),
               (child[j - 1], child[j]), (child[j], child[(j + 1) % n])]
    inserted = [(child[i - 1], child[j]), (child[j], child[i + 1]),
                (child[j - 1], child[i]), (child[i], child[(j + 1) % n])]
    d_rem = [D[u, v] for u, v in removed]
    d_ins = [D[u, v] for u, v in inserted]
    delta_edges = sum(d_ins) - sum(d_rem)
    assert abs((Lm - Lc) - delta_edges) < 1e-9
    assert INSTANCE.is_feasible(child) and INSTANCE.is_feasible(mutant)

    # Where do the child's edges come from?
    E1, E2, Ec = edge_set(A2_P1), edge_set(A2_P2), edge_set(child)
    from_both, from_p1 = Ec & E1 & E2, (Ec & E1) - E2
    from_p2, new = (Ec & E2) - E1, Ec - E1 - E2
    new_sorted = sorted(new, key=lambda e: -D[e])
    out["a2"] = {
        "segment": info["segment"], "last": info["last"],
        "last_pos_p2": A2_P2.index(info["last"]), "scan": info["scan"],
        "appended": info["appended"], "raw": info["raw"], "child": child,
        "L_p1": L1, "L_p2": L2, "L_child": Lc, "mutant": mutant, "L_mutant": Lm,
        "delta": Lm - Lc, "removed": removed, "inserted": inserted,
        "edges_from_both": len(from_both), "edges_from_p1_only": len(from_p1),
        "edges_from_p2_only": len(from_p2), "edges_new": sorted(new),
        "D_child_p1": edge_distance(child, A2_P1), "D_child_p2": edge_distance(child, A2_P2),
    }
    with open(os.path.join(RESULTS, "part_a.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  A1: parents {[A1_LENGTHS[k] for k in a1[2]['picks']]} (p=2), "
          f"{[A1_LENGTHS[k] for k in a1[1]['picks']]} (p=1)")
    print(f"  A2: child {child} length {Lc:.2f}; mutant {Lm:.2f} (Delta {Lm - Lc:+.2f})")

    def scan_str():
        used = set(info["segment"])
        return ", ".join((r"\underline{%d}" % c) if c in used else str(c)
                         for c in info["scan"])

    p2pick = a1[2]["picks"]
    write_tex("val_a.tex", macros([
        ("aWtotTwo", str(a1[2]["total"])), ("aWtotOne", str(a1[1]["total"])),
        ("aParOne", f"{A1_LENGTHS[p2pick[0]]:.2f}"), ("aParTwo", f"{A1_LENGTHS[p2pick[1]]:.2f}"),
        ("aParOneP", f"{A1_LENGTHS[a1[1]['picks'][0]]:.2f}"),
        ("aParTwoP", f"{A1_LENGTHS[a1[1]['picks'][1]]:.2f}"),
        ("aRatioTwo", f"{a1[2]['ratio']:.0f}"), ("aRatioOne", f"{a1[1]['ratio']:.0f}"),
        ("aBestUnifTwo", fmt(a1[2]["best_vs_uniform"])),
        ("aBestUnifOne", fmt(a1[1]["best_vs_uniform"])),
        ("aSameTwo", fmt(a1[2]["same_parent"], 3)), ("aSameOne", fmt(a1[1]["same_parent"], 3)),
        ("aTopTwoTwo", fmt(a1[2]["top_two"], 3)), ("aTopTwoOne", fmt(a1[1]["top_two"], 3)),
        ("aWorstTwo", fmt(a1[2]["probs"][-1], 4)), ("aWorstOne", fmt(a1[1]["probs"][-1], 4)),
        ("aBestTwo", fmt(a1[2]["probs"][0], 4)), ("aBestOne", fmt(a1[1]["probs"][0], 4)),
        ("aSegment", list_str(info["segment"])), ("aLast", str(info["last"])),
        ("aLastPos", str(A2_P2.index(info["last"]))), ("aScan", scan_str()),
        ("aAppended", list_str(info["appended"])), ("aRaw", list_str(info["raw"])),
        ("aChild", list_str(child)), ("aChildClosed", tour_str(child)),
        ("aLpOne", fmt(L1)), ("aLpTwo", fmt(L2)), ("aLchild", fmt(Lc)),
        ("aSwapI", str(i)), ("aSwapJ", str(j)),
        ("aSwapCityI", str(child[i])), ("aSwapCityJ", str(child[j])),
        ("aMutant", list_str(mutant)), ("aLmut", fmt(Lm)), ("aDeltaMut", sgn(Lm - Lc)),
        ("aRemEdges", ", ".join(edge_str(e) for e in removed)),
        ("aInsEdges", ", ".join(edge_str(e) for e in inserted)),
        ("aRemSum", " + ".join(fmt(x) for x in d_rem)), ("aRemTot", fmt(sum(d_rem))),
        ("aInsSum", " + ".join(fmt(x) for x in d_ins)), ("aInsTot", fmt(sum(d_ins))),
        ("aEdgesBoth", str(len(from_both))), ("aEdgesPone", str(len(from_p1))),
        ("aEdgesPtwo", str(len(from_p2))), ("aEdgesNew", str(len(new))),
        ("aNewEdges", ", ".join(f"{edge_str(e)}\\,$={D[e]:.2f}$" for e in new_sorted)),
        ("aDcOne", fmt(edge_distance(child, A2_P1))), ("aDcTwo", fmt(edge_distance(child, A2_P2))),
        ("aWorseThanBest", fmt(Lc - min(L1, L2))),
    ]))
    return out


# --------------------------------------------------------------------------- #
# Part B -- baseline run (mu = 30, p_c = 0.90, p_m = 0.10, seed 0)
# --------------------------------------------------------------------------- #

def plot_tour(ax, tour, title, color=C1_):
    """Draw a closed tour over the city coordinates.

    Args:
        ax: The axes to draw on.
        tour: The tour to draw.
        title: Title placed above the panel.
        color: Line colour.

    Returns:
        None. `ax` is modified in place.
    """
    pts = CITY_COORDS[list(tour) + [tour[0]]]
    ax.plot(pts[:, 0], pts[:, 1], "-", color=color, lw=1.2, zorder=1)
    ax.scatter(CITY_COORDS[:, 0], CITY_COORDS[:, 1], s=95, color="white",
               edgecolor="black", zorder=2, linewidths=0.8)
    for idx, (x, y) in enumerate(CITY_COORDS):
        ax.text(x, y, str(idx), ha="center", va="center", fontsize=6.5, zorder=3)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.grid(alpha=0.15)


def part_b():
    """Run and report the baseline GA of Part B (seed 0, audit switched on).

    Writes the first-generations table, the best tour, the evolution and tour
    figures and the Part B macros.

    Returns:
        The baseline `GAResult`.
    """
    print(f"Part B (baseline GA, mu = {MU_BASELINE}, p_c = {PC_BASELINE}, "
          f"p_m = {PM_BASELINE}, B = {BUDGET}, seed 0)")
    res = ga(seed=0, audit=True)
    h = res.history
    assert res.n_evaluations == BUDGET == MU_BASELINE + res.n_offspring
    lens = [L for _, L in res.best_log]
    assert all(x > y for x, y in zip(lens, lens[1:]))          # strictly decreasing

    rows, tex = [], []
    for g in range(6):
        rows.append({k: (fmt(float(h[k][g]), 4) if k == "diversity" else
                         fmt(float(h[k][g])) if k in ("best", "mean", "worst") else
                         int(h[k][g]))
                     for k in ("generation", "evaluations", "best", "mean", "worst",
                               "unique", "diversity")})
        r = rows[-1]
        tex.append(f"{r['generation']} & {r['evaluations']} & {r['best']} & {r['mean']} & "
                   f"{r['worst']} & {r['unique']} & {r['diversity']} \\\\")
    write_csv("b3_first_generations.csv", list(rows[0].keys()), rows)
    write_tex("tab_b3.tex", "\n".join(tex) + "\n")

    collapse = first_collapse(res)
    gen_collapse = int(h["generation"][np.where(h["unique"] == 1)[0][0]])
    last_imp = last_improvement(res)
    n_impr = len(res.best_log) - 1
    with open(os.path.join(RESULTS, "b3_best_tour.txt"), "w") as fh:
        fh.write(f"best tour       : {tour_str(res.best_tour)}\n")
        fh.write(f"best length     : {res.best_length:.2f}\n")
        fh.write(f"initial best    : {res.initial_best_length:.2f}\n")
        fh.write(f"evaluations     : {res.n_evaluations}\n")
        fh.write(f"generations     : {res.n_generations}\n")
        fh.write(f"offspring       : {res.n_offspring}\n")
        fh.write(f"last improvement: {last_imp}\n")
        fh.write(f"final diversity : {res.final_diversity:.4f}\n")
        fh.write(f"final unique    : {res.final_unique}\n")
    # Diagnostic only (never read by the search): is the final best tour a
    # 2-opt local optimum, and what would the best 2-opt move gain?
    n_impr_moves = sum(1 for m in NB.moves if NB.delta_c(res.best_tour, m) < 0)
    move, dc = NB.best_improving(res.best_tour)
    after = NB.apply(res.best_tour, move) if move else res.best_tour
    i_, j_ = move if move else (0, 0)
    rem2 = [(res.best_tour[i_], res.best_tour[i_ + 1]),
            (res.best_tour[j_], res.best_tour[(j_ + 1) % len(res.best_tour)])]
    init_pop_lens = h["best"][0], h["mean"][0], h["worst"][0]
    baseline_rank = 1 + int(np.sum(np.array([INSTANCE.tour_length(t) for t in
                                             GeneticAlgorithm(INSTANCE, seed=0)
                                             .initial_tours(np.random.default_rng(0))])
                                   < INSTANCE.tour_length(BASELINE_TOUR) - 1e-9))
    write_tex("val_b.tex", macros([
        ("bInitLen", fmt(INSTANCE.tour_length(BASELINE_TOUR))),
        ("bInitBest", fmt(res.initial_best_length)),
        ("bInitMean", fmt(float(init_pop_lens[1]))), ("bInitWorst", fmt(float(init_pop_lens[2]))),
        ("bBaseRank", str(baseline_rank)),
        ("bBestLen", fmt(res.best_length)), ("bBestTour", tour_str(res.best_tour)),
        ("bEvals", thousands(res.n_evaluations)), ("bGens", str(res.n_generations)),
        ("bOffspring", thousands(res.n_offspring)),
        ("bCrossed", thousands(res.n_crossover)), ("bMutated", thousands(res.n_mutated)),
        ("bImprovePct", fmt(100 * (res.initial_best_length - res.best_length)
                            / res.initial_best_length, 1)),
        ("bLastImp", thousands(last_imp)), ("bNImpr", str(n_impr)),
        ("bCollapse", thousands(collapse)), ("bGenCollapse", str(gen_collapse)),
        ("bWasted", fmt(100 * (BUDGET - last_imp) / BUDGET, 0)),
        ("bFinalDiv", fmt(res.final_diversity, 3)), ("bFinalUnique", str(res.final_unique)),
        ("bChecks", thousands(res.n_checks)),
        ("bMaxUniqueAfter", str(int(h["unique"][h["evaluations"] >= collapse].max()))),
        ("bRuntime", fmt(1000 * res.runtime, 0)),
        ("bTwoOptN", str(n_impr_moves)), ("bTwoOptDelta", sgn(dc / 100)),
        ("bTwoOptAfter", fmt(INSTANCE.tour_length(after))),
        ("bTwoOptRemoved", " and ".join(edge_str(e) for e in rem2)),
        ("bTwoOptLen", str(j_ - i_)), ("bCrossings", str(count_crossings(res.best_tour))),
    ]))

    # ---- B3 figure 1: best-so-far, population range and diversity ----------- #
    ev = h["evaluations"]
    be = [0] + [e for e, _ in res.best_log] + [BUDGET]
    bl = [res.best_log[0][1]] + [L for _, L in res.best_log] + [res.best_length]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    ax = axes[0]
    ax.fill_between(ev, h["best"], h["worst"], color=C1_, alpha=0.15, lw=0,
                    label="population best to worst")
    ax.plot(ev, h["mean"], color=C1_, lw=1.0, label="population mean")
    ax.step(be[1:], bl[1:], where="post", color=C2_, lw=2.0, label="best-so-far")
    ax.set_xscale("log")
    ax.set_xlim(1, BUDGET)
    ax.set_ylim(35, max(h["worst"][0], 110) + 2)
    ax.set_xlabel("evaluations (log scale)"); ax.set_ylabel("tour length")
    ax.legend(fontsize=6.8, loc="lower left")
    ax.set_title("(a) quality", fontsize=9)
    ax = axes[1]
    ax.plot(ev, h["diversity"], color=C1_, lw=1.4)
    ax.axvline(collapse, color=C_REF, ls="--", lw=1.0)
    ax.text(collapse * 1.12, 0.85, f"single cycle\nfrom {collapse:,} eval.", fontsize=7,
            color="#52514e", va="top")
    ax.set_xscale("log"); ax.set_xlim(MU_BASELINE, BUDGET); ax.set_ylim(0, 1)
    ax.set_xlabel("evaluations (log scale)"); ax.set_ylabel("mean edge diversity $D$")
    ax.set_title("(b) diversity", fontsize=9)
    ax = axes[2]
    ax.plot(ev, h["unique"], color=C1_, lw=1.4)
    ax.axvline(collapse, color=C_REF, ls="--", lw=1.0)
    ax.set_xscale("log"); ax.set_xlim(MU_BASELINE, BUDGET); ax.set_ylim(0, MU_BASELINE + 1)
    ax.set_xlabel("evaluations (log scale)"); ax.set_ylabel("unique cycles")
    ax.set_title("(c) distinct individuals", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "b3_evolution.pdf"))
    plt.close(fig)
    print("  wrote ../figures/b3_evolution.pdf")

    # ---- B3 figure 2: initial best tour vs final best tour ------------------ #
    init_best = h_init_best_tour(res)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    plot_tour(axes[0], init_best, f"Best initial tour, $f = {res.initial_best_length:.2f}$")
    plot_tour(axes[1], res.best_tour, f"Final best tour, $f = {res.best_length:.2f}$", C2_)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "b3_tours.pdf"))
    plt.close(fig)
    print("  wrote ../figures/b3_tours.pdf")

    print(f"  initial best {res.initial_best_length:.2f} -> final best {res.best_length:.2f}; "
          f"single cycle from {collapse} evaluations; last improvement at {last_imp}; "
          f"{res.n_checks} stored lengths re-checked")
    return res


def count_crossings(tour):
    """Returns: The number of pairs of non-adjacent tour edges that cross."""
    def orient(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    P, n, k = CITY_COORDS, len(tour), 0
    for i, j in NB.moves:
        a, b, c, d = (P[tour[i]], P[tour[i + 1]], P[tour[j]], P[tour[(j + 1) % n]])
        k += orient(a, b, c) != orient(a, b, d) and orient(c, d, a) != orient(c, d, b)
    return int(k)


def h_init_best_tour(res):
    """Returns: The best tour of the initial population of a seed-0 run."""
    tours = GeneticAlgorithm(INSTANCE, seed=0).initial_tours(np.random.default_rng(0))
    best = min((INSTANCE.length_c(t), t) for t in tours)
    assert abs(best[0] / 100 - res.initial_best_length) < 1e-9
    return best[1]


# --------------------------------------------------------------------------- #
# Part C1 -- joint tuning of mu and p_m (seeds 0-9)
# --------------------------------------------------------------------------- #

def summarise(runs):
    """The common statistics of a set of runs (one configuration).

    Returns:
        A dict with best, mean, std, worst of the final best length, the mean
        runtime in ms, mean final diversity and unique cycles, and diagnostics.
    """
    b, m, sd, w = stats([r.best_length for r in runs])
    col = [first_collapse(r) for r in runs]
    return {
        "best": b, "mean": m, "std": sd, "worst": w,
        "sum_c": sum(int(round(100 * r.best_length)) for r in runs),
        "runtime_ms": 1000 * float(np.mean([r.runtime for r in runs])),
        "diversity": float(np.mean([r.final_diversity for r in runs])),
        "unique": float(np.mean([r.final_unique for r in runs])),
        "mean_div": float(np.mean([mean_diversity(r) for r in runs])),
        "collapse": float(np.mean([c for c in col if c is not None])) if any(
            c is not None for c in col) else float("nan"),
        "n_collapsed": sum(c is not None for c in col),
        "generations": float(np.mean([r.n_generations for r in runs])),
        "offspring": float(np.mean([r.n_offspring for r in runs])),
        "scans": float(np.mean([r.n_ls_scans for r in runs])),
        "ls_improved": float(np.mean([r.n_ls_improved for r in runs])),
        "ls_gain": float(np.mean([r.ls_gain for r in runs])),
        "last_imp": float(np.mean([last_improvement(r) for r in runs])),
        "fills": float(np.mean([r.n_filled for r in runs])),
        "clone_share": float(np.mean([r.history["clone_children"][1:].sum()
                                      / r.history["children"][1:].sum() for r in runs])),
    }


def part_c1():
    """All nine (mu, p_m) settings on seeds 0-9 and the selection rule.

    Returns:
        A pair (runs, chosen): runs maps (mu, pm) to its ten `GAResult`s and
        chosen is the selected (mu, pm).
    """
    print("Part C1 (joint tuning of mu and p_m, seeds 0-9)")
    runs, summ, per_seed = {}, {}, []
    for mu in MUS:
        for pm in PMS:
            rs = [ga(mu=mu, pm=pm, seed=s) for s in TUNE_SEEDS]
            runs[(mu, pm)] = rs
            summ[(mu, pm)] = summarise(rs)
            for s, r in zip(TUNE_SEEDS, rs):
                per_seed.append({
                    "mu": mu, "pm": pm, "seed": s, "best_length": fmt(r.best_length),
                    "initial_best": fmt(r.initial_best_length),
                    "generations": r.n_generations, "offspring": r.n_offspring,
                    "final_diversity": fmt(r.final_diversity, 4),
                    "final_unique": r.final_unique,
                    "first_collapse": first_collapse(r) or "",
                    "last_improvement": last_improvement(r),
                    "runtime_ms": fmt(1000 * r.runtime, 1),
                })
            s_ = summ[(mu, pm)]
            print(f"  mu={mu:2d} pm={pm:.2f}: best={s_['best']:.2f} mean={s_['mean']:.3f} "
                  f"std={s_['std']:.3f} div={s_['diversity']:.3f} uniq={s_['unique']:.1f} "
                  f"collapse={s_['collapse']:.0f} ({s_['n_collapsed']}/10) "
                  f"rt={s_['runtime_ms']:.0f} ms")
    write_csv("c1_per_seed.csv", list(per_seed[0].keys()), per_seed)

    # Selection rule: smallest mean final best; ties to smaller mu, then smaller p_m.
    # Means are compared through integer sums of lengths in hundredths: exact.
    chosen = min(summ, key=lambda k: (summ[k]["sum_c"], k[0], k[1]))
    ranked = sorted(summ, key=lambda k: (summ[k]["sum_c"], k[0], k[1]))
    tie = summ[ranked[0]]["sum_c"] == summ[ranked[1]]["sum_c"]

    keys = ["mu", "pm", "generations", "best", "mean", "std", "worst", "runtime_ms",
            "diversity", "unique", "mean_div", "collapse", "n_collapsed", "last_imp"]
    write_csv("c1_summary.csv", keys,
              [{"mu": k[0], "pm": k[1], **{c: (fmt(v, 4) if isinstance(v, float) else v)
                                          for c, v in summ[k].items() if c in keys}}
               for k in summ])
    tex = []
    for k in summ:
        s = summ[k]
        mark = r"$^\star$" if k == chosen else ""
        mean = (r"\textbf{%s}" % fmt(s["mean"], 3)) if k == chosen else fmt(s["mean"], 3)
        tex.append(
            f"{k[0]} & {k[1]:.2f}{mark} & {s['generations']:.0f} & {fmt(s['best'])} & {mean} & "
            f"{fmt(s['std'], 3)} & {fmt(s['worst'])} & {fmt(s['runtime_ms'], 0)} & "
            f"{fmt(s['diversity'], 3)} & {fmt(s['unique'], 1)} & {fmt(s['mean_div'], 3)} & "
            f"{thousands(round(s['collapse']))} & {thousands(round(s['last_imp']))} \\\\")
    write_tex("tab_c1.tex", "\n".join(tex) + "\n")

    # 3 x 3 grid of mean final best lengths.
    grid = "\n".join(
        f"$\\mu={mu}$ & " + " & ".join(
            (r"\textbf{%s}" if (mu, pm) == chosen else "%s") % fmt(summ[(mu, pm)]["mean"], 3)
            for pm in PMS) + r" \\" for mu in MUS)
    write_tex("tab_c1grid.tex", grid + "\n")

    # Equal generations would be unfair: what mu = 10 has after as many
    # generations as mu = 60 gets from the whole budget.
    gens60 = int(summ[(60, PMS[0])]["generations"])
    ev10 = 10 * (gens60 + 1)
    at_equal = {pm: float(np.mean([r.best_at([ev10])[0] for r in runs[(10, pm)]])) for pm in PMS}
    # Without mutation a collapsed population is mu copies of one tour, and OX
    # of a tour with itself returns it: count the children that are new cycles.
    post_children = post_new = 0
    for mu in MUS:
        for r in runs[(mu, 0.0)]:
            h = r.history
            g0 = first_collapse_generation(r)
            post_children += int(h["children"][g0 + 1:].sum())
            post_new += int((h["children"][g0 + 1:] - h["clone_children"][g0 + 1:]).sum())
            assert len({tuple(t) for _, t in r.final_population}) == 1, \
                "report text assumes one tour, in one orientation, after a collapse"
    assert post_new == 0, "report text assumes OX creates nothing after a collapse"
    s_c = summ[chosen]
    s10 = {pm: summ[(10, pm)] for pm in PMS}
    s60 = {pm: summ[(60, pm)] for pm in PMS}
    s30 = {pm: summ[(30, pm)] for pm in PMS}
    write_tex("val_c1.tex", macros([
        ("cMuSel", str(chosen[0])), ("cPmSel", f"{chosen[1]:.2f}"),
        ("cSelMean", fmt(s_c["mean"], 3)), ("cSelStd", fmt(s_c["std"], 3)),
        ("cSelBest", fmt(s_c["best"])), ("cSelTie", "yes" if tie else "no"),
        ("cSecond", f"$\\mu={ranked[1][0]}$, $p_m={ranked[1][1]:.2f}$"),
        ("cSecondMean", fmt(summ[ranked[1]]["mean"], 3)),
        ("cGensTen", str(int(s10[PMS[0]]["generations"]))),
        ("cGensThirty", str(int(s30[PMS[0]]["generations"]))),
        ("cGensSixty", str(gens60)),
        ("cEqualEvals", thousands(ev10)),
        ("cEqualMeanTen", fmt(at_equal[0.10], 3)),
        ("cTenZero", fmt(s10[0.0]["mean"], 3)), ("cTenOne", fmt(s10[0.10]["mean"], 3)),
        ("cTenThree", fmt(s10[0.30]["mean"], 3)),
        ("cThirtyZero", fmt(s30[0.0]["mean"], 3)), ("cThirtyOne", fmt(s30[0.10]["mean"], 3)),
        ("cThirtyThree", fmt(s30[0.30]["mean"], 3)),
        ("cSixtyZero", fmt(s60[0.0]["mean"], 3)), ("cSixtyOne", fmt(s60[0.10]["mean"], 3)),
        ("cSixtyThree", fmt(s60[0.30]["mean"], 3)),
        ("cColTenZero", thousands(round(s10[0.0]["collapse"]))),
        ("cColSixtyThree", thousands(round(s60[0.30]["collapse"]))),
        ("cColSixtyZero", thousands(round(s60[0.0]["collapse"]))),
        ("cColTenThree", thousands(round(s10[0.30]["collapse"]))),
        ("cLastImpTenZero", thousands(round(s10[0.0]["last_imp"]))),
        ("cWastedTenZero", fmt(100 * (BUDGET - s10[0.0]["last_imp"]) / BUDGET, 1)),
        ("cLastImpTenOne", thousands(round(s10[0.10]["last_imp"]))),
        ("cColTenOne", thousands(round(s10[0.10]["collapse"]))),
        ("cMutGainTen", fmt(s10[0.0]["mean"] - s10[0.10]["mean"], 1)),
        ("cMutGainSixty", fmt(s60[0.0]["mean"] - s60[0.10]["mean"], 1)),
        ("cLastImpSel", thousands(round(s_c["last_imp"]))),
        ("cMaxFinalDiv", fmt(max(s["diversity"] for s in summ.values()), 3)),
        ("cMinMeanDiv", fmt(min(s["mean_div"] for s in summ.values()), 3)),
        ("cMaxMeanDiv", fmt(max(s["mean_div"] for s in summ.values()), 3)),
        ("cRtMin", fmt(min(s["runtime_ms"] for s in summ.values()), 0)),
        ("cRtMax", fmt(max(s["runtime_ms"] for s in summ.values()), 0)),
        ("cNCollapsed", str(sum(s["n_collapsed"] for s in summ.values()))),
        ("cPostColChildren", thousands(post_children)),
    ]))

    # ---- C1 figure 1: two heatmaps ----------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    panels = ((axes[0], "mean", BLUES, "(a) mean final best length", "{:.2f}"),
              (axes[1], "collapse", ORANGES,
               "(b) mean evaluations until a single cycle", "{:,.0f}"))
    for ax, key, cmap, title, form in panels:
        M = np.array([[summ[(mu, pm)][key] for pm in PMS] for mu in MUS])
        im = ax.imshow(M, cmap=cmap, aspect="auto")
        for a_ in range(len(MUS)):
            for b_ in range(len(PMS)):
                v = M[a_, b_]
                lum = (v - M.min()) / (M.max() - M.min() + 1e-12)
                ax.text(b_, a_, form.format(v), ha="center", va="center", fontsize=8,
                        color="white" if lum > 0.55 else "#191919")
        ax.set_xticks(range(len(PMS))); ax.set_xticklabels([f"{pm:.2f}" for pm in PMS])
        ax.set_yticks(range(len(MUS))); ax.set_yticklabels([str(mu) for mu in MUS])
        ax.set_xlabel("mutation probability $p_m$"); ax.set_ylabel("population size $\\mu$")
        ax.set_title(title, fontsize=9)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.ax.tick_params(labelsize=7)
        cb.outline.set_visible(False)
    ia, ib = MUS.index(chosen[0]), PMS.index(chosen[1])
    axes[0].add_patch(plt.Rectangle((ib - 0.5, ia - 0.5), 1, 1, fill=False,
                                    edgecolor="#191919", lw=2.0))
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c1_heatmap.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c1_heatmap.pdf")

    # ---- C1 figure 2: diversity against evaluations, one panel per mu ------- #
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for ax, mu in zip(axes, MUS):
        for pm in PMS:
            rs = runs[(mu, pm)]
            ev = rs[0].history["evaluations"]
            assert all(np.array_equal(r.history["evaluations"], ev) for r in rs)
            mean_d = np.mean([r.history["diversity"] for r in rs], axis=0)
            ax.plot(ev, mean_d, color=PM_COLOR[pm], lw=1.6, label=f"$p_m={pm:.2f}$")
        ax.set_xscale("log"); ax.set_xlim(10, BUDGET); ax.set_ylim(0, 1)
        ax.set_xlabel("evaluations (log scale)")
        ax.set_title(f"$\\mu={mu}$", fontsize=9)
    axes[0].set_ylabel("mean edge diversity $D$\n(mean of 10 seeds)")
    axes[2].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c1_diversity.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c1_diversity.pdf")
    print(f"  selected setting: mu = {chosen[0]}, p_m = {chosen[1]:.2f} "
          f"(mean {s_c['mean']:.3f}); tie at the top: {tie}")
    return runs, summ, chosen


# --------------------------------------------------------------------------- #
# Part C2 / C3 -- plain, distinct-cycle and memetic GA (seeds 10-19)
# --------------------------------------------------------------------------- #

def part_c23(chosen, c1_summ):
    """Compare the three variants with the frozen C1 parameters on seeds 10-19.

    Args:
        chosen: The (mu, p_m) selected in C1.
        c1_summ: The C1 summaries (for the tuning-versus-held-out comparison).

    Returns:
        A pair (runs, summ) keyed by variant name.
    """
    mu, pm = chosen
    print(f"Part C2/C3 (mu = {mu}, p_m = {pm:.2f}, seeds 10-19)")
    runs = {v: [ga(mu=mu, pm=pm, seed=s, variant=v) for s in TEST_SEEDS] for v in VARIANTS}
    summ = {v: summarise(rs) for v, rs in runs.items()}

    per_seed = []
    for v in VARIANTS:
        for s, r in zip(TEST_SEEDS, runs[v]):
            per_seed.append({
                "variant": v, "seed": s, "best_length": fmt(r.best_length),
                "generations": r.n_generations, "offspring": r.n_offspring,
                "ls_scans": r.n_ls_scans, "ls_improved": r.n_ls_improved,
                "ls_gain": fmt(r.ls_gain), "filled": r.n_filled,
                "final_diversity": fmt(r.final_diversity, 4), "final_unique": r.final_unique,
                "evaluations": r.n_evaluations, "runtime_ms": fmt(1000 * r.runtime, 1),
            })
            assert r.n_evaluations == BUDGET
    write_csv("c23_per_seed.csv", list(per_seed[0].keys()), per_seed)
    keys = ["best", "mean", "std", "worst", "runtime_ms", "diversity", "unique", "mean_div",
            "generations", "offspring", "scans", "ls_improved", "ls_gain", "fills",
            "clone_share", "last_imp"]
    write_csv("c23_summary.csv", ["variant"] + keys,
              [{"variant": v, **{k: fmt(summ[v][k], 4) for k in keys}} for v in VARIANTS])

    tex = []
    for v in VARIANTS:
        s = summ[v]
        tex.append(
            f"{VARIANT_LABEL[v]} & {fmt(s['best'])} & {fmt(s['mean'], 3)} & {fmt(s['std'], 3)} & "
            f"{fmt(s['worst'])} & {fmt(s['runtime_ms'], 0)} & {fmt(s['diversity'], 3)} & "
            f"{fmt(s['unique'], 1)} & {thousands(round(s['offspring']))} & "
            f"{fmt(s['generations'], 0)} & {fmt(s['scans'], 0)} \\\\")
    write_tex("tab_c23.tex", "\n".join(tex) + "\n")

    # Paired, per-seed comparison against the plain GA.
    L = {v: np.array([r.best_length for r in runs[v]]) for v in VARIANTS}
    paired = {}
    for v in ("distinct", "memetic"):
        d = L[v] - L["plain"]
        w, t, l_, p = sign_test(d)
        paired[v] = {"wins": w, "ties": t, "losses": l_, "p": p,
                     "mean": float(d.mean()), "std": float(d.std(ddof=1))}
    write_tex("tab_c23paired.tex", "\n".join(
        f"{VARIANT_LABEL[v]} & ${sgn(paired[v]['mean'], 3)}$ & {fmt(paired[v]['std'], 3)} & "
        f"{paired[v]['wins']}/{paired[v]['ties']}/{paired[v]['losses']} & "
        f"{fmt(paired[v]['p'], 3)} \\\\" for v in ("distinct", "memetic")) + "\n")
    write_tex("tab_c23seeds.tex", "\n".join(
        f"{v_label} & " + " & ".join(fmt(x) for x in L[v]) + r" \\"
        for v, v_label in (("plain", "plain"), ("distinct", "distinct"),
                           ("memetic", "memetic"))) + "\n")

    # Checkpoint curves (C3): mean best-so-far at 500, 1000, ..., 12000.
    curves = {v: np.mean([r.best_at(CHECKPOINTS) for r in runs[v]], axis=0) for v in VARIANTS}
    write_csv("c3_checkpoints.csv", ["evaluations"] + list(VARIANTS),
              [{"evaluations": c, **{v: fmt(float(curves[v][k]), 3) for v in VARIANTS}}
               for k, c in enumerate(CHECKPOINTS)])

    # The shortest tour found in any run of this assignment (descriptive only).
    best_found = min(r.best_length for rs in runs.values() for r in rs)
    hits = {v: int(np.sum(np.abs(L[v] - best_found) < 1e-9)) for v in VARIANTS}
    distinct_vals = sorted(set(np.round(L["distinct"], 2)))
    mem = runs["memetic"][0]
    # Plain GA and memetic GA after the same number of offspring.
    n_off_mem = int(round(summ["memetic"]["offspring"]))
    plain_same_off = float(np.mean([r.best_at([mu + n_off_mem])[0] for r in runs["plain"]]))
    k_cross = next(k for k, c in enumerate(CHECKPOINTS)
                   if curves["memetic"][k] < curves["plain"][k] - 1e-9) \
        if np.any(curves["memetic"] < curves["plain"] - 1e-9) else None
    # Diagnostic only: how many final best tours are 2-opt local optima?
    lopt = {v: sum(1 for r in runs[v] if NB.best_improving(r.best_tour)[0] is None)
            for v in VARIANTS}
    k_dist = next(k for k, c in enumerate(CHECKPOINTS)
                  if curves["distinct"][k] < curves["plain"][k] - 1e-9)
    changes = [k for k in range(1, len(CHECKPOINTS))
               if abs(curves["plain"][k] - curves["plain"][k - 1]) > 1e-9]
    k_flat = changes[-1] if changes else 0
    sp, sd, sm = summ["plain"], summ["distinct"], summ["memetic"]
    plain_unique_from = [first_collapse(r) for r in runs["plain"]]
    write_tex("val_c23.tex", macros([
        ("dPlainMean", fmt(sp["mean"], 3)), ("dPlainStd", fmt(sp["std"], 3)),
        ("dPlainBest", fmt(sp["best"])), ("dPlainWorst", fmt(sp["worst"])),
        ("dDistMean", fmt(sd["mean"], 3)), ("dDistStd", fmt(sd["std"], 3)),
        ("dDistBest", fmt(sd["best"])), ("dDistWorst", fmt(sd["worst"])),
        ("dMemMean", fmt(sm["mean"], 3)), ("dMemStd", fmt(sm["std"], 3)),
        ("dMemBest", fmt(sm["best"])), ("dMemWorst", fmt(sm["worst"])),
        ("dPlainDiv", fmt(sp["diversity"], 3)), ("dDistDiv", fmt(sd["diversity"], 3)),
        ("dMemDiv", fmt(sm["diversity"], 3)),
        ("dPlainUni", fmt(sp["unique"], 1)), ("dDistUni", fmt(sd["unique"], 1)),
        ("dMemUni", fmt(sm["unique"], 1)),
        ("dPlainMeanDiv", fmt(sp["mean_div"], 3)), ("dDistMeanDiv", fmt(sd["mean_div"], 3)),
        ("dPlainRt", fmt(sp["runtime_ms"], 0)), ("dDistRt", fmt(sd["runtime_ms"], 0)),
        ("dMemRt", fmt(sm["runtime_ms"], 0)),
        ("dFills", fmt(sd["fills"], 0)),
        ("dSharedEdges", fmt(INSTANCE.n * (1 - sd["diversity"]), 0)),
        ("dDistCross", thousands(CHECKPOINTS[k_dist])),
        ("dPlainFlat", thousands(CHECKPOINTS[k_flat])),
        ("dCloneShare", fmt(100 * sp["clone_share"], 0)),
        ("dCloneShareDist", fmt(100 * sd["clone_share"], 0)),
        ("dPlainCollapse", thousands(round(np.mean([c for c in plain_unique_from if c])))),
        ("dPlainNCollapse", str(sum(1 for c in plain_unique_from if c))),
        ("dPlainLastImp", thousands(round(sp["last_imp"]))),
        ("dDistLastImp", thousands(round(sd["last_imp"]))),
        ("dMemOff", thousands(round(sm["offspring"]))), ("dPlainOff", thousands(round(sp["offspring"]))),
        ("dMemScans", fmt(sm["scans"], 0)), ("dMemImproved", fmt(sm["ls_improved"], 0)),
        ("dMemGain", fmt(sm["ls_gain"] / max(sm["ls_improved"], 1))),
        ("dMemGens", fmt(sm["generations"], 0)), ("dPlainGens", fmt(sp["generations"], 0)),
        ("dMemLsEvals", thousands(round(sm["scans"] * len(NB)))),
        ("dMemLsPct", fmt(100 * sm["scans"] * len(NB) / BUDGET, 0)),
        ("dMemLastSize", str(mem.history["children"][-1])),
        ("dPlainSameOff", fmt(plain_same_off, 2)), ("dSameOffEvals", thousands(mu + n_off_mem)),
        ("dMemCross", "--" if k_cross is None else thousands(CHECKPOINTS[k_cross])),
        ("dDistWins", str(paired["distinct"]["wins"])), ("dDistTies", str(paired["distinct"]["ties"])),
        ("dDistLosses", str(paired["distinct"]["losses"])),
        ("dDistP", fmt(paired["distinct"]["p"], 3)),
        ("dDistDiff", sgn(paired["distinct"]["mean"], 3)),
        ("dMemWins", str(paired["memetic"]["wins"])), ("dMemLosses", str(paired["memetic"]["losses"])),
        ("dMemP", fmt(paired["memetic"]["p"], 3)),
        ("dLoptPlain", str(lopt["plain"])), ("dLoptDist", str(lopt["distinct"])),
        ("dLoptMem", str(lopt["memetic"])),
        ("dBestFound", fmt(best_found)), ("dHitsPlain", str(hits["plain"])),
        ("dHitsDist", str(hits["distinct"])), ("dHitsMem", str(hits["memetic"])),
        ("dDistValues", ", ".join(fmt(x) for x in distinct_vals)),
        ("dTuneMean", fmt(c1_summ[chosen]["mean"], 3)),
        ("dOptimism", fmt(sp["mean"] - c1_summ[chosen]["mean"], 3)),
        ("dCurvePlainOneK", fmt(float(curves["plain"][CHECKPOINTS.index(1000)]), 2)),
        ("dCurveDistOneK", fmt(float(curves["distinct"][CHECKPOINTS.index(1000)]), 2)),
        ("dCurveMemOneK", fmt(float(curves["memetic"][CHECKPOINTS.index(1000)]), 2)),
        ("dCurvePlainSixK", fmt(float(curves["plain"][CHECKPOINTS.index(6000)]), 2)),
        ("dCurveDistSixK", fmt(float(curves["distinct"][CHECKPOINTS.index(6000)]), 2)),
        ("dCurveMemSixK", fmt(float(curves["memetic"][CHECKPOINTS.index(6000)]), 2)),
    ]))
    for v in VARIANTS:
        s = summ[v]
        print(f"  {v:8s}: best={s['best']:.2f} mean={s['mean']:.3f} std={s['std']:.3f} "
              f"div={s['diversity']:.3f} uniq={s['unique']:.1f} off={s['offspring']:.0f} "
              f"scans={s['scans']:.0f} rt={s['runtime_ms']:.0f} ms")
    for v, p_ in paired.items():
        print(f"  {v} vs plain: {p_['wins']} wins / {p_['ties']} ties / {p_['losses']} losses, "
              f"sign test p = {p_['p']:.3f}")

    # ---- C2/C3 figure: quality, diversity and distinct cycles ---------------- #
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    ax = axes[0]
    for v in VARIANTS:
        ax.plot(CHECKPOINTS, curves[v], "o-", color=VARIANT_COLOR[v], lw=1.6, ms=3.2,
                label=VARIANT_LABEL[v])
    ax.set_xlabel("evaluations"); ax.set_ylabel("mean best-so-far length\n(10 seeds)")
    ax.set_xlim(0, BUDGET + 300)
    ax.set_title("(a) quality", fontsize=9)
    for ax, key, ylab, title in ((axes[1], "diversity", "mean edge diversity $D$", "(b) diversity"),
                                 (axes[2], "unique", "unique cycles", "(c) distinct individuals")):
        for v in VARIANTS:
            rs = runs[v]
            ev = rs[0].history["evaluations"]
            assert all(np.array_equal(r.history["evaluations"], ev) for r in rs)
            ax.plot(ev, np.mean([r.history[key] for r in rs], axis=0),
                    color=VARIANT_COLOR[v], lw=1.6,
                    marker="o" if v == "memetic" else None, ms=3)
        ax.set_xlabel("evaluations"); ax.set_ylabel(ylab)
        ax.set_xlim(0, BUDGET + 300)
        ax.set_title(title, fontsize=9)
    axes[1].set_ylim(0, 1); axes[2].set_ylim(0, mu + 2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIGURES, "c23_comparison.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c23_comparison.pdf")
    return runs, summ


# --------------------------------------------------------------------------- #
# Robustness check -- 500 extra seeds, outside the protocol (Part D (c))
# --------------------------------------------------------------------------- #

def _final_best_c(job):
    """Pool worker: one run without diagnostics, final best in hundredths."""
    variant, mu, pm, seed = job
    return round(100 * ga(mu=mu, pm=pm, seed=seed, variant=variant,
                          diagnostics=False).best_length)


def part_robust(chosen, c1_summ, c23_summ):
    """Measure the seed uncertainty of C1 and C2/C3 on seeds 100-599.

    This check lies outside the protocol of the assignment.  It runs after
    every decision has been taken and changes none of them: the setting stays
    the one C1 selected on seeds 0-9, and the variants are still compared on
    seeds 10-19.  It only quantifies how reliable those ten-seed answers are.

    Args:
        chosen: The (mu, p_m) selected in C1.
        c1_summ: The C1 summaries (seeds 0-9).
        c23_summ: The C2/C3 summaries (seeds 10-19).

    Returns:
        None. Writes the robustness table, CSVs and macros.
    """
    print(f"Robustness check (seeds {EXTRA_SEEDS[0]}-{EXTRA_SEEDS[-1]}, outside the protocol)")
    settings = [(mu, pm) for mu in MUS for pm in PMS]
    jobs = [("plain", mu, pm, s) for mu, pm in settings for s in EXTRA_SEEDS]
    jobs += [(v, *chosen, s) for v in ("distinct", "memetic") for s in EXTRA_SEEDS]
    with Pool() as pool:                   # results do not depend on the process count
        out = pool.map(_final_best_c, jobs, chunksize=25)
    Lc = {}
    for (v, mu, pm, _), x in zip(jobs, out):
        Lc.setdefault((v, mu, pm), []).append(x)
    write_csv("robust_per_seed.csv", ["variant", "mu", "pm", "seed", "best_length"],
              [{"variant": v, "mu": mu, "pm": pm, "seed": s, "best_length": fmt(x / 100)}
               for (v, mu, pm, s), x in zip(jobs, out)])

    def ci(key):
        x = np.array(Lc[key]) / 100
        sd = float(np.std(x, ddof=1))
        return float(np.mean(x)), 1.96 * sd / math.sqrt(len(x)), sd

    # A C1-sized tuning on each block of ten consecutive extra seeds, with the
    # C1 rule (smallest integer sum, ties to smaller mu, then smaller p_m).
    n_blocks = len(EXTRA_SEEDS) // BLOCK
    picks = Counter()
    for b in range(n_blocks):
        sums = {k: sum(Lc[("plain", *k)][b * BLOCK:(b + 1) * BLOCK]) for k in settings}
        picks[min(sums, key=lambda k: (sums[k], k[0], k[1]))] += 1
    total = {k: sum(Lc[("plain", *k)]) for k in settings}
    ranked = sorted(settings, key=lambda k: (total[k], k[0], k[1]))
    best, runner = ranked[0], ranked[1]
    assert best == chosen, "report text assumes the selection is also best on the extra seeds"

    rows, summary = [], []
    for k in settings:
        m, h, sd = ci(("plain", *k))
        summary.append({"variant": "plain", "mu": k[0], "pm": k[1], "mean": fmt(m, 4),
                        "ci95": fmt(h, 4), "std": fmt(sd, 4),
                        "best": fmt(min(Lc[("plain", *k)]) / 100), "blocks_picked": picks[k]})
        bold = (lambda t: r"\textbf{%s}" % t) if k == chosen else (lambda t: t)
        rows.append(f"{k[0]} & {k[1]:.2f}{r'$^\star$' if k == chosen else ''} & "
                    f"{fmt(c1_summ[k]['mean'], 3)} & {bold(fmt(m, 3))} & {fmt(h, 3)} & "
                    f"{fmt(sd, 3)} & {picks[k]} \\\\")
    write_tex("tab_robust.tex", "\n".join(rows) + "\n")

    plain = np.array(Lc[("plain", *chosen)])
    dist, mem = np.array(Lc[("distinct", *chosen)]), np.array(Lc[("memetic", *chosen)])
    run_ = np.array(Lc[("plain", *runner)])
    rw, _, rl, rp = sign_test(plain - run_)          # a win: the selected setting is shorter
    dw, _, dl, dp = sign_test(dist - plain)
    mw, _, ml, mp = sign_test(mem - plain)
    assert dw > dl and ml == len(EXTRA_SEEDS), "report text assumes these directions"
    for v in ("distinct", "memetic"):
        m, h, sd = ci((v, *chosen))
        summary.append({"variant": v, "mu": chosen[0], "pm": chosen[1], "mean": fmt(m, 4),
                        "ci95": fmt(h, 4), "std": fmt(sd, 4),
                        "best": fmt(min(Lc[(v, *chosen)]) / 100), "blocks_picked": ""})
    write_csv("robust_summary.csv", list(summary[0].keys()), summary)

    m_sel, h_sel, _ = ci(("plain", *chosen))
    m_run, _, _ = ci(("plain", *runner))
    m_dist, h_dist, _ = ci(("distinct", *chosen))
    m_mem, h_mem, _ = ci(("memetic", *chosen))
    others = n_blocks - picks[chosen] - picks[runner]
    write_tex("val_robust.tex", macros([
        ("rSeedLo", str(EXTRA_SEEDS[0])), ("rSeedHi", str(EXTRA_SEEDS[-1])),
        ("rNSeeds", str(len(EXTRA_SEEDS))), ("rNBlocks", str(n_blocks)),
        ("rNRuns", thousands(len(jobs))),
        ("rSelMean", fmt(m_sel, 3)), ("rSelCI", fmt(h_sel, 3)),
        ("rSelPicks", str(picks[chosen])),
        ("rRunner", f"$\\mu={runner[0]}$, $p_m={runner[1]:.2f}$"),
        ("rRunnerMean", fmt(m_run, 3)), ("rRunnerPicks", str(picks[runner])),
        ("rMuPicks", str(sum(c for k, c in picks.items() if k[0] == chosen[0]))),
        ("rOtherPicks", str(others)), ("rOtherPicksWord", "one" if others == 1 else str(others)),
        ("rRunnerGap", fmt(m_run - m_sel, 3)),
        ("rRunW", str(rw)), ("rRunL", str(rl)), ("rRunP", p_text(rp)),
        ("rTuneGap", fmt(m_sel - c1_summ[chosen]["mean"], 3)),
        ("rDistMean", fmt(m_dist, 3)), ("rDistCI", fmt(h_dist, 3)),
        ("rDistW", str(dw)), ("rDistL", str(dl)), ("rDistP", p_text(dp)),
        ("rDistGap", fmt(c23_summ["distinct"]["mean"] - m_dist, 3)),
        ("rPlainGap", fmt(m_sel - c23_summ["plain"]["mean"], 3)),
        ("rMemMean", fmt(m_mem, 3)), ("rMemCI", fmt(h_mem, 3)), ("rMemL", str(ml)),
    ]))
    print(f"  {len(jobs)} runs; selected {chosen} mean {m_sel:.3f} (picked in "
          f"{picks[chosen]}/{n_blocks} blocks), runner-up {runner} {m_run:.3f} "
          f"({picks[runner]}/{n_blocks}); distinct {m_dist:.3f} W/L {dw}/{dl}; "
          f"memetic {m_mem:.3f} loses {ml}")


# --------------------------------------------------------------------------- #
# Part D -- earlier assignments, for context only
# --------------------------------------------------------------------------- #

def part_d(c23_summ, chosen):
    """Collect the Assignment 1 and 2 numbers quoted in Part D.

    Args:
        c23_summ: The C2/C3 summaries.
        chosen: The frozen (mu, p_m).

    Returns:
        None. Writes the comparison table and the Part D macros.
    """
    print("Part D (earlier assignments, quoted for context)")
    with open(os.path.join(A1_RESULTS, "c3_comparison.csv"), newline="") as fh:
        a1 = list(csv.DictReader(fh))
    sa_base, sa_rec = a1[0], a1[1]
    with open(os.path.join(A2_RESULTS, "c2_random_summary.csv"), newline="") as fh:
        a2 = {r["range"]: r for r in csv.DictReader(fh)}
    with open(os.path.join(A2_RESULTS, "c1_tenure.csv"), newline="") as fh:
        a2c1 = {int(r["d"]): r for r in csv.DictReader(fh)}
    with open(os.path.join(A2_RESULTS, "c2_random_per_seed.csv"), newline="") as fh:
        a2seed = [r for r in csv.DictReader(fh) if r["dmin"] == "2" and r["dmax"] == "5"]
    ts_rand = a2["[2,5]"]
    ts_evals_reach = max(int(r["best_iteration"]) for r in a2seed) * 170
    ts_base = a2c1[7]

    rows = [
        (r"SA, baseline schedule (A1)", thousands(int(sa_base["moves"])), "10",
         sa_base["best"], sa_base["mean"], sa_base["std"]),
        (r"SA, recommended schedule (A1)", thousands(int(sa_rec["moves"])), "10",
         sa_rec["best"], sa_rec["mean"], sa_rec["std"]),
        (r"TS, fixed $d=7$ (A2)", thousands(100 * 170), "1 (determ.)",
         ts_base["best_length"], ts_base["best_length"], "--"),
        (r"TS, random $d\in[2,5]$ (A2)", thousands(100 * 170), "10",
         fmt(float(ts_rand["best"])), fmt(float(ts_rand["mean"]), 3), fmt(float(ts_rand["std"]), 3)),
    ]
    for v in VARIANTS:
        s = c23_summ[v]
        short = {"plain": "plain", "distinct": "distinct-cycle", "memetic": "memetic"}[v]
        rows.append((f"GA, {short} (A3)", thousands(BUDGET), "10",
                     fmt(s["best"]), fmt(s["mean"], 3), fmt(s["std"], 3)))
    write_tex("tab_d.tex", "\n".join(" & ".join(r) + r" \\" for r in rows) + "\n")
    write_tex("val_d.tex", macros([
        ("eSABaseMean", sa_base["mean"]), ("eSABaseMoves", thousands(int(sa_base["moves"]))),
        ("eSARecMean", sa_rec["mean"]), ("eSARecBest", sa_rec["best"]),
        ("eSARecStd", sa_rec["std"]), ("eSARecMoves", thousands(int(sa_rec["moves"]))),
        ("eTSBest", ts_base["best_length"]), ("eTSEvals", thousands(100 * 170)),
        ("eTSRandMean", fmt(float(ts_rand["mean"]), 3)),
        ("eTSReachEvals", thousands(ts_evals_reach)),
    ]))
    print(f"  SA (A1) recommended mean {sa_rec['mean']} in {sa_rec['moves']} evaluations; "
          f"TS (A2) {ts_base['best_length']} in 17000")


# --------------------------------------------------------------------------- #

def main():
    """Run every part in order and regenerate all results, tables and figures.

    Returns:
        None.
    """
    print(f"distance matrix built once; baseline tour length = "
          f"{INSTANCE.tour_length(BASELINE_TOUR):.2f} (check value 94.15); "
          f"{len(NB)} valid 2-opt moves\n")
    part_a()
    part_b()
    c1_runs, c1_summ, chosen = part_c1()
    _, c23_summ = part_c23(chosen, c1_summ)
    part_robust(chosen, c1_summ, c23_summ)
    part_d(c23_summ, chosen)
    write_tex("val_common.tex", macros([
        ("Budget", thousands(BUDGET)), ("MuBase", str(MU_BASELINE)),
        ("PcBase", f"{PC_BASELINE:.2f}"), ("PmBase", f"{PM_BASELINE:.2f}"),
        ("LsEvery", str(LS_EVERY)), ("NMoves", str(len(NB))),
    ]))
    print("\nall experiments finished.")


if __name__ == "__main__":
    main()
