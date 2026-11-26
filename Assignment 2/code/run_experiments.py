"""
IE 58006 -- Assignment #2: reproduce every number, table and figure of the report.

    python3 run_experiments.py

Writes
    ../results/*.csv, *.json, *.txt   raw numbers
    ../report/tab_*.tex               LaTeX table bodies included by the report
    ../report/val_*.tex               LaTeX macros holding every number in the prose
    ../figures/*.pdf                  figures
Nothing in the report is typed by hand; every value comes from this script.
"""

from __future__ import annotations

import csv
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ts_tsp import (
    BASELINE_TOUR, CITY_COORDS, EPS, LMAX_BASELINE, TENURE_BASELINE, FixedTenure,
    RandomTenure, TabuMemory, TabuSearch, TSPInstance, TwoOptNeighbourhood,
    is_two_opt_local_optimum, steepest_descent,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")
REPORT = os.path.join(HERE, "..", "report")
A1_RESULTS = os.path.join(HERE, "..", "..", "Assignment 1", "results")
for _d in (RESULTS, FIGURES, REPORT):
    os.makedirs(_d, exist_ok=True)

TENURES = [0, 1, 3, 5, 7, 10, 15, 20]                  # C1
RANGES = [(2, 5), (5, 10), (7, 14), (10, 18)]          # C2
SEEDS = list(range(10))                                # C2: seeds 0, 1, ..., 9
PENALTIES = [0.0, 0.05, 0.10, 0.20, 0.40]              # C3 (with d = 0)

INSTANCE = TSPInstance()
D = INSTANCE.D
NB = TwoOptNeighbourhood(INSTANCE)

# Matplotlib: keep every figure readable in print.
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})

# Categorical slots of a colour-blind-validated palette, used in fixed order:
# slot 1 = current tour / fixed tenure, slot 2 = best-so-far / randomised tenure.
C_CUR, C_BEST, C_3, C_REF = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def write_csv(name, fieldnames, rows):
    """Write one result table to `results/`.

    Args:
        name: File name, e.g. "c1_tenure.csv".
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


def stats(values):
    """Summarise the final best lengths of a set of runs.

    Args:
        values: The per-seed best tour lengths.

    Returns:
        A tuple (min, mean, std, max); "std" is the sample standard deviation
        (ddof = 1), since the ten seeds are a sample of runs.
    """
    a = np.asarray(values, dtype=float)
    return float(a.min()), float(a.mean()), float(a.std(ddof=1)), float(a.max())


def ts(d=TENURE_BASELINE, F=0.0, seed=None, rand=None, **kw):
    """Perform one TS run on the baseline instance and initial tour.

    Args:
        d: Fixed tabu duration (ignored if `rand` is given).
        F: Frequency-penalty factor.
        seed: Seed of the run's generator (used by a random tenure only).
        rand: Optional (dmin, dmax) pair for a randomised tenure.
        **kw: Forwarded to `TabuSearch` (trace_first, keep_history, lmax).

    Returns:
        The `TSResult` of the run.
    """
    tenure = RandomTenure(*rand) if rand is not None else FixedTenure(d)
    return TabuSearch(INSTANCE, tenure, F=F, seed=seed, **kw).run(BASELINE_TOUR)


def tour_str(tour):
    """Returns: The tour's cities separated by commas, with the return to the
    first city appended."""
    return ", ".join(str(c) for c in tour) + f", {tour[0]}"


def edge_str(e):
    """Returns: An edge written as (u,v)."""
    return f"({e[0]},{e[1]})"


def replay(res):
    """Rebuild the current tour before every iteration of a run.

    Args:
        res: A run whose history was kept.

    Returns:
        A list `tours` with tours[l] = the current tour at the *start* of
        iteration l (tours[0] is unused and equals the initial tour).
    """
    h = res.history
    tour, tours = list(BASELINE_TOUR), [list(BASELINE_TOUR)]
    for l in range(1, len(h["iteration"])):
        tours.append(tour)
        tour = NB.apply(tour, (int(h["i"][l]), int(h["j"][l])))
    assert abs(INSTANCE.tour_length(tour) - res.final_length) < 1e-6
    return tours


def mean_current_after(res, start):
    """Returns: The average current length over iterations start+1, ..., l_max."""
    return float(np.mean(res.history["current_length"][start + 1:]))


# --------------------------------------------------------------------------- #
# Part A -- the hand calculations, recomputed so the report cannot drift
# --------------------------------------------------------------------------- #

S_A1 = [0, 7, 6, 15, 16, 17, 14, 13, 18, 19, 12, 11, 10, 3, 2, 9, 4, 5, 8, 1]


def part_a():
    """Recompute the Part A hand calculations.

    A1: the four distances, Delta and the new length, cross-checked by applying
    the move; the tenure window from `TabuMemory` itself. A2: admissibility
    from `TabuSearch.admissible` itself.

    Returns:
        A dict with every value the report quotes for Part A.
    """
    print("Part A")
    out = {}
    d102, d39, d103, d29 = D[10, 2], D[3, 9], D[10, 3], D[2, 9]
    delta = d102 + d39 - d103 - d29
    f_s = INSTANCE.tour_length(S_A1)
    i, j = S_A1.index(10), S_A1.index(2)                 # the move is (i, j) = (12, 14)
    removed, inserted = NB.edges(S_A1, (i, j))
    assert removed == ((10, 3), (2, 9)) and inserted == ((10, 2), (3, 9))
    s_new = NB.apply(S_A1, (i, j))
    # s of Part A1 is exactly where steepest descent from the baseline tour stops
    assert steepest_descent(INSTANCE, BASELINE_TOUR)[0] == S_A1
    assert abs(INSTANCE.tour_length(s_new) - (f_s + delta)) < 1e-9

    # Is s a 2-opt local optimum, and where does this move rank among its 170 moves?
    deltas = sorted((round(NB.delta(S_A1, m), 10), m) for m in NB.moves)
    rank = 1 + [m for _, m in deltas].index((i, j))
    second = deltas[1]

    # The tenure convention, read off the implementation itself.
    mem = TabuMemory(INSTANCE.n)
    for e in removed:
        mem.forbid(*e, 12, 5)
    window = [l for l in range(13, 30) if mem.is_tabu(10, 3, l) or mem.is_tabu(2, 9, l)]
    first_free = min(l for l in range(13, 30) if not (mem.is_tabu(10, 3, l) or mem.is_tabu(2, 9, l)))
    assert window == [13, 14, 15, 16, 17] and first_free == 18

    # A2: four candidate moves at iteration 30.
    cur_a2, best_a2 = 41.90, 41.15
    a2 = []
    for name, dlt, tabu in (("M1", -0.90, True), ("M2", -0.60, False),
                            ("M3", +0.10, False), ("M4", -0.20, True)):
        cand = round(cur_a2 + dlt, 2)
        adm, asp = TabuSearch.admissible(tabu, cand, best_a2)
        a2.append({"move": name, "delta": dlt, "cand": cand, "tabu": tabu,
                   "beats_best": cand < best_a2 - EPS, "admissible": adm, "aspired": asp})
    chosen = min((r for r in a2 if r["admissible"]), key=lambda r: r["delta"])
    chosen_no_asp = min((r for r in a2 if not r["tabu"]), key=lambda r: r["delta"])
    new_cur = chosen["cand"]
    new_best = min(best_a2, new_cur)

    out.update({
        "d_10_2": d102, "d_3_9": d39, "d_10_3": d103, "d_2_9": d29, "delta": delta,
        "f_s": f_s, "f_new": f_s + delta, "move": [i, j], "s_new": s_new,
        "strict_local_optimum": is_two_opt_local_optimum(INSTANCE, S_A1, strict=True),
        "rank_of_move": rank, "second_best_delta": second[0], "second_best_move": list(second[1]),
        "tabu_window": window, "first_free": first_free,
        "a2": a2, "a2_selected": chosen["move"], "a2_new_current": new_cur,
        "a2_new_best": new_best, "a2_selected_without_aspiration": chosen_no_asp["move"],
    })
    with open(os.path.join(RESULTS, "part_a.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"  A1: Delta = {delta:+.2f}, new length {f_s + delta:.2f}, rank {rank} of 170")

    yn = lambda b: "yes" if b else "no"
    write_tex("tab_a2.tex", "\n".join(
        f"{r['move']} & ${sgn(r['delta'])}$ & {fmt(r['cand'])} & {yn(r['tabu'])} & "
        f"{yn(r['beats_best'])} & "
        + (r"\textbf{yes} (aspiration)" if r["aspired"] else
           ("yes" if r["admissible"] else r"\textbf{no} (tabu, not aspired)"))
        + r" \\" for r in a2) + "\n")

    write_tex("val_a.tex", macros([
        ("aDTenTwo", fmt(d102)), ("aDThreeNine", fmt(d39)),
        ("aDTenThree", fmt(d103)), ("aDTwoNine", fmt(d29)),
        ("aDelta", sgn(delta)), ("aFs", fmt(f_s)), ("aFnew", fmt(f_s + delta)),
        ("aI", str(i)), ("aJ", str(j)),
        ("aSnew", ", ".join(map(str, s_new + [s_new[0]]))),
        ("aSecondDelta", sgn(second[0])),
        ("aSecondMove", f"({second[1][0]},{second[1][1]})"),
        ("aWindow", ", ".join(map(str, window))), ("aFirstFree", str(first_free)),
        ("aTwoSel", chosen["move"]), ("aTwoNewCur", fmt(new_cur)),
        ("aTwoNewBest", fmt(new_best)), ("aTwoSelNoAsp", chosen_no_asp["move"]),
        ("aTwoNoAspLen", fmt(chosen_no_asp["cand"])),
    ]))
    return out


# --------------------------------------------------------------------------- #
# Part B -- baseline run (d = 7, l_max = 100)
# --------------------------------------------------------------------------- #

def plot_tour(ax, tour, title):
    """Draw a closed tour over the city coordinates.

    Args:
        ax: The axes to draw on.
        tour: The tour to draw.
        title: Title placed above the panel.

    Returns:
        None. `ax` is modified in place.
    """
    pts = CITY_COORDS[list(tour) + [tour[0]]]
    ax.plot(pts[:, 0], pts[:, 1], "-", color=C_CUR, lw=1.2, zorder=1)
    ax.scatter(CITY_COORDS[:, 0], CITY_COORDS[:, 1], s=95, color="white",
               edgecolor="black", zorder=2, linewidths=0.8)
    for idx, (x, y) in enumerate(CITY_COORDS):
        ax.text(x, y, str(idx), ha="center", va="center", fontsize=6.5, zorder=3)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.grid(alpha=0.15)


def part_b():
    """Run and report the baseline run of Part B (d = 7, l_max = 100).

    Writes the B5 trace table, the best tour, the evolution and tour figures.

    Returns:
        A pair (result, descent) with the baseline `TSResult` (history kept)
        and the steepest-descent reference (tour, length, iterations).
    """
    print(f"Part B (baseline run, d = {TENURE_BASELINE}, l_max = {LMAX_BASELINE})")
    res = ts(d=TENURE_BASELINE, trace_first=15)
    h = res.history
    descent = steepest_descent(INSTANCE, BASELINE_TOUR)
    assert res.n_default_aspiration == 0

    rows, tex = [], []
    for r in res.trace:
        rem, ins = r["removed_edges"], r["inserted_edges"]
        rows.append({
            "iteration": r["iteration"], "i": r["i"], "j": r["j"],
            "removed_edges": " ".join(map(edge_str, rem)),
            "inserted_edges": " ".join(map(edge_str, ins)),
            "delta": fmt(r["delta"]), "tabu": r["tabu"], "aspiration": r["aspired"],
            "tabu_candidates": r["n_tabu"],
            "current_length": fmt(r["current_length"]),
            "best_length": fmt(r["best_length"]),
        })
        tex.append(
            f"{r['iteration']} & ({r['i']},{r['j']}) & "
            f"{edge_str(rem[0])},{edge_str(rem[1])} & {edge_str(ins[0])},{edge_str(ins[1])} & "
            f"${sgn(r['delta'])}$ & {'yes' if r['tabu'] else 'no'} & "
            f"{'yes' if r['aspired'] else ('no' if r['tabu'] else '--')} & {r['n_tabu']} & "
            f"{fmt(r['current_length'])} & {fmt(r['best_length'])} \\\\")
    write_csv("b5_first15_iterations.csv", list(rows[0].keys()), rows)
    write_tex("tab_b5.tex", "\n".join(tex) + "\n")

    assert replay(res)[descent[2] + 1] == S_A1          # on s after the descent phase
    asp_its = [int(k) for k in np.where(h["aspired"])[0]]
    worse = h["delta"][1:][h["delta"][1:] > EPS]
    with open(os.path.join(RESULTS, "b5_best_tour.txt"), "w") as fh:
        fh.write(f"best tour     : {tour_str(res.best_tour)}\n")
        fh.write(f"best length   : {res.best_length:.2f}\n")
        fh.write(f"found at it.  : {res.best_iteration}\n")
        fh.write(f"initial       : {res.initial_length:.2f}\n")
        fh.write(f"final current : {res.final_length:.2f}\n")
        fh.write(f"worsening     : {res.n_worsening}\n")
        fh.write(f"aspiration    : {res.n_aspiration_used} (iterations {asp_its})\n")

    write_tex("val_b.tex", macros([
        ("bInitLen", fmt(res.initial_length)), ("bBestLen", fmt(res.best_length)),
        ("bBestIt", str(res.best_iteration)), ("bBestTour", tour_str(res.best_tour)),
        ("bFinalLen", fmt(res.final_length)),
        ("bImprovePct", fmt(100 * (res.initial_length - res.best_length) / res.initial_length, 1)),
        ("bWorse", str(res.n_worsening)), ("bImpr", str(res.n_improving)),
        ("bNeutral", str(res.n_neutral)),
        ("bAsp", str(res.n_aspiration_used)),
        ("bAspIts", ", ".join(map(str, asp_its[:-1])) + f" and {asp_its[-1]}"),
        ("bAspCand", str(res.n_aspired_candidates)),
        ("bRepeat", str(res.n_repeated_visits)), ("bDistinct", str(res.n_distinct_tours)),
        ("bMeanTabu", fmt(res.mean_tabu_candidates, 1)),
        ("bMeanTabuPct", fmt(100 * res.mean_tabu_candidates / len(NB), 1)),
        ("bWorseMean", fmt(float(worse.mean()))), ("bWorseMax", fmt(float(worse.max()))),
        ("bDescLen", fmt(descent[1])), ("bDescIt", str(descent[2])),
        ("bBelowDesc", fmt(descent[1] - res.best_length)),
        ("bFinalLoss", fmt(res.final_length - res.best_length)),
        ("bBestEvals", f"{res.best_iteration * len(NB):,}".replace(",", "\\,")),
        ("bMoves", str(len(NB))), ("bEvals", f"{len(NB) * LMAX_BASELINE:,}".replace(",", "\\,")),
    ]))

    # ---- B5 figure 1: current / best-so-far vs iteration -------------------- #
    it, cur, best = h["iteration"], h["current_length"], h["best_length"]
    wmask = np.concatenate(([False], h["delta"][1:] > EPS))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1, 1.6]})
    for ax, lo in ((axes[0], 0), (axes[1], descent[2] - 2)):
        sl = slice(lo, None)
        ax.plot(it[sl], cur[sl], color=C_CUR, lw=1.0, label="current $f(s)$")
        ax.plot(it[sl], best[sl], color=C_BEST, lw=2.0, label="best-so-far $f(s^*)$")
        ax.set_xlabel("iteration $l$"); ax.set_ylabel("tour length")
        ax.set_xlim(lo, LMAX_BASELINE)
    ax = axes[1]
    ax.scatter(it[wmask], cur[wmask], s=10, color=C_CUR, zorder=3,
               label=f"worsening move selected ({res.n_worsening})")
    ax.scatter(it[h["aspired"]], cur[h["aspired"]], s=60, facecolor="none",
               edgecolor="black", lw=1.0, zorder=4,
               label=f"tabu move admitted by aspiration ({res.n_aspiration_used})")
    ax.axhline(descent[1], color=C_REF, ls="--", lw=1.0)
    ax.text(LMAX_BASELINE, descent[1] - 0.12, f"steepest descent stops at {descent[1]:.2f}",
            ha="right", va="top", fontsize=7, color="#52514e")
    ax.set_ylim(best.min() - 0.6, cur[lo:].max() + 2.6)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_title("whole run", fontsize=9)
    axes[1].set_title(f"zoom on iterations {descent[2] - 2}–{LMAX_BASELINE}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "b5_evolution.pdf"))
    plt.close(fig)
    print("  wrote ../figures/b5_evolution.pdf")

    # ---- B5 figure 2: initial tour vs final best tour ----------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    plot_tour(axes[0], BASELINE_TOUR, f"Baseline initial tour, $f = {res.initial_length:.2f}$")
    plot_tour(axes[1], res.best_tour,
              f"Final best tour (iteration {res.best_iteration}), $f = {res.best_length:.2f}$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "b5_tours.pdf"))
    plt.close(fig)
    print("  wrote ../figures/b5_tours.pdf")

    print(f"  best = {res.best_length:.2f} at iteration {res.best_iteration}; "
          f"worsening {res.n_worsening}; aspiration {res.n_aspiration_used} at {asp_its}")
    return res, descent


def part_b4_aspiration():
    """What aspiration buys: the same runs with the criterion switched off.

    The variant without aspiration is a reference only; it never guides or
    tunes the search.

    Returns:
        A list of rows (configuration, best with / without aspiration).
    """
    print("B4 (aspiration on / off)")
    rows = []
    for d in (3, 5, TENURE_BASELINE, 10):
        on, off = ts(d=d, trace_first=0), ts(d=d, trace_first=0, aspiration=False)
        rows.append({"config": f"fixed d={d}", "runs": 1,
                     "with_best": fmt(on.best_length), "with_it": on.best_iteration,
                     "without_best": fmt(off.best_length), "without_it": off.best_iteration})
    for rng_ in RANGES[:2]:
        on = [ts(rand=rng_, seed=s, trace_first=0, keep_history=False) for s in SEEDS]
        off = [ts(rand=rng_, seed=s, trace_first=0, keep_history=False, aspiration=False)
               for s in SEEDS]
        rows.append({"config": f"random d in [{rng_[0]},{rng_[1]}]", "runs": len(SEEDS),
                     "with_best": fmt(float(np.mean([r.best_length for r in on])), 3),
                     "with_it": fmt(float(np.mean([r.best_iteration for r in on])), 1),
                     "without_best": fmt(float(np.mean([r.best_length for r in off])), 3),
                     "without_it": fmt(float(np.mean([r.best_iteration for r in off])), 1)})
    for r in rows:
        print(f"  {r['config']}: with {r['with_best']} / without {r['without_best']}")
    write_csv("b4_aspiration.csv", list(rows[0].keys()), rows)

    def label(c):
        if c.startswith("fixed"):
            return f"fixed $d={c.split('=')[1]}$"
        lo_hi = c.split("[")[1].rstrip("]")
        return f"random $d\\in[{lo_hi}]$ (mean of 10 seeds)"
    write_tex("tab_b4.tex", "\n".join(
        f"{label(r['config'])} & {r['with_best']} & {r['with_it']} & {r['without_best']} & "
        f"{r['without_it']} \\\\" for r in rows) + "\n")
    base = next(r for r in rows if r["config"] == f"fixed d={TENURE_BASELINE}")
    ten = next(r for r in rows if r["config"] == "fixed d=10")
    write_tex("val_b4.tex", macros([
        ("bNoAspSeven", base["without_best"]), ("bNoAspTen", ten["without_best"]),
        ("bNoAspLoss", fmt(float(base["without_best"]) - float(base["with_best"]))),
        ("bNoAspTenIt", str(ten["without_it"])),
    ]))
    return rows


# --------------------------------------------------------------------------- #
# Part C1 -- fixed tabu duration
# --------------------------------------------------------------------------- #

def part_c1(descent):
    """Sweep the fixed tabu duration d at l_max = 100 (deterministic runs).

    Args:
        descent: The steepest-descent reference (tour, length, iterations).

    Returns:
        A dict mapping d to its `TSResult` (history kept).
    """
    print("Part C1 (fixed tabu duration)")
    runs = {d: ts(d=d, trace_first=0) for d in TENURES}
    start = descent[2]                               # iterations after the descent phase
    rows = []
    for d, r in runs.items():
        assert r.n_default_aspiration == 0
        rows.append({
            "d": d, "best_length": fmt(r.best_length), "best_iteration": r.best_iteration,
            "worsening": r.n_worsening, "neutral": r.n_neutral,
            "aspiration_used": r.n_aspiration_used,
            "repeated_visits": r.n_repeated_visits, "distinct_tours": r.n_distinct_tours,
            "first_repeat": r.first_repeat if r.first_repeat is not None else "",
            "mean_tabu_moves": fmt(r.mean_tabu_candidates, 1),
            "mean_tabu_pct": fmt(100 * r.mean_tabu_candidates / len(NB), 1),
            "its_all_improving_tabu": r.n_improving_forbidden,
            "mean_current_after_descent": fmt(mean_current_after(r, start)),
            "final_current": fmt(r.final_length), "ties": r.n_ties,
        })
        print(f"  d={d:2d}: best={r.best_length:.2f} (it {r.best_iteration:3d}) "
              f"worse={r.n_worsening} asp={r.n_aspiration_used} rep={r.n_repeated_visits} "
              f"tabu%={100 * r.mean_tabu_candidates / len(NB):.1f}")
    write_csv("c1_tenure.csv", list(rows[0].keys()), rows)
    write_tex("tab_c1.tex", "\n".join(
        f"{r['d']} & {r['best_length']} & {r['best_iteration']} & {r['worsening']} & "
        f"{r['aspiration_used']} & {r['repeated_visits']} & {r['distinct_tours']} & "
        f"{r['mean_tabu_pct']} & {r['its_all_improving_tabu']} & "
        f"{r['mean_current_after_descent']} \\\\" for r in rows) + "\n")

    # the 2-cycle of d = 0: the two lengths it alternates between
    h0 = runs[0].history["current_length"]
    cyc = sorted(set(np.round(h0[start:], 2)))
    r7 = runs[TENURE_BASELINE]
    write_tex("val_c1.tex", macros([
        ("cZeroCycleLo", fmt(cyc[0])), ("cZeroCycleHi", fmt(cyc[-1])),
        ("cZeroCycleN", str(len(cyc))),
        ("cZeroFirstRep", str(runs[0].first_repeat)),
        ("cZeroRep", str(runs[0].n_repeated_visits)),
        ("cZeroDistinct", str(runs[0].n_distinct_tours)),
        ("cOneRep", str(runs[1].n_repeated_visits)),
        ("cThreeRep", str(runs[3].n_repeated_visits)),
        ("cFiveRep", str(runs[5].n_repeated_visits)),
        ("cMaxDistinct", str(LMAX_BASELINE + 1)),
        ("cTwentyTabuPct", fmt(100 * runs[20].mean_tabu_candidates / len(NB), 1)),
        ("cTwentyFinal", fmt(runs[20].final_length)),
        ("cTwentyMeanCur", fmt(mean_current_after(runs[20], start))),
        ("cFiveMeanCur", fmt(mean_current_after(runs[5], start))),
        ("cSevenMeanCur", fmt(mean_current_after(r7, start))),
        ("cZeroMeanCur", fmt(mean_current_after(runs[0], start))),
        ("cLongBest", fmt(runs[10].best_length)), ("cLongBestIt", str(runs[10].best_iteration)),
        ("cStart", str(start)),
    ]))

    # ---- C1 figure: quality, cycling and restriction vs d ------------------- #
    ds = np.array(TENURES)
    x = np.arange(len(ds))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    ax = axes[0]
    ax.plot(x, [runs[d].best_length for d in ds], "o-", color=C_CUR, lw=1.6, ms=5)
    ax.axhline(descent[1], color=C_REF, ls="--", lw=1.0)
    ax.text(len(ds) - 1, descent[1] - 0.02, "steepest descent", ha="right", va="top",
            fontsize=7, color="#52514e")
    ax.set_ylabel("best length after 100 iterations")
    ax.set_title("(a) solution quality", fontsize=9)
    ax = axes[1]
    reps = [runs[d].n_repeated_visits for d in ds]
    ax.bar(x, reps, color=C_CUR, width=0.6)
    for xi, v in zip(x, reps):
        ax.text(xi, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("repeated-tour visits")
    ax.set_title("(b) cycling", fontsize=9)
    ax = axes[2]
    pct = [100 * runs[d].mean_tabu_candidates / len(NB) for d in ds]
    ax.bar(x, pct, color=C_CUR, width=0.6)
    for xi, v in zip(x, pct):
        ax.text(xi, v, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, max(pct) * 1.2)
    ax.set_ylabel("% of the 170 moves tabu (mean)")
    ax.set_title("(c) restriction", fontsize=9)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([str(d) for d in ds])
        ax.set_xlabel("tabu duration $d$")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c1_tenure.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c1_tenure.pdf")
    return runs


def plot_trajectories(c1_runs, c3_runs, descent):
    """Four trajectories side by side: cycling, balanced, over-restricted, and
    frequency memory without a tabu list.

    Args:
        c1_runs: The fixed-tenure runs of C1, keyed by d.
        c3_runs: The frequency-memory runs of C3, keyed by F.
        descent: The steepest-descent reference.

    Returns:
        None. The figure is written.
    """
    F_show = PENALTIES[-1]
    panels = ((c1_runs[0], "(a) $d=0$, $F=0$"),
              (c1_runs[5], "(b) $d=5$, $F=0$"),
              (c1_runs[20], "(c) $d=20$, $F=0$"),
              (c3_runs[F_show], f"(d) $d=0$, $F={F_show:.2f}$"))
    lo = descent[2] - 2
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 4.4), sharex=True, sharey=True)
    for ax, (r, title) in zip(axes.flat, panels):
        h = r.history
        ax.plot(h["iteration"][lo:], h["current_length"][lo:], color=C_CUR, lw=1.0,
                label="current")
        ax.plot(h["iteration"][lo:], h["best_length"][lo:], color=C_BEST, lw=2.0,
                label="best-so-far")
        ax.set_title(f"{title}, best {r.best_length:.2f}, "
                     f"{r.n_repeated_visits} repeated visits", fontsize=8.5, loc="left")
        ax.set_xlim(lo, LMAX_BASELINE)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    for ax in axes[1]:
        ax.set_xlabel("iteration $l$")
    for ax in axes[:, 0]:
        ax.set_ylabel("tour length")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c_trajectories.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c_trajectories.pdf")


# --------------------------------------------------------------------------- #
# Part C2 -- randomised tabu duration
# --------------------------------------------------------------------------- #

def part_c2(c1_runs):
    """Randomised tenure d ~ U{dmin, ..., dmax}, seeds 0-9, l_max = 100.

    Args:
        c1_runs: The fixed-tenure runs of C1, for the comparison.

    Returns:
        A dict mapping (dmin, dmax) to the list of ten `TSResult`s.
    """
    print("Part C2 (randomised tabu duration)")
    out, per_seed, summ = {}, [], []
    for rng_ in RANGES:
        runs = [ts(rand=rng_, seed=s, trace_first=0, keep_history=True) for s in SEEDS]
        out[rng_] = runs
        for s, r in zip(SEEDS, runs):
            assert r.n_default_aspiration == 0
            assert set(r.history["tenure"][1:]) <= set(range(rng_[0], rng_[1] + 1))
            per_seed.append({
                "dmin": rng_[0], "dmax": rng_[1], "seed": s,
                "best_length": fmt(r.best_length), "best_iteration": r.best_iteration,
                "worsening": r.n_worsening, "aspiration_used": r.n_aspiration_used,
                "repeated_visits": r.n_repeated_visits, "distinct_tours": r.n_distinct_tours,
                "mean_drawn_tenure": fmt(float(np.mean(r.history["tenure"][1:]))),
                "ties": r.n_ties,
            })
        b, m, sd, w = stats([r.best_length for r in runs])
        fixed_in = [d for d in TENURES if rng_[0] <= d <= rng_[1]]
        summ.append({
            "range": f"[{rng_[0]},{rng_[1]}]", "dmin": rng_[0], "dmax": rng_[1],
            "best": b, "mean": m, "std": sd, "worst": w,
            "mean_worsening": float(np.mean([r.n_worsening for r in runs])),
            "mean_aspiration": float(np.mean([r.n_aspiration_used for r in runs])),
            "mean_repeated": float(np.mean([r.n_repeated_visits for r in runs])),
            "mean_best_iteration": float(np.mean([r.best_iteration for r in runs])),
            "fixed_in_range": fixed_in,
            "fixed_best": [c1_runs[d].best_length for d in fixed_in],
        })
        print(f"  [{rng_[0]},{rng_[1]}]: best={b:.2f} mean={m:.3f} std={sd:.3f} worst={w:.2f} "
              f"rep={summ[-1]['mean_repeated']:.1f} it*={summ[-1]['mean_best_iteration']:.1f}")
    write_csv("c2_random_per_seed.csv", list(per_seed[0].keys()), per_seed)
    write_csv("c2_random_summary.csv",
              ["range", "best", "mean", "std", "worst", "mean_worsening", "mean_aspiration",
               "mean_repeated", "mean_best_iteration", "fixed_in_range", "fixed_best"],
              [{**{k: (fmt(v, 3) if isinstance(v, float) else v) for k, v in s.items()
                   if k not in ("dmin", "dmax", "fixed_in_range", "fixed_best")},
                "fixed_in_range": " ".join(map(str, s["fixed_in_range"])),
                "fixed_best": " ".join(fmt(v) for v in s["fixed_best"])} for s in summ])

    write_tex("tab_c2.tex", "\n".join(
        f"$[{s['dmin']},{s['dmax']}]$ & {fmt(s['best'])} & {fmt(s['mean'], 3)} & "
        f"{fmt(s['std'], 3)} & {fmt(s['worst'])} & {fmt(s['mean_aspiration'], 1)} & "
        f"{fmt(s['mean_repeated'], 1)} & {fmt(s['mean_best_iteration'], 1)} & "
        + ", ".join(f"{fmt(v)}\\,($d{{=}}{d}$)" for d, v in zip(s["fixed_in_range"], s["fixed_best"]))
        + r" \\" for s in summ) + "\n")

    overall_min = min(r.best_length for runs in out.values() for r in runs)
    n_hit = {rng_: sum(1 for r in runs if abs(r.best_length - overall_min) < 1e-9)
             for rng_, runs in out.items()}
    s0 = summ[0]
    write_tex("val_c2.tex", macros([
        ("cTwoMin", fmt(overall_min)),
        ("cTwoHitA", str(n_hit[RANGES[0]])), ("cTwoHitB", str(n_hit[RANGES[1]])),
        ("cTwoHitC", str(n_hit[RANGES[2]])), ("cTwoHitD", str(n_hit[RANGES[3]])),
        ("cTwoMeanA", fmt(s0["mean"], 3)), ("cTwoStdA", fmt(s0["std"], 3)),
        ("cTwoItA", fmt(s0["mean_best_iteration"], 1)),
        ("cTwoRepA", fmt(s0["mean_repeated"], 1)),
        ("cTwoMeanB", fmt(summ[1]["mean"], 3)), ("cTwoMeanC", fmt(summ[2]["mean"], 3)),
        ("cTwoMeanD", fmt(summ[3]["mean"], 3)),
        ("cTwoRepD", fmt(summ[3]["mean_repeated"], 1)),
        ("cTwoItMaxA", str(max(r.best_iteration for r in out[RANGES[0]]))),
        ("cTwoEvalsA", f"{max(r.best_iteration for r in out[RANGES[0]]) * len(NB):,}"
                       .replace(",", "\\,")),
    ]))

    # ---- C2 figure: fixed vs randomised tenure on a common d axis ----------- #
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ds = np.array(TENURES)
    rng_seed = np.random.default_rng(12345)          # jitter for the dots only
    for ax, key, ylab in ((axes[0], "best_length", "best length after 100 iterations"),
                          (axes[1], "n_repeated_visits", "repeated-tour visits")):
        ax.plot(ds, [getattr(c1_runs[d], key) for d in ds], "o-", color=C_CUR, lw=1.4,
                ms=5, label="fixed $d$ (deterministic)")
        for k, (s, rng_) in enumerate(zip(summ, RANGES)):
            vals = np.array([getattr(r, key) for r in out[rng_]], dtype=float)
            mid = 0.5 * (rng_[0] + rng_[1])
            ax.scatter(mid + rng_seed.uniform(-0.35, 0.35, len(vals)), vals, s=9,
                       color=C_BEST, alpha=0.55, lw=0, zorder=3)
            ax.errorbar(mid, vals.mean(), xerr=[[mid - rng_[0]], [rng_[1] - mid]],
                        yerr=vals.std(ddof=1), fmt="D", color=C_BEST, ms=5, capsize=3,
                        lw=1.1, zorder=4,
                        label=("random $d\\in[d_{\\min},d_{\\max}]$\n(mean $\\pm$ s.d. "
                               "of 10 seeds)") if k == 0 else None)
        ax.set_xlabel("tabu duration $d$ (random ranges at their mean)")
        ax.set_ylabel(ylab)
    axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_title("(a) solution quality", fontsize=9)
    axes[1].set_title("(b) cycling", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c2_random.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c2_random.pdf")
    return out, summ


# --------------------------------------------------------------------------- #
# Part C3 -- long-term frequency memory (d = 0)
# --------------------------------------------------------------------------- #

def part_c3(c1_runs):
    """Frequency penalty F with d = 0 and l_max = 100.

    Args:
        c1_runs: The fixed-tenure runs of C1 (d = 0 must coincide with F = 0).

    Returns:
        A dict mapping F to its `TSResult` (history kept).
    """
    print("Part C3 (long-term frequency memory, d = 0)")
    runs = {F: ts(d=0, F=F, trace_first=0) for F in PENALTIES}
    # With F = 0 the run must be the d = 0 run of C1, iteration for iteration.
    assert np.allclose(runs[0.0].history["current_length"], c1_runs[0].history["current_length"])

    rows = []
    for F, r in runs.items():
        assert r.n_default_aspiration == 0 and r.n_aspiration_used == 0
        h = r.history
        # distinct undirected edges ever inserted by a move, and the largest count
        ins = {}
        tours = replay(r)
        for l in range(1, len(h["iteration"])):
            _, (e1, e2) = NB.edges(tours[l], (int(h["i"][l]), int(h["j"][l])))
            for e in (e1, e2):
                key = (min(e), max(e))
                ins[key] = ins.get(key, 0) + 1
        # how often the selected move was NOT the raw-best admissible move
        steered = int(np.sum(h["delta"][1:] > h["best_raw_delta"][1:] + EPS))
        rows.append({
            "F": F, "best_length": fmt(r.best_length), "best_iteration": r.best_iteration,
            "distinct_tours": r.n_distinct_tours, "repeated_visits": r.n_repeated_visits,
            "first_repeat": r.first_repeat if r.first_repeat is not None else "",
            "worsening": r.n_worsening, "distinct_edges_inserted": len(ins),
            "max_edge_count": max(ins.values()), "penalty_changed_choice": steered,
            "final_current": fmt(r.final_length), "ties": r.n_ties,
        })
        print(f"  F={F:.2f}: best={r.best_length:.2f} (it {r.best_iteration}) "
              f"distinct={r.n_distinct_tours} rep={r.n_repeated_visits} edges={len(ins)} "
              f"max c={max(ins.values())} steered={steered}")
    write_csv("c3_frequency.csv", list(rows[0].keys()), rows)
    write_tex("tab_c3.tex", "\n".join(
        f"{r['F']:.2f} & {r['best_length']} & {r['best_iteration']} & {r['distinct_tours']} & "
        f"{r['repeated_visits']} & {r['first_repeat'] or '--'} & {r['distinct_edges_inserted']} & "
        f"{r['max_edge_count']} & {r['penalty_changed_choice']} \\\\" for r in rows) + "\n")

    rF = {r["F"]: r for r in rows}
    write_tex("val_c3.tex", macros([
        ("cThrDistZero", str(rF[0.0]["distinct_tours"])),
        ("cThrDistMax", str(rF[PENALTIES[-1]]["distinct_tours"])),
        ("cThrRepMax", str(rF[PENALTIES[-1]]["repeated_visits"])),
        ("cThrEdgesZero", str(rF[0.0]["distinct_edges_inserted"])),
        ("cThrEdgesMax", str(rF[PENALTIES[-1]]["distinct_edges_inserted"])),
        ("cThrMaxCountZero", str(rF[0.0]["max_edge_count"])),
        ("cThrMaxCountMax", str(rF[PENALTIES[-1]]["max_edge_count"])),
        ("cThrBestSmall", rF[0.05]["best_length"]),
        ("cThrBestLarge", rF[PENALTIES[-1]]["best_length"]),
        ("cThrItTwo", str(rF[0.2]["best_iteration"])),
        ("cThrItFour", str(rF[0.4]["best_iteration"])),
        ("cThrFirstRepFour", str(rF[0.4]["first_repeat"])),
        ("cThrFirstRepSmall", str(rF[0.05]["first_repeat"])),
    ]))

    # ---- C3 figure ---------------------------------------------------------- #
    Fs = PENALTIES
    x = np.arange(len(Fs))
    labels = [f"{F:.2f}" for F in Fs]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    ax = axes[0]
    ax.plot(x, [runs[F].best_length for F in Fs], "o-", color=C_CUR, lw=1.6, ms=5)
    ax.axhline(c1_runs[TENURE_BASELINE].best_length, color=C_REF, ls="--", lw=1.0)
    ax.text(0, c1_runs[TENURE_BASELINE].best_length + 0.015,
            f"tabu list $d={TENURE_BASELINE}$, $F=0$", ha="left", va="bottom", fontsize=7,
            color="#52514e")
    ax.set_ylabel("best length after 100 iterations")
    ax.set_title("(a) solution quality", fontsize=9)
    ax = axes[1]
    dist = [runs[F].n_distinct_tours for F in Fs]
    ax.bar(x, dist, color=C_CUR, width=0.6)
    for xi, v in zip(x, dist):
        ax.text(xi, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.axhline(LMAX_BASELINE + 1, color=C_REF, ls="--", lw=1.0)
    ax.text(-0.3, LMAX_BASELINE + 1 - 1.5, "maximum possible (101)", ha="left", va="top",
            fontsize=7, color="#52514e")
    ax.set_ylim(0, 112)
    ax.set_ylabel("distinct tours visited")
    ax.set_title("(b) diversification", fontsize=9)
    ax = axes[2]
    edges_ = [rF[F]["distinct_edges_inserted"] for F in Fs]
    ax.bar(x, edges_, color=C_CUR, width=0.6)
    for xi, v in zip(x, edges_):
        ax.text(xi, v, str(v), ha="center", va="bottom", fontsize=7)
    ax.set_ylim(0, max(edges_) * 1.2)
    ax.set_ylabel("distinct edges inserted")
    ax.set_title("(c) structures tried", fontsize=9)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_xlabel("frequency penalty $F$  ($d=0$)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c3_frequency.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c3_frequency.pdf")
    return runs


# --------------------------------------------------------------------------- #
# Part D -- evidence for the discussion
# --------------------------------------------------------------------------- #

def find_escapes(res):
    """Find every worsening move taken from a locally optimal incumbent that is
    followed by a new best-so-far tour.

    An escape is a selected move with Delta > 0, made while the current tour is
    the incumbent best *and* a 2-opt local optimum -- so steepest descent would
    stop there for good -- after which a strictly better tour is found.

    Args:
        res: A run whose history was kept.

    Returns:
        One dict per escape, in the order they happened.
    """
    h = res.history
    tours = replay(res)
    cur, best, dlt = h["current_length"], h["best_length"], h["delta"]
    out = []
    for l in range(1, len(cur)):
        if (dlt[l] > EPS and abs(cur[l - 1] - best[l - 1]) < 1e-9
                and is_two_opt_local_optimum(INSTANCE, tours[l])):
            later = np.where(best[l:] < best[l - 1] - 1e-9)[0]
            if not len(later):
                continue
            l_imp = l + int(later[0])
            seg = slice(l, l_imp + 1)
            removed, inserted = NB.edges(tours[l], (int(h["i"][l]), int(h["j"][l])))
            out.append({
                "iteration": l, "delta": float(dlt[l]),
                "best_raw_delta": float(h["best_raw_delta"][l]),
                "len_before": float(cur[l - 1]), "len_after": float(cur[l]),
                "removed": removed, "inserted": inserted,
                "improved_at": l_imp, "new_best": float(best[l_imp]),
                "aspired_at_improvement": bool(h["aspired"][l_imp]),
                "worsening_between": int(np.sum(dlt[seg] > EPS)),
                "peak": float(cur[seg].max()), "gap": l_imp - l,
            })
    return out


def part_d(res_b, descent, c1_runs, c2_runs, c2_summ, c3_runs):
    """Collect the evidence behind the Part D discussion.

    Args:
        res_b: The baseline run (history kept).
        descent: The steepest-descent reference.
        c1_runs, c2_runs, c2_summ, c3_runs: The Part C results.

    Returns:
        None. Writes the escape table, the recommendation table, the escape
        figure and the Part D macros.
    """
    print("Part D (evidence)")
    escapes = find_escapes(res_b)
    write_csv("d_escapes.csv",
              ["iteration", "delta", "best_raw_delta", "len_before", "len_after",
               "improved_at", "new_best", "aspired_at_improvement", "worsening_between",
               "peak", "gap"],
              [{k: (fmt(v, 4) if isinstance(v, float) else v) for k, v in e.items()
                if k not in ("removed", "inserted")} for e in escapes])
    write_tex("tab_d_escapes.tex", "\n".join(
        f"{e['iteration']} & ${sgn(e['delta'])}$ & ${sgn(e['best_raw_delta'])}$ & "
        f"{fmt(e['len_before'])} & {fmt(e['len_after'])} & {e['worsening_between']} & "
        f"{fmt(e['peak'])} & {e['improved_at']} & {fmt(e['new_best'])} & "
        f"{'yes' if e['aspired_at_improvement'] else 'no'} \\\\" for e in escapes) + "\n")
    for e in escapes:
        print(f"  escape at it {e['iteration']}: {e['len_before']:.2f} -> {e['len_after']:.2f} "
              f"(Delta {e['delta']:+.2f}, cheapest {e['best_raw_delta']:+.2f}); new best "
              f"{e['new_best']:.2f} at it {e['improved_at']}")
    ex = escapes[0]
    assert ex["iteration"] == descent[2] + 1          # the first move after the descent

    # What d = 0 does at the very same point: it takes the cheapest move, the reverse.
    h0 = c1_runs[0].history
    l = ex["iteration"]
    assert np.allclose(h0["current_length"][:l], res_b.history["current_length"][:l])
    zero_delta = float(h0["delta"][l])

    # Moves of the baseline run between the escape and the improvement.
    hb = res_b.history
    path = [(k, float(hb["delta"][k]), float(hb["current_length"][k]), bool(hb["aspired"][k]))
            for k in range(l, ex["improved_at"] + 1)]

    # ---- recommendation table: every configuration close to the best mean -- #
    configs = []
    for d, r in c1_runs.items():
        configs.append({"label": f"fixed $d={d}$", "runs": [r]})
    for rng_, runs in c2_runs.items():
        configs.append({"label": f"random $d\\in[{rng_[0]},{rng_[1]}]$", "runs": runs})
    for F, r in c3_runs.items():
        configs.append({"label": f"$d=0$, $F={F:.2f}$", "runs": [r]})
    global_min = min(r.best_length for c in configs for r in c["runs"])
    for c in configs:
        L = np.array([r.best_length for r in c["runs"]])
        c["mean"] = float(L.mean())
        c["n"] = len(L)
        c["min"] = float(L.min())
        c["n_at_min"] = int(np.sum(np.abs(L - global_min) < 1e-9))
        c["it"] = float(np.mean([r.best_iteration for r in c["runs"]]))
        c["rep"] = float(np.mean([r.n_repeated_visits for r in c["runs"]]))
        c["worst"] = float(L.max())
    best_mean = min(c["mean"] for c in configs)
    # Rule fixed in advance: keep every configuration whose mean final best is
    # within 0.10 of the lowest mean found in Part C.
    short = [c for c in configs if c["mean"] <= best_mean + 0.10 + 1e-9]
    write_tex("tab_d_reco.tex", "\n".join(
        f"{c['label']} & {c['n']} & {fmt(c['mean'], 3)} & {fmt(c['worst'])} & "
        f"{c['n_at_min']}/{c['n']} & {fmt(c['it'], 1)} & {fmt(c['rep'], 1)} \\\\"
        for c in short) + "\n")
    write_csv("d_shortlist.csv", ["config", "runs", "mean", "worst", "runs_at_min",
                                  "mean_best_iteration", "mean_repeated"],
              [{"config": c["label"], "runs": c["n"], "mean": fmt(c["mean"], 3),
                "worst": fmt(c["worst"]), "runs_at_min": c["n_at_min"],
                "mean_best_iteration": fmt(c["it"], 1), "mean_repeated": fmt(c["rep"], 1)}
               for c in short])
    print("  shortlist: " + "; ".join(f"{c['label']} {c['mean']:.3f}" for c in short))

    # ---- Assignment 1 reference numbers (simulated annealing) --------------- #
    with open(os.path.join(A1_RESULTS, "c3_comparison.csv"), newline="") as fh:
        a1 = list(csv.DictReader(fh))
    sa_base, sa_rec = a1[0], a1[1]
    with open(os.path.join(A1_RESULTS, "c1_alpha_summary.csv"), newline="") as fh:
        a1c1 = {r["alpha"]: r for r in csv.DictReader(fh)}

    worse = hb["delta"][1:][hb["delta"][1:] > EPS]
    write_tex("val_d.tex", macros([
        ("dEscIt", str(ex["iteration"])), ("dEscDelta", sgn(ex["delta"])),
        ("dEscCheapest", sgn(ex["best_raw_delta"])),
        ("dEscBefore", fmt(ex["len_before"])), ("dEscAfter", fmt(ex["len_after"])),
        ("dEscImpAt", str(ex["improved_at"])), ("dEscNewBest", fmt(ex["new_best"])),
        ("dEscGap", str(ex["gap"])),
        ("dEscRemoved", " and ".join(map(edge_str, ex["removed"]))),
        ("dEscInserted", " and ".join(map(edge_str, ex["inserted"]))),
        ("dPathMidIt", str(path[1][0])), ("dPathMidDelta", sgn(path[1][1])),
        ("dPathMidLen", fmt(path[1][2])),
        ("dPathLastDelta", sgn(path[-1][1])),
        ("dZeroDelta", sgn(zero_delta)),
        ("dNEsc", str(len(escapes))),
        ("dEscTwoIt", str(escapes[1]["iteration"]) if len(escapes) > 1 else "--"),
        ("dEscTwoImpAt", str(escapes[1]["improved_at"]) if len(escapes) > 1 else "--"),
        ("dEscTwoNewBest", fmt(escapes[1]["new_best"]) if len(escapes) > 1 else "--"),
        ("dEscTwoWorse", str(escapes[1]["worsening_between"]) if len(escapes) > 1 else "--"),
        ("dEscTwoPeak", fmt(escapes[1]["peak"]) if len(escapes) > 1 else "--"),
        ("dTSWorseMean", fmt(float(worse.mean()))),
        ("dSABaseMean", sa_base["mean"]), ("dSABaseBest", sa_base["best"]),
        ("dSABaseMoves", sa_base["moves"]), ("dSABaseAcc", sa_base["worse_acc_pct"]),
        ("dSARecMean", sa_rec["mean"]), ("dSARecBest", sa_rec["best"]),
        ("dSARecStd", sa_rec["std"]),
        ("dSARecMoves", f"{int(sa_rec['moves']):,}".replace(",", "\\,")),
        ("dSAMeanUphill", a1c1["0.90"]["mean_worse_delta"]),
        ("dShortN", str(len(short))), ("dGlobalMin", fmt(global_min)),
    ]))

    # ---- D figure: the escape, with d = 0 at the same point ----------------- #
    lo, hi = descent[2] - 3, escapes[1]["improved_at"] + 4 if len(escapes) > 1 else ex["improved_at"] + 15
    it = hb["iteration"]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.plot(it[lo:hi], h0["current_length"][lo:hi], color=C_REF, lw=1.0, ls="-",
            label="current, $d=0$ (no memory)")
    ax.plot(it[lo:hi], hb["current_length"][lo:hi], color=C_CUR, lw=1.3,
            label=f"current, $d={TENURE_BASELINE}$ (baseline)")
    ax.plot(it[lo:hi], hb["best_length"][lo:hi], color=C_BEST, lw=2.2,
            label=f"best-so-far, $d={TENURE_BASELINE}$")
    asp = np.where(hb["aspired"][lo:hi])[0] + lo
    ax.scatter(it[asp], hb["current_length"][asp], s=60, facecolor="none", edgecolor="black",
               lw=1.0, zorder=4, label="aspiration")
    ax.annotate(f"it. {ex['iteration']}, worsening move $\\Delta={ex['delta']:+.2f}$\n"
                f"from the local optimum {ex['len_before']:.2f}",
                xy=(ex["iteration"], ex["len_after"]), xytext=(lo + 0.6, ex["len_after"] + 3.3),
                fontsize=7.2, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate(f"it. {ex['improved_at']}, new best {ex['new_best']:.2f}",
                xy=(ex["improved_at"], ex["new_best"]), xytext=(ex["improved_at"] + 4, ex["new_best"] - 0.55),
                fontsize=7.2, arrowprops=dict(arrowstyle="->", lw=0.8))
    if len(escapes) > 1:
        e2 = escapes[1]
        ax.annotate(f"it. {e2['improved_at']}, new best {e2['new_best']:.2f}",
                    xy=(e2["improved_at"], e2["new_best"]),
                    xytext=(e2["improved_at"] - 16, e2["new_best"] - 0.45),
                    fontsize=7.2, arrowprops=dict(arrowstyle="->", lw=0.8))
        if res_b.best_iteration < hi:
            ax.annotate(f"it. {res_b.best_iteration}, new best {res_b.best_length:.2f}",
                        xy=(res_b.best_iteration, res_b.best_length),
                        xytext=(res_b.best_iteration - 1.5, res_b.best_length + 1.1),
                        fontsize=7.2, ha="right",
                        arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_xlim(lo, hi - 1)
    ax.set_ylim(hb["best_length"][lo:hi].min() - 0.8, hb["current_length"][lo + 4:hi].max() + 1.5)
    ax.set_xlabel("iteration $l$"); ax.set_ylabel("tour length")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "d_escape.pdf"))
    plt.close(fig)
    print("  wrote ../figures/d_escape.pdf")


# --------------------------------------------------------------------------- #

def main():
    """Run every part in order and regenerate all results, tables and figures.

    Returns:
        None.
    """
    print(f"distance matrix built; baseline tour length = "
          f"{INSTANCE.tour_length(BASELINE_TOUR):.2f} (check value 94.15); "
          f"{len(NB)} valid 2-opt moves\n")
    part_a()
    res_b, descent = part_b()
    part_b4_aspiration()
    c1 = part_c1(descent)
    c2, c2_summ = part_c2(c1)
    c3 = part_c3(c1)
    plot_trajectories(c1, c3, descent)
    part_d(res_b, descent, c1, c2, c2_summ, c3)

    # How often did the (i, j) tie-break actually decide a selection?
    part_c = list(c1.values()) + [r for runs in c2.values() for r in runs] + list(c3.values())
    write_tex("val_ties.tex", macros([
        ("tieBase", str(res_b.n_ties)), ("tieRuns", str(len(part_c))),
        ("tieTotal", str(sum(r.n_ties for r in part_c))),
        ("tieIts", str(sum(r.n_iterations for r in part_c))),
        ("tieRunsWith", str(sum(1 for r in part_c if r.n_ties))),
    ]))
    print("\nall experiments finished.")


if __name__ == "__main__":
    main()
