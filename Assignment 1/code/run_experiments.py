"""
IE 58006 -- Assignment #1: reproduce every number, table and figure of the report.

    python3 run_experiments.py

Writes
    ../results/*.csv      raw numbers
    ../report/tab_*.tex   LaTeX table bodies included by the report
    ../figures/*.pdf      figures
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

from sa_tsp import (
    ALPHA_BASELINE, BASELINE_TOUR, CITY_COORDS, COOLING_INTERVAL, SEED_BASELINE,
    TMIN_BASELINE, T0_BASELINE, GeometricCooling, SimulatedAnnealing, TSPInstance,
    TwoOptNeighbourhood,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
FIGURES = os.path.join(HERE, "..", "figures")
REPORT = os.path.join(HERE, "..", "report")
for _d in (RESULTS, FIGURES, REPORT):
    os.makedirs(_d, exist_ok=True)

SEEDS = list(range(10))                 # the same 10 seeds everywhere (Part C)
ALPHAS = [0.80, 0.90, 0.95, 0.99]
T0S = [1.0, 3.0, 6.0]

INSTANCE = TSPInstance()
D = INSTANCE.D

# Matplotlib: keep every figure readable in print.
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 9,
    "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})

C_CUR, C_BEST, C_TEMP = "#4C78A8", "#E45756", "#8A8A8A"


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def write_csv(name, fieldnames, rows):
    """Write one result table to `results/`.

    Args:
        name: File name, e.g. "c1_alpha_summary.csv".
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


def fmt(x, nd=2):
    """Format a number for a table cell.

    Args:
        x: The value to format, or None.
        nd: Number of decimals.

    Returns:
        The value with `nd` decimals, or "--" for None and NaN.
    """
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def stats(values):
    """Summarise the best tour lengths of a set of runs.

    Args:
        values: The per-seed best tour lengths.

    Returns:
        A triple (min, mean, std). "std" is the sample standard deviation
        (ddof = 1), since the ten seeds are a sample of runs.
    """
    a = np.asarray(values, dtype=float)
    # sample standard deviation (ddof = 1): the 10 seeds are a sample of runs.
    return float(a.min()), float(a.mean()), float(a.std(ddof=1))


def sa(T0=T0_BASELINE, Tmin=TMIN_BASELINE, alpha=ALPHA_BASELINE,
       interval=COOLING_INTERVAL, **kw):
    """Perform one SA run on the baseline instance and initial tour.

    Args:
        T0: Initial temperature.
        Tmin: Stopping temperature.
        alpha: Cooling factor.
        interval: Candidate moves performed per temperature level.
        **kw: Forwarded to `SimulatedAnnealing`, i.e. seed, trace_first,
            keep_history and accept_worsening.

    Returns:
        The `SAResult` of the run.
    """
    schedule = GeometricCooling(T0, Tmin, alpha, interval)
    return SimulatedAnnealing(INSTANCE, schedule, **kw).run(BASELINE_TOUR)


def run_seeds(seeds, **kw):
    """Repeat one configuration over a list of seeds.

    History and trace are switched off, because only the summary statistics of
    these runs are used.

    Args:
        seeds: The seeds to run, normally 0-9.
        **kw: The configuration, forwarded to `sa`.

    Returns:
        One `SAResult` per seed, in the order the seeds were given.
    """
    return [sa(seed=s, keep_history=False, trace_first=0, **kw) for s in seeds]


def last_improvement(r):
    """Locate the last time a run improved its best-so-far tour.

    Args:
        r: A run whose history was kept.

    Returns:
        The iteration of the last strict improvement, or 0 if there was none.
    """
    d = np.diff(r.history["best_length"])
    w = np.where(d < -1e-9)[0]
    return int(w.max() + 1) if len(w) else 0


def is_strict_two_opt_optimum(tour):
    """Test whether no 2-opt move shortens a tour or leaves its length unchanged.

    The descent of Part D accepts every move with Delta <= 0, so it can never
    leave such a tour.

    Args:
        tour: The tour to test.

    Returns:
        True if every one of the 170 valid moves has Delta > 0.
    """
    nb = TwoOptNeighbourhood(INSTANCE)
    return all(nb.delta(tour, (i, j)) > 1e-9
               for i in range(INSTANCE.n) for j in range(i + 2, INSTANCE.n)
               if nb.is_valid(i, j))


def has_improving_move(tour):
    """Test whether some 2-opt move still shortens a tour.

    A descent that ends on such a tour has not finished: it simply never drew
    the improving move.

    Args:
        tour: The tour to test.

    Returns:
        True if at least one of the 170 valid moves has Delta < 0.
    """
    nb = TwoOptNeighbourhood(INSTANCE)
    return any(nb.delta(tour, (i, j)) < -1e-9
               for i in range(INSTANCE.n) for j in range(i + 2, INSTANCE.n)
               if nb.is_valid(i, j))


def find_escapes(r):
    """Find every genuine escape from a 2-opt local optimum in one run.

    An escape is an accepted worsening move made while the current tour is
    the incumbent best *and* a strict 2-opt local optimum -- so a pure descent
    would stay there for good -- after which a strictly better tour is found before
    the search leaves the incumbent again. The
    tour before each move is rebuilt by replaying the accepted moves of the
    run's history.

    Args:
        r: A run whose history was kept.

    Returns:
        One dict per escape, in the order they happened.
    """
    h = r.history
    nb = TwoOptNeighbourhood(INSTANCE)
    cur, best, acc, dlt, T = (h["current_length"], h["best_length"], h["accepted"],
                              h["delta"], h["T"])
    cur_before = np.concatenate(([r.initial_length], cur[:-1]))
    best_before = np.concatenate(([r.initial_length], best[:-1]))

    tour, escapes = list(BASELINE_TOUR), []
    for t in range(len(cur)):
        move = (int(h["i"][t]), int(h["j"][t]))
        if (acc[t] and dlt[t] > 0 and abs(cur_before[t] - best_before[t]) < 1e-9
                and is_strict_two_opt_optimum(tour)):
            later = np.where(best[t:] < best_before[t] - 1e-9)[0]
            if len(later):
                t_imp = t + int(later[0])
                escapes.append({
                    "iteration": t, "T": float(T[t]), "delta": float(dlt[t]),
                    "p": math.exp(-float(dlt[t]) / float(T[t])),
                    "len_before": float(cur_before[t]), "len_after": float(cur[t]),
                    "best_at_escape": float(best_before[t]),
                    "improved_at": t_imp, "new_best": float(best[t_imp]),
                    "gap": t_imp - t,
                })
        if acc[t]:
            tour = nb.apply(tour, move)
    # If the search drifted back to the incumbent and left it again before the
    # improvement, only the last departure is credited with that improvement.
    return [e for e in escapes
            if not any(e["iteration"] < f["iteration"] < e["improved_at"] for f in escapes)]


def tour_str(tour):
    """Render a tour the way the report prints it.

    Args:
        tour: The tour, without the closing city.

    Returns:
        The city indices separated by commas, with the return to city 0 appended.
    """
    return ", ".join(str(c) for c in tour) + ", 0"


# --------------------------------------------------------------------------- #
# Part A -- the hand calculations, recomputed so the report cannot drift
# --------------------------------------------------------------------------- #

def part_a():
    """Recompute the Part A hand calculations so the report cannot drift.

    Writes `results/part_a.json` and `report/val_a.tex`. The move's Delta is
    cross-checked by applying it to the baseline tour and re-evaluating.

    Returns:
        A dict with the four distances, Delta, the acceptance probabilities at
        T = 3 and T = 0.5, the cross-check lengths and the A2 temperatures.
    """
    print("Part A")
    d45, d1_15, d41, d5_15 = D[4, 5], D[1, 15], D[4, 1], D[5, 15]
    delta = d45 + d1_15 - d41 - d5_15
    out = {
        "d_4_5": d45, "d_1_15": d1_15, "d_4_1": d41, "d_5_15": d5_15,
        "delta": round(delta, 10), "u": 0.65,
    }
    for T in (3.0, 0.5):
        p = math.exp(-delta / T)
        out[f"p_T{T}"] = p
        out[f"accept_T{T}"] = bool(0.65 < p)

    # Independent cross-check: apply the move to the baseline tour and re-evaluate.
    i, j = BASELINE_TOUR.index(4), BASELINE_TOUR.index(5)
    new_tour = list(BASELINE_TOUR)
    new_tour[i + 1:j + 1] = reversed(new_tour[i + 1:j + 1])
    out["len_before"] = INSTANCE.tour_length(BASELINE_TOUR)
    out["len_after"] = INSTANCE.tour_length(new_tour)
    out["crosscheck_delta"] = round(out["len_after"] - out["len_before"], 10)
    assert abs(out["crosscheck_delta"] - delta) < 1e-9

    # A2: geometric cooling every 20 candidate moves (the baseline schedule).
    schedule = GeometricCooling()
    out["cooling"] = {m: schedule.temperature_at(m) for m in (20, 100, 200)}

    with open(os.path.join(RESULTS, "part_a.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    write_tex("val_a.tex", "".join([
        r"\newcommand{\dAFourFive}{%s}" % fmt(d45) + "\n",
        r"\newcommand{\dAOneFifteen}{%s}" % fmt(d1_15) + "\n",
        r"\newcommand{\dAFourOne}{%s}" % fmt(d41) + "\n",
        r"\newcommand{\dAFiveFifteen}{%s}" % fmt(d5_15) + "\n",
        r"\newcommand{\dADelta}{%s}" % fmt(delta) + "\n",
        r"\newcommand{\pAThree}{%s}" % fmt(out["p_T3.0"], 4) + "\n",
        r"\newcommand{\pAHalf}{%s}" % fmt(out["p_T0.5"], 4) + "\n",
        r"\newcommand{\lenBefore}{%s}" % fmt(out["len_before"]) + "\n",
        r"\newcommand{\lenAfter}{%s}" % fmt(out["len_after"]) + "\n",
        r"\newcommand{\coolTwenty}{%s}" % fmt(out["cooling"][20], 4) + "\n",
        r"\newcommand{\coolHundred}{%s}" % fmt(out["cooling"][100], 4) + "\n",
        r"\newcommand{\coolTwoHundred}{%s}" % fmt(out["cooling"][200], 4) + "\n",
    ]))
    print(f"  Delta = {delta:.2f}; p(T=3) = {out['p_T3.0']:.4f}; p(T=0.5) = {out['p_T0.5']:.4f}")
    return out


# --------------------------------------------------------------------------- #
# Part B -- baseline run (seed 7)
# --------------------------------------------------------------------------- #

def part_b():
    """Run and report the baseline run of Part B (seed 7).

    Writes the B5 trace table, the best tour, both B5 figures and the
    supporting evidence for D1(b).

    Returns:
        The `SAResult` of the baseline run, with its history kept so that
        Part D can reuse it.
    """
    print("Part B (baseline run, seed 7)")
    res = sa(seed=SEED_BASELINE, trace_first=10, keep_history=True)

    # ---- B5 table: first 10 candidate moves -------------------------------- #
    rows, tex_rows = [], []
    for r in res.trace:
        (ra, rb), (rc, rd) = r["removed_edges"], r["added_edges"]
        rows.append({
            "iteration": r["iteration"], "T": fmt(r["T"], 4),
            "i": r["i"], "j": r["j"],
            "removed_edges": f"({ra[0]},{ra[1]}) ({rb[0]},{rb[1]})",
            "added_edges": f"({rc[0]},{rc[1]}) ({rd[0]},{rd[1]})",
            "delta": fmt(r["delta"]), "p": fmt(r["p"], 4) if r["p"] is not None else "",
            "u": fmt(r["u"], 4) if r["u"] is not None else "",
            "decision": r["decision"],
            "current_length": fmt(r["current_length"]),
            "best_length": fmt(r["best_length"]),
        })
        tex_rows.append(
            f"{r['iteration']} & {fmt(r['T'], 3)} & ({r['i']},{r['j']}) & "
            f"({ra[0]},{ra[1]}),({rb[0]},{rb[1]}) & ({rc[0]},{rc[1]}),({rd[0]},{rd[1]}) & "
            f"{r['delta']:+.2f} & {fmt(r['p'], 4) if r['p'] is not None else '--'} & "
            f"{fmt(r['u'], 4) if r['u'] is not None else '--'} & "
            f"{'acc.' if r['decision'] == 'accepted' else 'rej.'} & "
            f"{fmt(r['current_length'])} & {fmt(r['best_length'])} \\\\"
        )
    write_csv("b5_first10_moves.csv", list(rows[0].keys()), rows)
    write_tex("tab_b5.tex", "\n".join(tex_rows) + "\n")

    # ---- B5: final best tour ------------------------------------------------ #
    write_tex("val_b.tex", "".join([
        r"\newcommand{\bInitLen}{%s}" % fmt(res.initial_length) + "\n",
        r"\newcommand{\bBestLen}{%s}" % fmt(res.best_length) + "\n",
        r"\newcommand{\bMoves}{%d}" % res.n_moves + "\n",
        r"\newcommand{\bLevels}{%d}" % res.n_temperature_levels + "\n",
        r"\newcommand{\bWorseProp}{%d}" % res.n_worsening_proposed + "\n",
        r"\newcommand{\bWorseAcc}{%d}" % res.n_worsening_accepted + "\n",
        r"\newcommand{\bWorsePct}{%s}" % fmt(res.worsening_acceptance_pct, 1) + "\n",
        r"\newcommand{\bAcc}{%d}" % res.n_accepted + "\n",
        r"\newcommand{\bImprProp}{%d}" % res.n_improving_proposed + "\n",
        r"\newcommand{\bBestTour}{%s}" % tour_str(res.best_tour) + "\n",
        r"\newcommand{\bImprovePct}{%s}" % fmt(
            100.0 * (res.initial_length - res.best_length) / res.initial_length, 1) + "\n",
    ]))

    with open(os.path.join(RESULTS, "b5_best_tour.txt"), "w") as fh:
        fh.write(f"best tour   : {tour_str(res.best_tour)}\n")
        fh.write(f"best length : {res.best_length:.2f}\n")
        fh.write(f"initial     : {res.initial_length:.2f}\n")
        fh.write(f"final current: {res.final_length:.2f}\n")

    # ---- B5 figure 1: current / best-so-far / temperature vs iteration ------ #
    h = res.history
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(h["iteration"], h["current_length"], color=C_CUR, lw=0.8, alpha=0.85,
            label="current tour length")
    ax.plot(h["iteration"], h["best_length"], color=C_BEST, lw=1.8,
            label="best-so-far tour length")
    ax.set_xlabel("candidate move (iteration)")
    ax.set_ylabel("tour length")
    ax.set_xlim(0, res.n_moves)

    ax2 = ax.twinx()
    ax2.plot(h["iteration"], h["T"], color=C_TEMP, lw=1.2, ls="--", label="temperature $T$")
    ax2.set_ylabel("temperature $T$")
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)

    lines = ax.get_lines() + ax2.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", ncol=1)
    ax.set_title(f"Baseline SA run  ($T_0={T0_BASELINE}$, $\\alpha={ALPHA_BASELINE}$, "
                 f"$T_{{\\min}}={TMIN_BASELINE}$, seed {SEED_BASELINE})")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "b5_evolution.pdf"))
    plt.close(fig)
    print("  wrote ../figures/b5_evolution.pdf")

    # ---- B5 figure 2: initial tour vs final best tour ----------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.8))
    for ax, tour, title in (
        (axes[0], BASELINE_TOUR, f"Baseline initial tour, $f = {res.initial_length:.2f}$"),
        (axes[1], res.best_tour, f"Final best tour, $f = {res.best_length:.2f}$"),
    ):
        plot_tour(ax, tour, title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "b5_tours.pdf"))
    plt.close(fig)
    print("  wrote ../figures/b5_tours.pdf")

    # Evidence for D1(b): how far the current solution travels above the incumbent,
    # and how often the last current solution is NOT the best one found.
    gap = float(np.max(res.history["current_length"] - res.history["best_length"]))
    frac_worse = 100.0 * float(np.mean(res.history["current_length"]
                                       > res.history["best_length"] + 1e-9))
    # How much the separate best-so-far store actually rescues depends on how cold
    # the schedule gets: with Tmin = 0.02 the search freezes and s == s*, but if the
    # run were stopped earlier the last current tour would often be worse than s*.
    stop_rows = []
    for tmin in (TMIN_BASELINE, 0.5, 1.0):
        runs = run_seeds(SEEDS, T0=T0_BASELINE, Tmin=tmin, alpha=ALPHA_BASELINE)
        n_worse = sum(1 for r in runs if r.final_length > r.best_length + 1e-9)
        mean_gap = float(np.mean([r.final_length - r.best_length for r in runs]))
        stop_rows.append({"Tmin": tmin, "moves": runs[0].n_moves,
                          "seeds_final_worse_than_best": f"{n_worse}/{len(SEEDS)}",
                          "mean_final_minus_best": fmt(mean_gap)})
    write_csv("d1_best_store.csv", list(stop_rows[0].keys()), stop_rows)
    print(f"  current strictly worse than best in {frac_worse:.1f}% of iterations; "
          f"max gap {gap:.2f}")
    print("  final current worse than best: " +
          ", ".join(f"Tmin={r['Tmin']} -> {r['seeds_final_worse_than_best']}"
                    for r in stop_rows))

    write_tex("tab_d1store.tex", "\n".join(
        f"{r['Tmin']:.2f} & {r['moves']} & {r['seeds_final_worse_than_best']} & "
        f"{r['mean_final_minus_best']} \\\\" for r in stop_rows) + "\n")
    write_tex("val_b2.tex", "".join([
        r"\newcommand{\bMaxGap}{%s}" % fmt(gap) + "\n",
        r"\newcommand{\bFracWorse}{%s}" % fmt(frac_worse, 1) + "\n",
        r"\newcommand{\bFinalWorseCold}{%s}" % stop_rows[0]["seeds_final_worse_than_best"] + "\n",
        r"\newcommand{\bFinalWorseWarm}{%s}" % stop_rows[2]["seeds_final_worse_than_best"] + "\n",
        r"\newcommand{\bWarmGap}{%s}" % stop_rows[2]["mean_final_minus_best"] + "\n",
    ]))

    # Figure 3 caption: when the baseline run stops improving, and how much of
    # what is left of it happens below T = 0.1.
    last_imp = last_improvement(res)
    schedule = GeometricCooling(T0_BASELINE, TMIN_BASELINE, ALPHA_BASELINE, COOLING_INTERVAL)
    cold_start = next(k for k in range(res.n_moves) if schedule.temperature_at(k) < 0.1)
    write_tex("val_b3.tex", "".join([
        r"\newcommand{\bLastImp}{%d}" % last_imp + "\n",
        r"\newcommand{\bTail}{%d}" % (res.n_moves - last_imp - 1) + "\n",
        r"\newcommand{\bTailAcc}{%d}" % int(res.history["accepted"][last_imp + 1:].sum()) + "\n",
        r"\newcommand{\bColdStart}{%d}" % cold_start + "\n",
        r"\newcommand{\bColdMoves}{%d}" % (res.n_moves - cold_start) + "\n",
    ]))

    print(f"  best = {res.best_length:.2f} in {res.n_moves} moves; "
          f"worsening accepted {res.worsening_acceptance_pct:.1f}%")
    return res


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
    ax.plot(pts[:, 0], pts[:, 1], "-", color=C_CUR, lw=1.1, zorder=1)
    ax.scatter(CITY_COORDS[:, 0], CITY_COORDS[:, 1], s=90, color="white",
               edgecolor="black", zorder=2, linewidths=0.8)
    for idx, (x, y) in enumerate(CITY_COORDS):
        ax.text(x, y, str(idx), ha="center", va="center", fontsize=6.5, zorder=3)
    ax.set_title(title, fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.grid(alpha=0.15)


# --------------------------------------------------------------------------- #
# Part C -- controlled computational experiments
# --------------------------------------------------------------------------- #

def summarise(results, label_key, label_val):
    """Aggregate the runs of one configuration over the seeds.

    Args:
        results: One `SAResult` per seed.
        label_key: Name of the swept parameter, e.g. "alpha".
        label_val: Its value for this configuration.

    Returns:
        A dict holding the effort, the best / mean / std of the final best
        length and the worsening-move statistics.
    """
    best_lens = [r.best_length for r in results]
    bst, mean, sd = stats(best_lens)
    worse_pct = float(np.mean([r.worsening_acceptance_pct for r in results]))
    return {
        label_key: label_val,
        "moves": results[0].n_moves,
        "levels": results[0].n_temperature_levels,
        "best": bst, "mean": mean, "std": sd,
        "worse_acc_pct": worse_pct,
        "mean_worse_delta": float(np.mean([r.mean_worsening_delta for r in results])),
        "worse_proposed_mean": float(np.mean([r.n_worsening_proposed for r in results])),
        "worse_accepted_mean": float(np.mean([r.n_worsening_accepted for r in results])),
    }


def part_c1():
    """Sweep the cooling factor alpha at the baseline T0, over ten seeds.

    Writes the per-seed CSV, the summary CSV, the C1 table and the C1 figure.

    Returns:
        One summary dict per alpha, as produced by `summarise`.
    """
    print("Part C1 (cooling factor alpha)")
    summaries, per_seed_rows = [], []
    for a in ALPHAS:
        res = run_seeds(SEEDS, T0=T0_BASELINE, Tmin=TMIN_BASELINE, alpha=a)
        assert res[0].n_moves == GeometricCooling(T0_BASELINE, TMIN_BASELINE, a).n_moves
        s = summarise(res, "alpha", a)
        summaries.append(s)
        for seed, r in zip(SEEDS, res):
            per_seed_rows.append({
                "alpha": a, "seed": seed, "best_length": fmt(r.best_length),
                "moves": r.n_moves,
                "worsening_proposed": r.n_worsening_proposed,
                "worsening_accepted": r.n_worsening_accepted,
                "worsening_accepted_pct": fmt(r.worsening_acceptance_pct, 2),
            })
        print(f"  alpha={a}: best={s['best']:.2f} mean={s['mean']:.2f} "
              f"std={s['std']:.2f} moves={s['moves']} worse_acc={s['worse_acc_pct']:.1f}%")

    write_csv("c1_alpha_per_seed.csv", list(per_seed_rows[0].keys()), per_seed_rows)
    write_csv("c1_alpha_summary.csv",
              ["alpha", "moves", "levels", "best", "mean", "std", "worse_acc_pct",
               "mean_worse_delta", "worse_proposed_mean", "worse_accepted_mean"],
              [{k: (fmt(v, 2) if isinstance(v, float) else v)
                for k, v in s.items()} for s in summaries])

    write_tex("tab_c1.tex", "\n".join(
        f"{s['alpha']:.2f} & {fmt(s['best'])} & {fmt(s['mean'])} & {fmt(s['std'])} & "
        f"{s['moves']} & {fmt(s['worse_acc_pct'], 1)} & {fmt(s['mean_worse_delta'])} \\\\"
        for s in summaries) + "\n")

    plot_sweep(summaries, "alpha", r"cooling factor $\alpha$", "c1_alpha.pdf")
    return summaries


def part_c2():
    """Sweep the initial temperature T0 at the baseline alpha, over ten seeds.

    Writes the per-seed CSV, the summary CSV, the C2 table and the C2 figure.

    Returns:
        One summary dict per T0, as produced by `summarise`.
    """
    print("Part C2 (initial temperature T0)")
    summaries, per_seed_rows = [], []
    for t0 in T0S:
        res = run_seeds(SEEDS, T0=t0, Tmin=TMIN_BASELINE, alpha=ALPHA_BASELINE)
        assert res[0].n_moves == GeometricCooling(t0, TMIN_BASELINE, ALPHA_BASELINE).n_moves
        s = summarise(res, "T0", t0)
        summaries.append(s)
        for seed, r in zip(SEEDS, res):
            per_seed_rows.append({
                "T0": t0, "seed": seed, "best_length": fmt(r.best_length),
                "moves": r.n_moves,
                "worsening_proposed": r.n_worsening_proposed,
                "worsening_accepted": r.n_worsening_accepted,
                "worsening_accepted_pct": fmt(r.worsening_acceptance_pct, 2),
            })
        print(f"  T0={t0}: best={s['best']:.2f} mean={s['mean']:.2f} "
              f"std={s['std']:.2f} moves={s['moves']} worse_acc={s['worse_acc_pct']:.1f}%")

    write_csv("c2_T0_per_seed.csv", list(per_seed_rows[0].keys()), per_seed_rows)
    write_csv("c2_T0_summary.csv",
              ["T0", "moves", "levels", "best", "mean", "std", "worse_acc_pct",
               "mean_worse_delta", "worse_proposed_mean", "worse_accepted_mean"],
              [{k: (fmt(v, 2) if isinstance(v, float) else v)
                for k, v in s.items()} for s in summaries])

    write_tex("tab_c2.tex", "\n".join(
        f"{s['T0']:.1f} & {fmt(s['best'])} & {fmt(s['mean'])} & {fmt(s['std'])} & "
        f"{s['moves']} & {fmt(s['worse_acc_pct'], 1)} & {fmt(s['mean_worse_delta'])} \\\\"
        for s in summaries) + "\n")

    plot_sweep(summaries, "T0", r"initial temperature $T_0$", "c2_T0.pdf")
    return summaries


def plot_sweep(summaries, key, xlabel, filename):
    """Plot one parameter sweep: quality on the left, effort on the right.

    Args:
        summaries: The summary dicts of the sweep, in sweep order.
        key: The swept parameter's key inside those dicts.
        xlabel: Axis label used on both panels.
        filename: Output file name under `figures/`.

    Returns:
        None. The figure is written and its path is printed.
    """
    labels = [f"{s[key]:g}" for s in summaries]
    x = np.arange(len(summaries))
    means = np.array([s["mean"] for s in summaries])
    sds = np.array([s["std"] for s in summaries])
    bests = np.array([s["best"] for s in summaries])
    moves = np.array([s["moves"] for s in summaries])

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    ax = axes[0]
    ax.errorbar(x, means, yerr=sds, fmt="o-", color=C_CUR, capsize=4,
                lw=1.4, label="mean $\\pm$ 1 s.d.")
    ax.plot(x, bests, "s--", color=C_BEST, lw=1.2, ms=5, label="best of 10 seeds")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel); ax.set_ylabel("final best tour length")
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.bar(x, moves, color=C_TEMP, width=0.55)
    for xi, m in zip(x, moves):
        ax.text(xi, m, f"{m}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel); ax.set_ylabel("candidate moves until $T \\leq T_{\\min}$")
    ax.set_ylim(0, moves.max() * 1.18)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, filename))
    plt.close(fig)
    print(f"  wrote ../figures/{filename}")


def part_c3(c1, c2):
    """Pick a recommended configuration and test it against the baseline.

    The rule is fixed in advance: prefer the lowest mean over the ten seeds,
    with the standard deviation as a tie-breaker. No optimal solution is used
    anywhere. The supplementary alpha x T0 grid behind C3(c) is run as well.

    Args:
        c1: Summary dicts of the alpha sweep.
        c2: Summary dicts of the T0 sweep.

    Returns:
        A tuple (best_alpha, best_T0, baseline summary, recommended summary,
        grid), where `grid` maps (T0, alpha) to (best, mean, std, moves).
    """
    print("Part C3 (recommended configuration)")
    # Choice rule stated in the report: among the sweeps, prefer the setting with
    # the lowest mean (robustness across seeds), using the standard deviation as
    # a tie-breaker.  No optimal solution is used anywhere.
    best_alpha = min(c1, key=lambda s: (round(s["mean"], 2), round(s["std"], 2)))["alpha"]
    best_T0 = min(c2, key=lambda s: (round(s["mean"], 2), round(s["std"], 2)))["T0"]
    print(f"  preferred individually: alpha={best_alpha}, T0={best_T0}")

    combo = run_seeds(SEEDS, T0=best_T0, Tmin=TMIN_BASELINE, alpha=best_alpha)
    base = run_seeds(SEEDS, T0=T0_BASELINE, Tmin=TMIN_BASELINE, alpha=ALPHA_BASELINE)
    s_combo = summarise(combo, "config", f"alpha={best_alpha}, T0={best_T0}")
    s_base = summarise(base, "config", f"alpha={ALPHA_BASELINE}, T0={T0_BASELINE}")

    # Supporting evidence for C3(c): the full alpha x T0 grid, same 10 seeds.
    grid, grid_rows = {}, []
    for t0 in T0S:
        for a in ALPHAS:
            res = run_seeds(SEEDS, T0=t0, Tmin=TMIN_BASELINE, alpha=a)
            b, m, sd = stats([r.best_length for r in res])
            grid[(t0, a)] = (b, m, sd, res[0].n_moves)
            grid_rows.append({"T0": t0, "alpha": a, "best": fmt(b), "mean": fmt(m),
                              "std": fmt(sd), "moves": res[0].n_moves})
    write_csv("c3_grid.csv", ["T0", "alpha", "best", "mean", "std", "moves"], grid_rows)

    grid_best = min(grid.items(), key=lambda kv: (round(kv[1][1], 2), round(kv[1][2], 2)))
    print(f"  grid-best mean: T0={grid_best[0][0]}, alpha={grid_best[0][1]} "
          f"-> mean {grid_best[1][1]:.2f}")

    write_csv("c3_comparison.csv",
              ["config", "best", "mean", "std", "moves", "worse_acc_pct"],
              [{"config": s["config"], "best": fmt(s["best"]), "mean": fmt(s["mean"]),
                "std": fmt(s["std"]), "moves": s["moves"],
                "worse_acc_pct": fmt(s["worse_acc_pct"], 1)} for s in (s_base, s_combo)])

    write_tex("tab_c3.tex", "\n".join([
        f"Baseline ($\\alpha={ALPHA_BASELINE:.2f}$, $T_0={T0_BASELINE:.1f}$) & {fmt(s_base['best'])} & "
        f"{fmt(s_base['mean'])} & {fmt(s_base['std'])} & {s_base['moves']} & "
        f"{fmt(s_base['worse_acc_pct'], 1)} \\\\",
        f"Recommended ($\\alpha={best_alpha:.2f}$, $T_0={best_T0:.1f}$) & {fmt(s_combo['best'])} & "
        f"{fmt(s_combo['mean'])} & {fmt(s_combo['std'])} & {s_combo['moves']} & "
        f"{fmt(s_combo['worse_acc_pct'], 1)} \\\\",
    ]) + "\n")

    write_tex("tab_c3grid.tex", "\n".join(
        f"{t0:.1f} & " + " & ".join(fmt(grid[(t0, a)][1]) for a in ALPHAS) + r" \\"
        for t0 in T0S) + "\n")

    write_tex("val_c.tex", "".join([
        r"\newcommand{\cBestAlpha}{%.2f}" % best_alpha + "\n",
        r"\newcommand{\cBestTZero}{%g}" % best_T0 + "\n",
        r"\newcommand{\cComboBest}{%s}" % fmt(s_combo["best"]) + "\n",
        r"\newcommand{\cComboMean}{%s}" % fmt(s_combo["mean"]) + "\n",
        r"\newcommand{\cComboStd}{%s}" % fmt(s_combo["std"]) + "\n",
        r"\newcommand{\cComboMoves}{%d}" % s_combo["moves"] + "\n",
        r"\newcommand{\cComboWorse}{%s}" % fmt(s_combo["worse_acc_pct"], 1) + "\n",
        r"\newcommand{\cBaseBest}{%s}" % fmt(s_base["best"]) + "\n",
        r"\newcommand{\cComboWorst}{%s}" % fmt(max(r.best_length for r in combo)) + "\n",
        r"\newcommand{\cBaseWorst}{%s}" % fmt(max(r.best_length for r in base)) + "\n",
        r"\newcommand{\cBaseMean}{%s}" % fmt(s_base["mean"]) + "\n",
        r"\newcommand{\cBaseStd}{%s}" % fmt(s_base["std"]) + "\n",
        r"\newcommand{\cGridBestTZero}{%g}" % grid_best[0][0] + "\n",
        r"\newcommand{\cGridBestAlpha}{%.2f}" % grid_best[0][1] + "\n",
        r"\newcommand{\cGridBestMean}{%s}" % fmt(grid_best[1][1]) + "\n",
        r"\newcommand{\cMeanGain}{%s}" % fmt(s_base["mean"] - s_combo["mean"]) + "\n",
    ]))

    # Convergence comparison figure: baseline vs recommended, seed 7.
    r_base = sa(T0=T0_BASELINE, alpha=ALPHA_BASELINE, seed=SEED_BASELINE, trace_first=0)
    r_combo = sa(T0=best_T0, alpha=best_alpha, seed=SEED_BASELINE, trace_first=0)
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for r, c, lab in ((r_base, C_CUR, f"baseline $\\alpha={ALPHA_BASELINE}$, $T_0={T0_BASELINE:g}$"),
                      (r_combo, C_BEST, f"recommended $\\alpha={best_alpha}$, $T_0={best_T0:g}$")):
        ax.plot(r.history["iteration"], r.history["best_length"], color=c, lw=1.6, label=lab)
        ax.plot(r.history["iteration"], r.history["current_length"], color=c, lw=0.5, alpha=0.3)
    ax.set_xscale("symlog", linthresh=100)
    ax.set_xlabel("candidate move (iteration, symlog scale)")
    ax.set_ylabel("tour length")
    ax.set_title("Best-so-far (thick) and current (thin) length, seed 7")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "c3_comparison.pdf"))
    plt.close(fig)
    print("  wrote ../figures/c3_comparison.pdf")

    # Figure 5 caption: when the recommended run first matches the baseline's
    # final best, and where the two runs end.
    base_final = r_base.best_length
    catch_up = int(np.argmax(r_combo.history["best_length"] <= base_final + 1e-9))
    write_tex("val_c2.tex", "".join([
        r"\newcommand{\cFigBaseFinal}{%s}" % fmt(base_final) + "\n",
        r"\newcommand{\cFigComboFinal}{%s}" % fmt(r_combo.best_length) + "\n",
        r"\newcommand{\cFigCatchUp}{%d}" % catch_up + "\n",
    ]))

    return best_alpha, best_T0, s_base, s_combo, grid


# --------------------------------------------------------------------------- #
# Part D -- evidence for the discussion
# --------------------------------------------------------------------------- #

def part_d(res_baseline, recommended):
    """Collect the evidence behind the Part D discussion.

    Finds every genuine escape from a 2-opt local optimum (see `find_escapes`)
    in the recommended run with the baseline seed, counts them over the ten
    seeds for both settings, and compares SA against the same search with all
    worsening moves rejected.

    Args:
        res_baseline: The baseline run of Part B, with its history kept.
        recommended: The (alpha, T0) pair selected in C3.

    Returns:
        The single escape episode used as the worked example in D1(c).
    """
    print("Part D (evidence)")
    rec_kw = dict(T0=recommended[1], alpha=recommended[0])
    base_kw = dict(T0=T0_BASELINE, alpha=ALPHA_BASELINE)

    # Genuine escapes are rare with the short baseline schedule, so the worked
    # example comes from the recommended run with the baseline seed.
    res_rec = sa(seed=SEED_BASELINE, trace_first=0, **rec_kw)
    escapes = find_escapes(res_rec)
    esc_base_seven = len(find_escapes(res_baseline))
    esc_base = sum(len(find_escapes(sa(seed=s, trace_first=0, **base_kw))) for s in SEEDS)
    esc_rec = sum(len(find_escapes(sa(seed=s, trace_first=0, **rec_kw))) for s in SEEDS)
    h = res_rec.history
    cur, best = h["current_length"], h["best_length"]
    n = len(cur)
    write_csv("d1_escapes.csv",
              ["iteration", "T", "delta", "p", "len_before", "len_after",
               "best_at_escape", "improved_at", "new_best", "gap"],
              [{k: (fmt(v, 4) if isinstance(v, float) else v) for k, v in e.items()}
               for e in escapes])
    print(f"  {len(escapes)} escapes from a 2-opt local optimum in the recommended run (seed 7); "
          f"seeds 0-9: baseline {esc_base}, recommended {esc_rec}")

    # Pick the escape that happens at the most advanced stage of the search, i.e.
    # the one with the lowest incumbent value.
    ex = min(escapes, key=lambda e: e["best_at_escape"])
    print(f"  example: it={ex['iteration']} delta={ex['delta']:+.2f} "
          f"best {ex['best_at_escape']:.2f} -> {ex['new_best']:.2f} at it={ex['improved_at']}")

    write_tex("tab_d1.tex", "\n".join(
        f"{e['iteration']} & {fmt(e['T'], 3)} & {e['delta']:+.2f} & {fmt(e['p'], 3)} & "
        f"{fmt(e['len_before'])} & {fmt(e['len_after'])} & {e['improved_at']} & "
        f"{fmt(e['new_best'])} \\\\" for e in escapes) + "\n")

    # Aggregate evidence: identical seeds and identical proposal mechanism, but
    # every worsening move is rejected (a random-order 2-opt descent).  Used only
    # as a reference curve; it never guides or tunes the SA search.
    desc_rows = []
    for lbl, kw in (("baseline", dict(T0=T0_BASELINE, alpha=ALPHA_BASELINE)),
                    ("recommended", dict(T0=recommended[1], alpha=recommended[0]))):
        sa_runs = run_seeds(SEEDS, Tmin=TMIN_BASELINE, **kw)
        de_runs = run_seeds(SEEDS, Tmin=TMIN_BASELINE, accept_worsening=False, **kw)
        sa_b, sa_m, sa_s = stats([r.best_length for r in sa_runs])
        de_b, de_m, de_s = stats([r.best_length for r in de_runs])
        desc_rows.append({"setting": lbl, "T0": kw["T0"], "alpha": kw["alpha"],
                          "moves": sa_runs[0].n_moves,
                          "sa_best": fmt(sa_b), "sa_mean": fmt(sa_m), "sa_std": fmt(sa_s),
                          "desc_best": fmt(de_b), "desc_mean": fmt(de_m),
                          "desc_std": fmt(de_s)})
        print(f"  {lbl}: SA mean {sa_m:.2f} vs descent-only mean {de_m:.2f}")
        if lbl == "baseline":
            base_sa, base_de = (sa_b, sa_m, sa_s), (de_b, de_m, de_s)
        else:
            rec_sa, rec_de = (sa_b, sa_m, sa_s), (de_b, de_m, de_s)
    write_csv("d1_descent_vs_sa.csv", list(desc_rows[0].keys()), desc_rows)

    write_tex("tab_d1desc.tex", "\n".join(
        f"{r['setting'].capitalize()} ($T_0={r['T0']:.1f}$, $\\alpha={r['alpha']:.2f}$, "
        f"{r['moves']} moves) & {r['sa_best']} & {r['sa_mean']} & {r['sa_std']} & "
        f"{r['desc_best']} & {r['desc_mean']} & {r['desc_std']} \\\\" for r in desc_rows) + "\n")

    # How long each method keeps finding improvements at the baseline setting...
    base_sa_last = [last_improvement(sa(seed=s, trace_first=0, **base_kw)) for s in SEEDS]
    base_de_runs = [sa(seed=s, trace_first=0, accept_worsening=False, **base_kw) for s in SEEDS]
    base_de_last = [last_improvement(r) for r in base_de_runs]
    # ... and at the recommended setting.
    stall_rows, rec_de_runs = [], []
    for s in SEEDS:
        kw = dict(T0=recommended[1], alpha=recommended[0], Tmin=TMIN_BASELINE, seed=s, trace_first=0)
        r_sa = sa(**kw)
        r_de = sa(accept_worsening=False, **kw)
        rec_de_runs.append(r_de)
        stall_rows.append({"seed": s,
                           "sa_last_improvement": last_improvement(r_sa),
                           "sa_best": fmt(r_sa.best_length),
                           "descent_last_improvement": last_improvement(r_de),
                           "descent_best": fmt(r_de.best_length)})
    write_csv("d1_stalling.csv", list(stall_rows[0].keys()), stall_rows)
    sa_last = float(np.mean([r["sa_last_improvement"] for r in stall_rows]))
    de_last = float(np.mean([r["descent_last_improvement"] for r in stall_rows]))
    print(f"  mean iteration of last improvement: SA {sa_last:.0f} vs descent {de_last:.0f}")

    # Is the baseline budget long enough for descent to finish?  Descent ignores
    # T, so at the recommended setting it repeats the baseline descent move for
    # move and only runs longer; the prose describes exactly one unfinished run.
    unfinished = [k for k, r in enumerate(base_de_runs) if has_improving_move(r.final_tour)]
    assert len(unfinished) == 1, unfinished
    k = unfinished[0]
    short, long_ = base_de_runs[k], rec_de_runs[k]
    assert np.allclose(long_.history["current_length"][:short.n_moves],
                       short.history["current_length"])
    # that one seed is the whole difference between the two descent rows
    assert all(abs(a.best_length - b.best_length) < 1e-9
               for i, (a, b) in enumerate(zip(base_de_runs, rec_de_runs)) if i != k)
    found_at = short.n_moves + int(np.argmax(
        long_.history["best_length"][short.n_moves:] < short.best_length - 1e-9))
    print(f"  baseline descent unfinished on seed {SEEDS[k]} only: {short.best_length:.2f}, "
          f"improves at it={found_at} with the longer budget, ends at {long_.best_length:.2f}")

    # Figure, left panel: the whole recommended run with every escape marked.
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    ax.plot(np.arange(n), cur, color=C_CUR, lw=0.7, alpha=0.8, label="current")
    ax.plot(np.arange(n), best, color=C_BEST, lw=1.6, label="best-so-far")
    ax.scatter([e["iteration"] for e in escapes], [e["len_after"] for e in escapes],
               s=22, facecolor="none", edgecolor="black", lw=0.9, zorder=4,
               label=f"escape from a 2-opt optimum ({len(escapes)})")
    ax.set_xlabel("candidate move (iteration)"); ax.set_ylabel("tour length")
    ax.set_title(f"Recommended run ($T_0={recommended[1]:g}$, $\\alpha={recommended[0]}$), seed 7",
                 fontsize=9)
    ax.legend(fontsize=7.5, loc="upper right")

    # right panel: zoom on the escape that happens at the most advanced stage.
    lo, hi = max(0, ex["iteration"] - 60), min(n, ex["improved_at"] + 60)
    xs = np.arange(lo, hi)
    ax = axes[1]
    ax.plot(xs, best[lo:hi], color=C_BEST, lw=2.6, alpha=0.9, label="best-so-far")
    ax.plot(xs, cur[lo:hi], color=C_CUR, lw=1.1, label="current")
    ax.axvline(ex["iteration"], color="black", ls=":", lw=0.9)
    ax.axvline(ex["improved_at"], color="black", ls=":", lw=0.9)

    top = max(best[lo:hi].max(), cur[lo:hi].max())
    span = top - cur[lo:hi].min()
    ax.set_ylim(cur[lo:hi].min() - 0.30 * span, top + 0.55 * span)
    ax.annotate(f"it. {ex['iteration']}: accepted uphill move\n"
                f"$\\Delta={ex['delta']:+.2f}$, $p={ex['p']:.3f}$, $T={ex['T']:.2f}$",
                xy=(ex["iteration"], ex["len_after"]),
                xytext=(0.04, 0.95), textcoords="axes fraction",
                fontsize=7.2, va="top",
                arrowprops=dict(arrowstyle="->", lw=0.8, shrinkB=2))
    ax.annotate(f"it. {ex['improved_at']}: new best {ex['new_best']:.2f}",
                xy=(ex["improved_at"], ex["new_best"]),
                xytext=(0.40, 0.06), textcoords="axes fraction",
                fontsize=7.2, va="bottom",
                arrowprops=dict(arrowstyle="->", lw=0.8, shrinkB=2))
    ax.set_xlabel("candidate move (iteration)"); ax.set_ylabel("tour length")
    ax.set_title("Zoom: leaving the incumbent pays off", fontsize=9)
    ax.legend(fontsize=7.5, loc="center right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES, "d1_escape.pdf"))
    plt.close(fig)
    print("  wrote ../figures/d1_escape.pdf")

    write_tex("val_d.tex", "".join([
        r"\newcommand{\dIter}{%d}" % ex["iteration"] + "\n",
        r"\newcommand{\dTemp}{%s}" % fmt(ex["T"], 3) + "\n",
        r"\newcommand{\dDelta}{%s}" % f"{ex['delta']:+.2f}" + "\n",
        r"\newcommand{\dProb}{%s}" % fmt(ex["p"], 3) + "\n",
        r"\newcommand{\dLenBefore}{%s}" % fmt(ex["len_before"]) + "\n",
        r"\newcommand{\dLenAfter}{%s}" % fmt(ex["len_after"]) + "\n",
        r"\newcommand{\dImprovedAt}{%d}" % ex["improved_at"] + "\n",
        r"\newcommand{\dNewBest}{%s}" % fmt(ex["new_best"]) + "\n",
        r"\newcommand{\dEscapes}{%d}" % len(escapes) + "\n",
        r"\newcommand{\dGap}{%d}" % ex["gap"] + "\n",
        r"\newcommand{\dEscBaseSeven}{%d}" % esc_base_seven + "\n",
        r"\newcommand{\dEscBase}{%d}" % esc_base + "\n",
        r"\newcommand{\dEscRec}{%d}" % esc_rec + "\n",
        r"\newcommand{\dBaseSALast}{%d}" % round(float(np.mean(base_sa_last))) + "\n",
        r"\newcommand{\dBaseDescLast}{%d}" % round(float(np.mean(base_de_last))) + "\n",
        r"\newcommand{\dBaseDescDone}{%d}" % (len(SEEDS) - len(unfinished)) + "\n",
        r"\newcommand{\dDescSeed}{%d}" % SEEDS[k] + "\n",
        r"\newcommand{\dDescStopLen}{%s}" % fmt(short.best_length) + "\n",
        r"\newcommand{\dDescFoundAt}{%d}" % found_at + "\n",
        r"\newcommand{\dDescLongLen}{%s}" % fmt(long_.best_length) + "\n",
        r"\newcommand{\dBaseSAMean}{%s}" % fmt(base_sa[1]) + "\n",
        r"\newcommand{\dBaseDescMean}{%s}" % fmt(base_de[1]) + "\n",
        r"\newcommand{\dRecSAMean}{%s}" % fmt(rec_sa[1]) + "\n",
        r"\newcommand{\dRecSAStd}{%s}" % fmt(rec_sa[2]) + "\n",
        r"\newcommand{\dRecDescMean}{%s}" % fmt(rec_de[1]) + "\n",
        r"\newcommand{\dRecDescStd}{%s}" % fmt(rec_de[2]) + "\n",
        r"\newcommand{\dRecGap}{%s}" % fmt(rec_de[1] - rec_sa[1]) + "\n",
        r"\newcommand{\dSALast}{%d}" % round(sa_last) + "\n",
        r"\newcommand{\dDescLast}{%d}" % round(de_last) + "\n",
    ]))
    return ex


# --------------------------------------------------------------------------- #

def main():
    """Run every part in order and regenerate all results, tables and figures.

    Returns:
        None.
    """
    print(f"distance matrix built; baseline tour length = "
          f"{INSTANCE.tour_length(BASELINE_TOUR):.2f} (check value 94.15)\n")
    part_a()
    res_b = part_b()
    c1 = part_c1()
    c2 = part_c2()
    best_alpha, best_T0, *_ = part_c3(c1, c2)
    part_d(res_b, (best_alpha, best_T0))
    print("\nall experiments finished.")


if __name__ == "__main__":
    main()
