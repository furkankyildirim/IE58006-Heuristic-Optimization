"""The solver still reproduces the numbers recorded in `results/`, which are
the numbers the report prints. A change that alters any of them changes the
report and must be followed by a rerun of `run_experiments.py`. Runtimes are
the only recorded values that are not reproducible, so they are not compared."""

import csv
import json
import os

import numpy as np
import pytest

from conftest import RESULTS
from ga_tsp import DistinctCycleSurvival, GeneticAlgorithm, PeriodicTwoOpt


def read_csv(name):
    with open(os.path.join(RESULTS, name), newline="") as fh:
        return list(csv.DictReader(fh))


def test_part_a_values():
    with open(os.path.join(RESULTS, "part_a.json")) as fh:
        a = json.load(fh)

    assert a["a1"]["2"]["weights"] == [16, 9, 4, 1] and a["a1"]["1"]["weights"] == [4, 3, 2, 1]
    assert a["a1"]["2"]["picks"] == a["a1"]["1"]["picks"] == [2, 0]    # 81.30 and 94.15
    assert f"{a['a2']['L_child']:.2f}" == "100.16" and f"{a['a2']['L_mutant']:.2f}" == "105.77"
    assert f"{a['a2']['delta']:+.2f}" == "+5.61"


def test_baseline_run_matches_the_recorded_generations(instance):
    res = GeneticAlgorithm(instance, seed=0).run()
    h = res.history
    for g, rec in enumerate(read_csv("b3_first_generations.csv")):
        assert int(h["evaluations"][g]) == int(rec["evaluations"])
        assert (f"{h['best'][g]:.2f}", f"{h['mean'][g]:.2f}", f"{h['worst'][g]:.2f}") == (
            rec["best"], rec["mean"], rec["worst"])
        assert int(h["unique"][g]) == int(rec["unique"])
        assert f"{h['diversity'][g]:.4f}" == rec["diversity"]


def test_baseline_run_matches_the_recorded_best_tour(instance):
    res = GeneticAlgorithm(instance, seed=0).run()
    with open(os.path.join(RESULTS, "b3_best_tour.txt")) as fh:
        rec = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in fh)}

    assert res.best_tour + [res.best_tour[0]] == [int(c) for c in rec["best tour"].split(",")]
    assert f"{res.best_length:.2f}" == rec["best length"]
    assert f"{res.initial_best_length:.2f}" == rec["initial best"]
    assert str(res.n_evaluations) == rec["evaluations"] == "12000"


@pytest.mark.parametrize("row", read_csv("c1_summary.csv"),
                         ids=lambda r: f"mu={r['mu']},pm={r['pm']}")
def test_c1_matches_the_recorded_numbers(instance, row):
    rs = [GeneticAlgorithm(instance, mu=int(row["mu"]), pm=float(row["pm"]), seed=s).run()
          for s in range(10)]
    L = np.array([r.best_length for r in rs])

    assert (f"{L.min():.4f}", f"{L.mean():.4f}", f"{L.std(ddof=1):.4f}") == (
        row["best"], row["mean"], row["std"])
    assert f"{np.mean([r.final_unique for r in rs]):.4f}" == row["unique"]


@pytest.mark.parametrize("row", read_csv("c23_summary.csv"), ids=lambda r: r["variant"])
def test_c23_matches_the_recorded_numbers(instance, row):
    kw = {"distinct": {"survival": DistinctCycleSurvival()},
          "memetic": {"local_search": PeriodicTwoOpt(instance)}}.get(row["variant"], {})
    rs = [GeneticAlgorithm(instance, mu=60, pm=0.30, seed=s, **kw).run() for s in range(10, 20)]
    L = np.array([r.best_length for r in rs])

    assert (f"{L.mean():.4f}", f"{L.std(ddof=1):.4f}") == (row["mean"], row["std"])
    assert f"{np.mean([r.n_offspring for r in rs]):.4f}" == row["offspring"]
    assert f"{np.mean([r.n_ls_scans for r in rs]):.4f}" == row["scans"]
    assert f"{np.mean([r.final_diversity for r in rs]):.4f}" == row["diversity"]


ROBUST = read_csv("robust_per_seed.csv")
N_EXTRA = sum(1 for r in ROBUST if (r["variant"], r["mu"], r["pm"]) == ("plain", "60", "0.3"))


@pytest.mark.parametrize("row", ROBUST[::N_EXTRA] + ROBUST[N_EXTRA - 1::N_EXTRA],
                         ids=lambda r: f"{r['variant']},mu={r['mu']},pm={r['pm']},seed={r['seed']}")
def test_robustness_runs_match_the_recorded_numbers(instance, row):
    """The first and the last extra seed of every configuration of Part D (c)."""
    kw = {"distinct": {"survival": DistinctCycleSurvival()},
          "memetic": {"local_search": PeriodicTwoOpt(instance)}}.get(row["variant"], {})
    res = GeneticAlgorithm(instance, mu=int(row["mu"]), pm=float(row["pm"]),
                           seed=int(row["seed"]), diagnostics=False, **kw).run()
    assert f"{res.best_length:.2f}" == row["best_length"]


def test_robustness_summary_is_consistent_with_the_runs():
    summ = {(r["variant"], r["mu"], r["pm"]): r for r in read_csv("robust_summary.csv")}
    by_cfg = {}
    for r in ROBUST:
        by_cfg.setdefault((r["variant"], r["mu"], r["pm"]), []).append(float(r["best_length"]))
    assert set(by_cfg) == set(summ) and N_EXTRA == 500
    for key, L in by_cfg.items():
        assert len(L) == N_EXTRA
        assert f"{np.mean(L):.4f}" == summ[key]["mean"]
    assert sum(int(r["blocks_picked"]) for r in summ.values() if r["variant"] == "plain") == 50
