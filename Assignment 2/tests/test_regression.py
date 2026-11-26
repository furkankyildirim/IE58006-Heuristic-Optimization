"""The solver still reproduces the numbers recorded in `results/`, which are
the numbers the report prints. A change that alters any of them changes the
report and must be followed by a rerun of `run_experiments.py`."""

import csv
import json
import os

import numpy as np
import pytest

from conftest import RESULTS
from ts_tsp import FixedTenure, RandomTenure, TabuSearch


def read_csv(name):
    with open(os.path.join(RESULTS, name), newline="") as fh:
        return list(csv.DictReader(fh))


def test_part_a_values():
    with open(os.path.join(RESULTS, "part_a.json")) as fh:
        a = json.load(fh)

    assert f"{a['delta']:+.2f}" == "+0.16" and f"{a['f_new']:.2f}" == "41.31"
    assert a["tabu_window"] == [13, 14, 15, 16, 17] and a["first_free"] == 18
    assert a["a2_selected"] == "M1" and a["a2_new_best"] == pytest.approx(41.00)


def test_baseline_run_matches_the_recorded_first_15_iterations(instance):
    trace = TabuSearch(instance, FixedTenure(7)).run().trace

    for row, rec in zip(trace, read_csv("b5_first15_iterations.csv"), strict=True):
        assert (row["i"], row["j"]) == (int(rec["i"]), int(rec["j"]))
        assert f"{row['delta']:.2f}" == rec["delta"]
        assert str(row["tabu"]) == rec["tabu"] and str(row["aspired"]) == rec["aspiration"]
        assert row["n_tabu"] == int(rec["tabu_candidates"])
        assert f"{row['current_length']:.2f}" == rec["current_length"]
        assert f"{row['best_length']:.2f}" == rec["best_length"]


def test_baseline_run_matches_the_recorded_best_tour(instance):
    result = TabuSearch(instance, FixedTenure(7)).run()
    with open(os.path.join(RESULTS, "b5_best_tour.txt")) as fh:
        rec = {k.strip(): v.strip() for k, v in (line.split(":", 1) for line in fh)}

    assert result.best_tour + [result.best_tour[0]] == [int(c) for c in rec["best tour"].split(",")]
    assert f"{result.best_length:.2f}" == rec["best length"] == "40.57"
    assert str(result.n_worsening) == rec["worsening"]


@pytest.mark.parametrize("row", read_csv("c1_tenure.csv"), ids=lambda r: f"d={r['d']}")
def test_c1_matches_the_recorded_numbers(instance, row):
    r = TabuSearch(instance, FixedTenure(int(row["d"]))).run()

    assert f"{r.best_length:.2f}" == row["best_length"]
    assert (r.best_iteration, r.n_worsening, r.n_aspiration_used, r.n_repeated_visits) == (
        int(row["best_iteration"]), int(row["worsening"]), int(row["aspiration_used"]),
        int(row["repeated_visits"]))


@pytest.mark.parametrize("row", read_csv("c2_random_summary.csv"), ids=lambda r: r["range"])
def test_c2_matches_the_recorded_numbers(instance, row):
    dmin, dmax = map(int, row["range"].strip("[]").split(","))
    L = np.array([TabuSearch(instance, RandomTenure(dmin, dmax), seed=s, keep_history=False).run()
                  .best_length for s in range(10)])

    assert (f"{L.min():.3f}", f"{L.mean():.3f}", f"{L.std(ddof=1):.3f}") == (
        row["best"], row["mean"], row["std"])


@pytest.mark.parametrize("row", read_csv("c3_frequency.csv"), ids=lambda r: f"F={r['F']}")
def test_c3_matches_the_recorded_numbers(instance, row):
    r = TabuSearch(instance, FixedTenure(0), F=float(row["F"])).run()

    assert f"{r.best_length:.2f}" == row["best_length"]
    assert (r.n_distinct_tours, r.n_repeated_visits) == (
        int(row["distinct_tours"]), int(row["repeated_visits"]))
