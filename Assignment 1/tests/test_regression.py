"""The solver still reproduces the numbers recorded in `results/`, which are
the numbers the report prints. A change that alters any of them changes the
report and must be followed by a rerun of `run_experiments.py`."""

import csv
import os

import numpy as np
import pytest

from conftest import RESULTS
from sa_tsp import BASELINE_TOUR, GeometricCooling, SimulatedAnnealing, TwoOptNeighbourhood

SEEDS = range(10)


def read_csv(name):
    with open(os.path.join(RESULTS, name), newline="") as fh:
        return list(csv.DictReader(fh))


def summary(instance, T0, alpha):
    runs = [SimulatedAnnealing(instance, GeometricCooling(T0=T0, alpha=alpha), seed=s,
                               keep_history=False).run() for s in SEEDS]
    lengths = np.array([r.best_length for r in runs])
    return lengths.min(), lengths.mean(), lengths.std(ddof=1), runs[0].n_moves


def test_baseline_run_matches_the_recorded_first_ten_moves(instance):
    trace = SimulatedAnnealing(instance, seed=7).run().trace

    for row, recorded in zip(trace, read_csv("b5_first10_moves.csv"), strict=True):
        assert (row["i"], row["j"]) == (int(recorded["i"]), int(recorded["j"]))
        assert f"{row['delta']:.2f}" == recorded["delta"]
        assert row["decision"] == recorded["decision"]
        assert f"{row['current_length']:.2f}" == recorded["current_length"]
        assert f"{row['best_length']:.2f}" == recorded["best_length"]


def test_baseline_run_matches_the_recorded_best_tour(instance):
    result = SimulatedAnnealing(instance, seed=7).run()
    with open(os.path.join(RESULTS, "b5_best_tour.txt")) as fh:
        recorded = dict(line.split(":", 1) for line in fh if ":" in line)

    tour = [int(c) for c in recorded["best tour   "].split(",")]
    assert result.best_tour + [result.best_tour[0]] == tour
    assert f"{result.best_length:.2f}" == recorded["best length "].strip() == "40.80"


@pytest.mark.parametrize("row", read_csv("c1_alpha_summary.csv"), ids=lambda r: f"alpha={r['alpha']}")
def test_c1_summary_matches_the_recorded_numbers(instance, row):
    best, mean, std, moves = summary(instance, 3.0, float(row["alpha"]))

    assert (f"{best:.2f}", f"{mean:.2f}", f"{std:.2f}") == (row["best"], row["mean"], row["std"])
    assert moves == int(row["moves"])


@pytest.mark.parametrize("row", read_csv("c2_T0_summary.csv"), ids=lambda r: f"T0={r['T0']}")
def test_c2_summary_matches_the_recorded_numbers(instance, row):
    best, mean, std, moves = summary(instance, float(row["T0"]), 0.90)

    assert (f"{best:.2f}", f"{mean:.2f}", f"{std:.2f}") == (row["best"], row["mean"], row["std"])
    assert moves == int(row["moves"])


def test_c3_recommended_matches_the_recorded_numbers(instance):
    recorded = read_csv("c3_comparison.csv")[1]
    best, mean, std, moves = summary(instance, 6.0, 0.99)

    assert (f"{best:.2f}", f"{mean:.2f}", f"{std:.2f}") == (recorded["best"], recorded["mean"], recorded["std"])
    assert moves == int(recorded["moves"])


# every Part D escape must start from a strict 2-opt local optimum that is also the incumbent
def test_recorded_escapes_start_from_a_two_opt_local_optimum(instance):
    nb = TwoOptNeighbourhood(instance)
    result = SimulatedAnnealing(instance, GeometricCooling(T0=6.0, alpha=0.99), seed=7).run()
    h = result.history
    escapes = {int(row["iteration"]): row for row in read_csv("d1_escapes.csv")}
    assert escapes

    tour = list(BASELINE_TOUR)
    for t in range(result.n_moves):
        if t in escapes:
            assert all(nb.delta(tour, (i, j)) > 1e-9
                       for i in range(20) for j in range(20) if nb.is_valid(i, j))
            assert f"{instance.tour_length(tour):.4f}" == escapes[t]["len_before"]
            assert f"{h['delta'][t]:.4f}" == escapes[t]["delta"] and h["accepted"][t]
        if h["accepted"][t]:
            tour = nb.apply(tour, (int(h["i"][t]), int(h["j"][t])))
