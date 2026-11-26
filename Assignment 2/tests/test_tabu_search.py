"""B2-B4 and C2-C3: the search itself.

The central test re-implements tabu search independently -- full tour
re-evaluation instead of the four-edge Delta, a dictionary of removal times
instead of the allowed-from matrix, and an explicit (score, i, j) minimum for
the tie-break -- and checks that the solver selects exactly the same moves.
"""

import numpy as np
import pytest

from ts_tsp import (
    BASELINE_TOUR, FixedTenure, RandomTenure, TabuSearch, TSPInstance, TwoOptNeighbourhood,
    is_two_opt_local_optimum, steepest_descent,
)


def reference_ts(instance, tour, lmax, d=0, F=0.0, tenures=None, aspiration=True):
    """A deliberately naive tabu search, written from the assignment text."""
    n = instance.n
    pairs = [(i, j) for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]
    tour = list(tour)
    cur = instance.tour_length(tour)
    best = cur
    removed_at = {}                      # frozenset(edge) -> (iteration, tenure)
    count = {}                           # frozenset(edge) -> insertions
    moves = []
    for l in range(1, lmax + 1):
        cands = []
        for i, j in pairs:
            new = tour[:i + 1] + tour[i + 1:j + 1][::-1] + tour[j + 1:]
            length = instance.tour_length(new)                    # full re-evaluation
            ins = [frozenset((tour[i], tour[j])), frozenset((tour[i + 1], tour[(j + 1) % n]))]
            tabu = any(e in removed_at and l <= removed_at[e][0] + removed_at[e][1] for e in ins)
            if tabu and not (aspiration and length < best - 1e-9):
                continue
            score = (length - cur) + F * sum(count.get(e, 0) for e in ins)
            cands.append((round(score, 6), i, j, new, length, ins))
        _, i, j, new, length, ins = min(cands, key=lambda c: c[:3])
        dur = d if tenures is None else tenures[l - 1]
        for e in (frozenset((tour[i], tour[i + 1])), frozenset((tour[j], tour[(j + 1) % n]))):
            removed_at[e] = (l, dur)
        for e in ins:
            count[e] = count.get(e, 0) + 1
        tour, cur = new, length
        best = min(best, cur)
        moves.append((i, j))
    return moves, best


def moves_of(result):
    h = result.history
    return list(zip(h["i"][1:].tolist(), h["j"][1:].tolist()))


@pytest.mark.parametrize("d", [0, 1, 3, 7, 20])
def test_selected_moves_match_an_independent_implementation(instance, d):
    result = TabuSearch(instance, FixedTenure(d)).run()
    ref_moves, ref_best = reference_ts(instance, BASELINE_TOUR, 100, d=d)

    assert moves_of(result) == ref_moves
    assert result.best_length == pytest.approx(ref_best)


@pytest.mark.parametrize("F", [0.05, 0.40])
def test_frequency_penalised_moves_match_an_independent_implementation(instance, F):
    result = TabuSearch(instance, FixedTenure(0), F=F).run()
    ref_moves, ref_best = reference_ts(instance, BASELINE_TOUR, 100, d=0, F=F)

    assert moves_of(result) == ref_moves
    assert result.best_length == pytest.approx(ref_best)


def test_random_tenure_moves_match_an_independent_implementation(instance):
    result = TabuSearch(instance, RandomTenure(2, 5), seed=3).run()
    ref_moves, _ = reference_ts(instance, BASELINE_TOUR, 100,
                                tenures=result.history["tenure"][1:].tolist())

    assert moves_of(result) == ref_moves


def test_moves_without_aspiration_match_an_independent_implementation(instance):
    result = TabuSearch(instance, FixedTenure(7), aspiration=False).run()
    ref_moves, _ = reference_ts(instance, BASELINE_TOUR, 100, d=7, aspiration=False)

    assert moves_of(result) == ref_moves
    assert result.n_aspiration_used == 0


def test_ties_go_to_the_smallest_i_j_on_a_grid_full_of_ties():
    grid = np.array([(x, y) for y in range(3) for x in range(4)], dtype=float)
    inst = TSPInstance(grid)
    start = [0, 5, 2, 7, 1, 4, 11, 6, 9, 3, 8, 10]
    result = TabuSearch(inst, FixedTenure(3), lmax=40).run(start)
    ref_moves, _ = reference_ts(inst, start, 40, d=3)

    assert result.n_ties > 0
    assert moves_of(result) == ref_moves


@pytest.mark.parametrize("cur, best, tabu, expected", [
    (41.00, 41.15, True, (True, True)),       # M1: tabu but aspired
    (41.30, 41.15, False, (True, False)),     # M2
    (42.00, 41.15, False, (True, False)),     # M3
    (41.70, 41.15, True, (False, False)),     # M4: tabu, not aspired
    (41.15, 41.15, True, (False, False)),     # equal is not strictly better
])
def test_admissibility_rule_of_part_a2(cur, best, tabu, expected):
    assert TabuSearch.admissible(tabu, cur, best) == expected


def test_aspiration_can_be_switched_off():
    assert TabuSearch.admissible(True, 40.0, 41.15, aspiration=False) == (False, False)


def test_current_length_is_tracked_and_best_so_far_is_monotone(instance, nb):
    result = TabuSearch(instance).run()
    h = result.history

    tour = list(BASELINE_TOUR)
    for l in range(1, len(h["iteration"])):
        tour = nb.apply(tour, (int(h["i"][l]), int(h["j"][l])))
        assert instance.tour_length(tour) == pytest.approx(h["current_length"][l])
    assert np.all(np.diff(h["best_length"]) <= 1e-12)
    assert np.allclose(h["best_length"], np.minimum.accumulate(h["current_length"]))


def test_a_worsening_move_is_selected_from_the_local_optimum(instance, s_a1):
    assert is_two_opt_local_optimum(instance, s_a1, strict=True)
    result = TabuSearch(instance, FixedTenure(7), lmax=1).run(s_a1)

    assert result.n_worsening == 1
    assert moves_of(result) == [(12, 14)]          # the cheapest move, Delta = +0.16
    assert result.best_length == pytest.approx(41.15)


def test_steepest_descent_stops_at_the_part_a1_local_optimum(instance, s_a1):
    tour, length, iterations = steepest_descent(instance)

    assert tour == s_a1 and length == pytest.approx(41.15) and iterations == 12


def test_d0_and_F0_are_the_same_run(instance):
    a = TabuSearch(instance, FixedTenure(0)).run()
    b = TabuSearch(instance, FixedTenure(0), F=0.0).run()

    assert moves_of(a) == moves_of(b)


def test_fixed_tenure_runs_are_deterministic_and_seeded_runs_reproducible(instance):
    assert moves_of(TabuSearch(instance, seed=1).run()) == moves_of(TabuSearch(instance, seed=2).run())
    r1 = TabuSearch(instance, RandomTenure(5, 10), seed=4).run()
    r2 = TabuSearch(instance, RandomTenure(5, 10), seed=4).run()
    assert moves_of(r1) == moves_of(r2)


def test_repeated_and_distinct_tours_add_up(instance):
    for d in (0, 3, 7):
        r = TabuSearch(instance, FixedTenure(d)).run()
        assert r.n_repeated_visits + r.n_distinct_tours == r.n_iterations + 1


def test_default_aspiration_when_every_move_is_tabu():
    # five cities have only five moves; a long tenure soon forbids all of them
    pts = np.array([(0, 0), (2, 0), (3, 2), (1, 3), (-1, 2)], dtype=float)
    inst = TSPInstance(pts)
    result = TabuSearch(inst, FixedTenure(50), lmax=20).run([0, 2, 4, 1, 3])

    assert result.n_default_aspiration > 0
    assert result.n_iterations == 20
    assert inst.tour_length(result.best_tour) == pytest.approx(result.best_length)
