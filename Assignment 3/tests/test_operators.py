"""A1/A2 and B2: rank selection, OX crossover and swap mutation."""

import itertools

import numpy as np
import pytest

from conftest import P1, P2
from ga_tsp import RankSelection, order_crossover, rotate_to_zero, swap_mutation, two_positions


# ---- rank-based selection -------------------------------------------------- #

def test_a1_weights_probabilities_and_intervals():
    two, one = RankSelection(4, 2), RankSelection(4, 1)

    assert two.weights == [16, 9, 4, 1] and two.total == 30
    assert one.weights == [4, 3, 2, 1] and one.total == 10
    assert two.probabilities() == pytest.approx([16 / 30, 9 / 30, 4 / 30, 1 / 30])
    assert one.intervals()[2] == pytest.approx((0.7, 0.9))


@pytest.mark.parametrize("p", [1, 2])
def test_a1_roulette_draws(p):
    sel = RankSelection(4, p)
    assert (sel.pick(0.38), sel.pick(0.86)) == (0, 2)          # ranks 1 and 3


def test_intervals_are_half_open():
    sel = RankSelection(4, 2)
    assert sel.pick(0.0) == 0
    assert sel.pick(16 / 30) == 1                               # lower end belongs to rank 2
    assert sel.pick(np.nextafter(1.0, 0.0)) == 3


def test_linear_weights_of_part_b():
    sel = RankSelection(30)
    assert sel.weights[0] == 30 and sel.weights[-1] == 1 and sel.total == 465


def test_empirical_selection_frequencies():
    sel = RankSelection(10)
    rng = np.random.default_rng(0)
    counts = np.bincount([sel.draw(rng) for _ in range(200_000)], minlength=10) / 200_000
    assert counts == pytest.approx(sel.probabilities(), abs=4e-3)


# ---- OX crossover ----------------------------------------------------------- #

def test_a2_child():
    child, info = order_crossover(P1, P2, 4, 8, details=True)

    assert info["segment"] == [3, 9, 2, 6, 8] and info["last"] == 8
    assert info["scan"][:4] == [18, 19, 3, 12] and info["scan"][-1] == 8
    assert info["raw"] == [3, 9, 2, 6, 8, 18, 19, 12, 0, 11, 5, 13, 16, 14, 15, 10, 1, 4, 17, 7]
    assert child == [0, 11, 5, 13, 16, 14, 15, 10, 1, 4, 17, 7, 3, 9, 2, 6, 8, 18, 19, 12]


def test_textbook_figure_example():
    # The OX example of the textbook (Fig. 10.8), with cities relabelled 1..12 -> 0..11.
    p1 = [c - 1 for c in (9, 5, 12, 8, 2, 6, 1, 11, 3, 10, 4, 7)]
    p2 = [c - 1 for c in (3, 11, 4, 8, 12, 5, 1, 2, 10, 6, 9, 7)]
    expected = [c - 1 for c in (2, 6, 1, 11, 4, 8, 12, 5, 10, 9, 7, 3)]
    _, info = order_crossover(p1, p2, 4, 7, details=True)
    assert info["raw"] == expected


def test_ten_city_example():
    p1 = [0, 1, 8, 9, 2, 3, 4, 5, 6, 7]
    p2 = [0, 7, 6, 5, 4, 9, 3, 2, 8, 1]
    child, info = order_crossover(p1, p2, 3, 5, details=True)
    assert info["raw"] == [9, 2, 3, 8, 1, 0, 7, 6, 5, 4]
    assert child == [0, 7, 6, 5, 4, 9, 2, 3, 8, 1]


def test_child_properties_on_random_parents(instance):
    rng = np.random.default_rng(1)
    n = instance.n
    for _ in range(500):
        p1 = [0] + rng.permutation(np.arange(1, n)).tolist()
        p2 = [0] + rng.permutation(np.arange(1, n)).tolist()
        a, b = sorted(two_positions(rng, 1, n - 1))
        child = order_crossover(p1, p2, a, b)

        assert instance.is_feasible(child)
        seg = p1[a:b + 1]
        k = child.index(seg[0])
        assert [child[(k + t) % n] for t in range(len(seg))] == seg     # segment kept, same direction
        last = p2.index(seg[-1])
        rest = [c for c in (p2[(last + 1 + t) % n] for t in range(n)) if c not in seg]
        assert [child[(k + len(seg) + t) % n] for t in range(len(rest))] == rest


def test_identical_parents_give_the_same_tour(baseline_tour):
    for a, b in itertools.combinations(range(1, 20), 2):
        assert order_crossover(baseline_tour, baseline_tour, a, b) == baseline_tour


def test_full_segment_returns_the_first_parent():
    assert order_crossover(P1, P2, 1, 19) == P1


def test_rotation_keeps_the_direction():
    assert rotate_to_zero([3, 1, 0, 2]) == [0, 2, 3, 1]


# ---- mutation and position draws ------------------------------------------- #

def test_swap_mutation(baseline_tour):
    t = swap_mutation(baseline_tour, 3, 12)
    assert t[3] == baseline_tour[12] and t[12] == baseline_tour[3]
    assert sum(x != y for x, y in zip(t, baseline_tour)) == 2
    assert baseline_tour[3] == 7                                   # the input is not modified


def test_two_positions_are_distinct_and_uniform():
    rng = np.random.default_rng(2)
    draws = [two_positions(rng, 1, 19) for _ in range(68_400)]
    assert all(i != j and 1 <= i <= 19 and 1 <= j <= 19 for i, j in draws)
    counts = {}
    for d in draws:
        counts[d] = counts.get(d, 0) + 1
    assert len(counts) == 19 * 18                                  # every ordered pair occurs
    assert min(counts.values()) > 140 and max(counts.values()) < 270  # expected 200 each
