"""B2: the 2-opt move set, the four-edge Delta and the reversal."""

import collections

import numpy as np
import pytest

from sa_tsp import TwoOptNeighbourhood

# assignment A1: removes (4, 1) and (5, 15), adds (4, 5) and (1, 15)
A1_MOVE = (1, 9)


@pytest.fixture(scope="module")
def nb(instance):
    return TwoOptNeighbourhood(instance)


def test_delta_of_the_assignment_move(nb, baseline_tour):
    # 2.11 + 6.26 - 4.39 - 2.83
    assert nb.delta(baseline_tour, A1_MOVE) == pytest.approx(1.15)


def test_edges_of_the_assignment_move(nb, baseline_tour):
    removed, added = nb.edges(baseline_tour, A1_MOVE)

    assert removed == ((4, 1), (5, 15))
    assert added == ((4, 5), (1, 15))


def test_apply_reverses_the_subpath_and_matches_delta(nb, instance, baseline_tour):
    new_tour = nb.apply(baseline_tour, A1_MOVE)

    assert new_tour == [0, 4, 5, 8, 6, 2, 9, 3, 7, 1, 15, 12, 18, 10, 16, 13, 11, 17, 14, 19]
    assert instance.tour_length(new_tour) == pytest.approx(95.30)


def test_apply_leaves_the_input_tour_unchanged(nb, baseline_tour):
    before = list(baseline_tour)

    nb.apply(baseline_tour, A1_MOVE)

    assert baseline_tour == before


def test_apply_wraps_the_second_edge_to_the_first_city_at_the_last_position(nb, instance, baseline_tour):
    move = (3, 19)

    new_tour = nb.apply(baseline_tour, move)

    assert new_tour[0] == baseline_tour[0]
    assert instance.tour_length(new_tour) == pytest.approx(
        instance.tour_length(baseline_tour) + nb.delta(baseline_tour, move))


def test_is_valid_only_for_moves_that_change_the_tour(nb):
    assert nb.is_valid(1, 9)
    assert nb.is_valid(0, 18)
    assert not nb.is_valid(4, 5)      # j = i + 1
    assert not nb.is_valid(0, 19)     # whole-tour reversal
    assert not nb.is_valid(9, 1)      # i > j
    assert not nb.is_valid(3, 20)     # out of range


def test_move_set_has_n_times_n_minus_3_over_2_moves(nb):
    valid = [(i, j) for i in range(20) for j in range(20) if nb.is_valid(i, j)]

    assert len(nb) == 170
    assert len(valid) == 170


# the four-edge Delta must equal a full re-evaluation for every valid move,
# on several random tours, so no index (including the closing edge) is off by one
def test_delta_equals_full_reevaluation_for_every_move(nb, instance):
    rng = np.random.default_rng(123)
    for _ in range(5):
        tour = [0] + list(rng.permutation(np.arange(1, 20)))
        length = instance.tour_length(tour)
        for i in range(20):
            for j in range(i + 1, 20):
                if not nb.is_valid(i, j):
                    continue
                new_tour = nb.apply(tour, (i, j))
                assert sorted(new_tour) == list(range(20))
                assert instance.tour_length(new_tour) == pytest.approx(length + nb.delta(tour, (i, j)))


def test_random_move_is_always_valid(nb):
    rng = np.random.default_rng(0)

    for _ in range(5000):
        assert nb.is_valid(*nb.random_move(rng))


# rejection sampling should make every one of the 170 moves equally likely;
# a chi-square statistic far above its 169 degrees of freedom would flag a bias
def test_random_move_is_uniform_over_the_move_set(nb):
    rng = np.random.default_rng(0)
    draws = 170 * 400

    counts = collections.Counter(nb.random_move(rng) for _ in range(draws))

    assert len(counts) == 170
    expected = draws / 170
    chi2 = sum((c - expected) ** 2 / expected for c in counts.values())
    assert chi2 < 230   # ~ the 0.999 quantile of chi-square with 169 d.o.f.


def test_random_move_never_reverses_the_whole_tour(nb):
    rng = np.random.default_rng(7)

    assert all(nb.random_move(rng) != (0, 19) for _ in range(5000))
