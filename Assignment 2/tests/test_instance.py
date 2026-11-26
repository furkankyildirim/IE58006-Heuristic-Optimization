"""B1: distance matrix, objective and tour identity."""

import numpy as np
import pytest

from ts_tsp import canonical


def test_baseline_tour_matches_the_check_value(instance, baseline_tour):
    assert instance.tour_length(baseline_tour) == pytest.approx(94.15)


def test_distance_matrix_is_symmetric_rounded_and_zero_on_the_diagonal(instance):
    D = instance.D
    assert D.shape == (20, 20)
    assert np.array_equal(D, D.T)
    assert np.all(np.diag(D) == 0)
    assert np.allclose(D, np.round(D, 2))


@pytest.mark.parametrize("a, b, expected", [(10, 2, 2.61), (3, 9, 1.79), (10, 3, 1.91), (2, 9, 2.33)])
def test_part_a1_distances(instance, a, b, expected):
    assert instance.distance(a, b) == pytest.approx(expected)


def test_part_a1_tour_length(instance, s_a1):
    assert instance.tour_length(s_a1) == pytest.approx(41.15)


def test_canonical_identifies_rotations_and_reversals(baseline_tour):
    t = baseline_tour
    rotated = t[5:] + t[:5]
    reversed_ = [t[0]] + t[:0:-1]

    assert canonical(rotated) == canonical(t) == canonical(reversed_)
    assert canonical(t[:2][::-1] + t[2:]) != canonical(t)
