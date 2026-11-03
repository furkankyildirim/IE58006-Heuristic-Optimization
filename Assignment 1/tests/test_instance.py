"""B1: distance matrix and objective."""

import numpy as np
import pytest

from sa_tsp import TSPInstance


def test_distances_are_rounded_to_two_decimals():
    instance = TSPInstance(np.array([(0.5, 0.5), (2.0, 0.8)]))

    # sqrt(1.5^2 + 0.3^2) = 1.5297...
    assert instance.distance(0, 1) == 1.53
    assert instance.distance(1, 0) == 1.53
    assert instance.distance(0, 0) == 0.0


def test_distance_matrix_is_symmetric_with_zero_diagonal(instance):
    assert instance.D.shape == (20, 20)
    assert np.array_equal(instance.D, instance.D.T)
    assert np.all(np.diag(instance.D) == 0.0)
    assert np.all(instance.D[~np.eye(20, dtype=bool)] > 0.0)


def test_every_distance_has_at_most_two_decimals(instance):
    assert np.allclose(instance.D * 100, np.round(instance.D * 100))


# the implementation check of the assignment sheet
def test_baseline_tour_has_the_length_the_assignment_states(instance, baseline_tour):
    assert instance.tour_length(baseline_tour) == pytest.approx(94.15)


def test_tour_length_includes_the_closing_edge():
    instance = TSPInstance(np.array([(0.0, 0.0), (3.0, 0.0), (3.0, 4.0)]))

    assert instance.tour_length([0, 1, 2]) == pytest.approx(3.0 + 4.0 + 5.0)


def test_tour_length_does_not_depend_on_the_rotation_or_direction(instance, baseline_tour):
    rotated = baseline_tour[5:] + baseline_tour[:5]
    reversed_tour = baseline_tour[::-1]

    assert instance.tour_length(rotated) == pytest.approx(94.15)
    assert instance.tour_length(reversed_tour) == pytest.approx(94.15)
