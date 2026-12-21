"""B1: the distance matrix and the objective."""

import math

import numpy as np

from ga_tsp import BASELINE_TOUR, CITY_COORDS, TSPInstance


def test_baseline_tour_reproduces_the_implementation_check(instance):
    assert f"{instance.tour_length(BASELINE_TOUR):.2f}" == "94.15"
    assert instance.length_c(BASELINE_TOUR) == 9415


def test_distances_follow_the_rounding_rule(instance):
    for i in range(instance.n):
        for j in range(instance.n):
            exact = math.dist(CITY_COORDS[i], CITY_COORDS[j])
            assert instance.D[i, j] == round(exact, 2)
            assert instance.Dc[i][j] == round(100 * instance.D[i, j])
    assert np.array_equal(instance.D, instance.D.T)
    assert np.all(np.diag(instance.D) == 0)


def test_length_is_invariant_to_rotation_and_reversal(instance, baseline_tour):
    t = baseline_tour
    for k in range(len(t)):
        assert instance.length_c(t[k:] + t[:k]) == instance.length_c(t)
    assert instance.length_c(t[::-1]) == instance.length_c(t)


def test_feasibility_check(instance, baseline_tour):
    assert instance.is_feasible(baseline_tour)
    assert not instance.is_feasible(baseline_tour[1:] + baseline_tour[:1])   # 0 not first
    assert not instance.is_feasible([0] * 20)
    assert not instance.is_feasible(baseline_tour[:-1])


def test_distance_matrix_is_built_once():
    inst = TSPInstance()
    D = inst.D
    inst.tour_length(BASELINE_TOUR)
    assert inst.D is D
