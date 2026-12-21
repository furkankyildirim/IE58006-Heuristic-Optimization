"""Common protocol: the edge diversity measure and unique cycles."""

import itertools

import numpy as np
import pytest

from ga_tsp import canonical, edge_distance, edge_set, population_diversity, unique_cycles


def naive_diversity(tours):
    pairs = list(itertools.combinations(tours, 2))
    return sum(1 - len(edge_set(s) & edge_set(t)) / len(s) for s, t in pairs) / len(pairs)


def reverse(t):
    return [t[0]] + t[:0:-1]


def test_edge_set_includes_the_closing_edge(baseline_tour):
    E = edge_set(baseline_tour)
    assert len(E) == 20 and (0, 19) in E


def test_reversal_is_the_same_cycle(baseline_tour):
    r = reverse(baseline_tour)
    assert r != baseline_tour
    assert canonical(r) == canonical(baseline_tour)
    assert edge_distance(r, baseline_tour) == 0.0


def test_fast_diversity_equals_the_pairwise_definition():
    rng = np.random.default_rng(3)
    for mu in (2, 5, 30):
        tours = [[0] + rng.permutation(np.arange(1, 20)).tolist() for _ in range(mu)]
        tours += [tours[0], reverse(tours[1])]                     # duplicates count as D = 0
        assert population_diversity(tours) == pytest.approx(naive_diversity(tours), abs=1e-12)


def test_clone_population_has_zero_diversity(baseline_tour):
    assert population_diversity([baseline_tour] * 4 + [reverse(baseline_tour)]) == 0.0
    assert unique_cycles([baseline_tour] * 4 + [reverse(baseline_tour)]) == 1


def test_unique_cycles_counts_edge_sets():
    a = [0, 1, 2, 3, 4]
    b = [0, 2, 1, 3, 4]
    assert unique_cycles([a, reverse(a), b, b]) == 2
