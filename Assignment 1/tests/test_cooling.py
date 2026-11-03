"""B3: the geometric cooling schedule."""

import math

import pytest

from sa_tsp import GeometricCooling


def test_baseline_schedule_has_48_levels_and_960_moves():
    # 3.0 * 0.9^47 > 0.02 >= 3.0 * 0.9^48
    schedule = GeometricCooling()

    assert schedule.n_levels == 48
    assert schedule.n_moves == 960
    assert len(list(schedule)) == 48


# assignment A2(a)
@pytest.mark.parametrize("moves, expected", [(0, 3.0), (19, 3.0), (20, 2.7),
                                             (100, 1.77147), (200, 1.0460353203)])
def test_temperature_after_m_moves(moves, expected):
    assert GeometricCooling().temperature_at(moves) == pytest.approx(expected)


def test_iteration_yields_the_geometric_sequence_while_above_tmin():
    temperatures = list(GeometricCooling())

    assert temperatures[0] == 3.0
    for previous, current in zip(temperatures, temperatures[1:]):
        assert current == pytest.approx(0.9 * previous)
    assert temperatures[-1] > 0.02
    assert temperatures[-1] * 0.9 <= 0.02


# C1 / C2 / C3 move counts of the report
@pytest.mark.parametrize("T0, alpha, moves", [
    (3.0, 0.80, 460), (3.0, 0.90, 960), (3.0, 0.95, 1960), (3.0, 0.99, 9980),
    (1.0, 0.90, 760), (6.0, 0.90, 1100), (6.0, 0.99, 11360), (1.0, 0.99, 7800),
])
def test_number_of_candidate_moves(T0, alpha, moves):
    schedule = GeometricCooling(T0=T0, alpha=alpha)

    assert schedule.n_moves == moves
    assert schedule.n_moves == 20 * math.ceil(math.log(0.02 / T0) / math.log(alpha))
    assert len(list(schedule)) * 20 == moves


@pytest.mark.parametrize("kwargs", [
    {"alpha": 0.0}, {"alpha": 1.0}, {"alpha": 1.5},
    {"Tmin": 0.0}, {"Tmin": 3.0}, {"T0": 0.02, "Tmin": 0.02},
])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        GeometricCooling(**kwargs)
