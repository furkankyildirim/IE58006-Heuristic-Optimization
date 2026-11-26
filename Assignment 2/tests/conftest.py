"""Shared fixtures; puts `code/` on the import path so the tests import the
modules exactly as `run_experiments.py` does."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from ts_tsp import BASELINE_TOUR, TSPInstance, TwoOptNeighbourhood  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

# s of Part A1: the 2-opt local optimum with f(s) = 41.15
S_A1 = [0, 7, 6, 15, 16, 17, 14, 13, 18, 19, 12, 11, 10, 3, 2, 9, 4, 5, 8, 1]


@pytest.fixture(scope="session")
def instance():
    return TSPInstance()


@pytest.fixture(scope="session")
def nb(instance):
    return TwoOptNeighbourhood(instance)


@pytest.fixture
def baseline_tour():
    return list(BASELINE_TOUR)


@pytest.fixture
def s_a1():
    return list(S_A1)
