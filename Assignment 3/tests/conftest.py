"""Shared fixtures; puts `code/` on the import path so the tests import the
modules exactly as `run_experiments.py` does."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from ga_tsp import BASELINE_TOUR, TSPInstance, TwoOptNeighbourhood  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")

# The two parents of Part A2
P1 = [0, 4, 1, 7, 3, 9, 2, 6, 8, 5, 15, 12, 18, 10, 16, 13, 11, 17, 14, 19]
P2 = [0, 11, 5, 13, 2, 16, 14, 9, 15, 6, 10, 1, 4, 17, 7, 8, 18, 19, 3, 12]


@pytest.fixture(scope="session")
def instance():
    return TSPInstance()


@pytest.fixture(scope="session")
def nb(instance):
    return TwoOptNeighbourhood(instance)


@pytest.fixture
def baseline_tour():
    return list(BASELINE_TOUR)
