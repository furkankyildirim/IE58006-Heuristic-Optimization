"""Shared fixtures; puts `code/` on the import path so the tests import the
modules exactly as `run_experiments.py` does."""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))

from sa_tsp import BASELINE_TOUR, TSPInstance  # noqa: E402

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")


@pytest.fixture(scope="session")
def instance():
    return TSPInstance()


@pytest.fixture
def baseline_tour():
    return list(BASELINE_TOUR)
