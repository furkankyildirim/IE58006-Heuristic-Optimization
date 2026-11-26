"""B3 / C2 / C3: tabu memory, tenure rules and frequency memory."""

import numpy as np
import pytest

from ts_tsp import FixedTenure, FrequencyMemory, RandomTenure, TabuMemory


def test_part_a1c_tenure_window():
    # executed at iteration 12 with d = 5: tabu during 13..17, allowed again at 18
    mem = TabuMemory(20)
    mem.forbid(10, 3, 12, 5)
    mem.forbid(2, 9, 12, 5)

    assert [l for l in range(13, 25) if mem.is_tabu(10, 3, l)] == [13, 14, 15, 16, 17]
    assert not mem.is_tabu(10, 3, 18) and not mem.is_tabu(2, 9, 18)


def test_tabu_status_is_symmetric():
    mem = TabuMemory(20)
    mem.forbid(4, 11, 3, 7)

    assert mem.is_tabu(11, 4, 10) and mem.is_tabu(4, 11, 10)
    assert mem.allowed_from[4][11] == mem.allowed_from[11][4] == 11
    assert mem.n_tabu_edges(10) == 1


def test_duration_zero_never_forbids_anything():
    mem = TabuMemory(20)
    mem.forbid(1, 2, 5, 0)

    assert not mem.is_tabu(1, 2, 6)


def test_frequency_memory_is_symmetric():
    freq = FrequencyMemory(20)
    freq.record(3, 9)
    freq.record(9, 3)

    assert freq.count[3][9] == freq.count[9][3] == 2


def test_fixed_tenure_rejects_negative_durations():
    with pytest.raises(ValueError):
        FixedTenure(-1)


def test_random_tenure_draws_every_value_of_its_range_and_nothing_else():
    rng = np.random.default_rng(0)
    draws = {RandomTenure(5, 10).draw(rng) for _ in range(2000)}

    assert draws == set(range(5, 11))


def test_random_tenure_rejects_an_empty_range():
    with pytest.raises(ValueError):
        RandomTenure(5, 4)
