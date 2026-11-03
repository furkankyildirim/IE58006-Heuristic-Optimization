"""B3 / B4: the acceptance rule, the main loop, current vs best-so-far."""

import math

import numpy as np
import pytest

import sa_tsp
from sa_tsp import BASELINE_TOUR, GeometricCooling, SAResult, SimulatedAnnealing


class StubRng:
    """Returns a fixed u and counts how often it was asked for one."""

    def __init__(self, u):
        self.u = u
        self.draws = 0

    def random(self):
        self.draws += 1
        return self.u


class RecordingRng:
    """Wraps a real generator and records every u the solver draws."""

    def __init__(self, seed):
        self._rng = REAL_DEFAULT_RNG(seed)
        self.us = []

    def integers(self, *args, **kwargs):
        return self._rng.integers(*args, **kwargs)

    def random(self):
        u = float(self._rng.random())
        self.us.append(u)
        return u


REAL_DEFAULT_RNG = np.random.default_rng


@pytest.fixture
def recorded_run(instance, monkeypatch):
    """The baseline run (seed 7) together with every u it drew, in order."""
    rngs = []

    def factory(seed):
        rngs.append(RecordingRng(seed))
        return rngs[-1]

    monkeypatch.setattr(sa_tsp.np.random, "default_rng", factory)
    result = SimulatedAnnealing(instance, seed=7).run()
    return result, rngs[0].us


@pytest.fixture(scope="module")
def baseline_result(instance):
    return SimulatedAnnealing(instance, seed=7).run()


# --------------------------------------------------------------------------- #
# the acceptance rule
# --------------------------------------------------------------------------- #

# assignment A1(b) and A1(d)
@pytest.mark.parametrize("T, p", [(3.0, 0.6816), (0.5, 0.1003)])
def test_acceptance_probability_of_the_assignment_move(T, p):
    assert SimulatedAnnealing.acceptance_probability(1.15, T) == pytest.approx(p, abs=1e-4)


def test_acceptance_probability_is_one_for_non_worsening_moves():
    assert SimulatedAnnealing.acceptance_probability(-2.0, 0.1) == 1.0
    assert SimulatedAnnealing.acceptance_probability(0.0, 0.1) == 1.0


def test_improving_move_is_accepted_without_drawing_u(instance):
    rng = StubRng(0.99)

    assert SimulatedAnnealing(instance).decide(-0.5, 3.0, rng) == (True, None, None)
    assert rng.draws == 0


def test_neutral_move_is_accepted_without_drawing_u(instance):
    rng = StubRng(0.99)

    assert SimulatedAnnealing(instance).decide(0.0, 3.0, rng) == (True, None, None)
    assert rng.draws == 0


# assignment A1(c) and A1(d): u = 0.65
@pytest.mark.parametrize("T, accepted", [(3.0, True), (0.5, False)])
def test_worsening_move_is_accepted_iff_u_below_p(instance, T, accepted):
    rng = StubRng(0.65)

    decision, p, u = SimulatedAnnealing(instance).decide(1.15, T, rng)

    assert decision is accepted
    assert p == pytest.approx(math.exp(-1.15 / T))
    assert u == 0.65
    assert rng.draws == 1


def test_descent_variant_rejects_every_worsening_move_but_still_draws_u(instance):
    rng = StubRng(0.0)

    decision, p, u = SimulatedAnnealing(instance, accept_worsening=False).decide(0.01, 3.0, rng)

    assert decision is False
    assert u == 0.0 < p
    assert rng.draws == 1


# --------------------------------------------------------------------------- #
# the main loop
# --------------------------------------------------------------------------- #

def test_best_solution_improves_on_the_initial_tour_and_is_costed_correctly(instance, baseline_result):
    assert baseline_result.initial_length == pytest.approx(94.15)
    assert baseline_result.best_length < 94.15
    assert instance.tour_length(baseline_result.best_tour) == pytest.approx(baseline_result.best_length)
    assert instance.tour_length(baseline_result.final_tour) == pytest.approx(baseline_result.final_length)


def test_same_seed_gives_the_same_run(instance, baseline_result):
    again = SimulatedAnnealing(instance, seed=7).run()

    assert again.best_tour == baseline_result.best_tour
    assert again.best_length == baseline_result.best_length
    for key, values in baseline_result.history.items():
        assert np.array_equal(again.history[key], values)


def test_the_solver_can_be_run_repeatedly(instance):
    solver = SimulatedAnnealing(instance, seed=3, keep_history=False)

    assert solver.run().best_tour == solver.run().best_tour


def test_different_seeds_give_different_runs(instance, baseline_result):
    other = SimulatedAnnealing(instance, seed=8).run()

    assert not np.array_equal(other.history["current_length"], baseline_result.history["current_length"])


def test_run_does_not_modify_the_initial_tour(instance):
    tour = list(BASELINE_TOUR)

    SimulatedAnnealing(instance, seed=7, keep_history=False).run(tour)

    assert tour == BASELINE_TOUR


# T reaches Tmin = 0.02 after 48 cooling steps; 48 * 20 candidates
def test_logs_every_candidate_until_the_temperature_reaches_the_minimum(baseline_result):
    history = baseline_result.history
    schedule = GeometricCooling()

    assert baseline_result.n_moves == 960
    assert baseline_result.n_temperature_levels == 48
    assert list(history["iteration"]) == list(range(960))
    for k, T in enumerate(history["T"]):
        assert T == pytest.approx(schedule.temperature_at(k))


def test_counters_add_up(baseline_result):
    r = baseline_result
    delta, accepted = r.history["delta"], r.history["accepted"]

    assert r.n_improving_proposed + r.n_neutral_proposed + r.n_worsening_proposed == r.n_moves
    assert r.n_improving_proposed == int(np.sum(delta < 0))
    assert r.n_worsening_proposed == int(np.sum(delta > 0))
    assert r.n_accepted == int(np.sum(accepted))
    assert r.n_worsening_accepted == int(np.sum(accepted & (delta > 0)))
    assert r.sum_worsening_delta == pytest.approx(float(np.sum(delta[delta > 0])))


# replays the whole run: every decision must follow the rule with the u that was
# actually drawn, the current length must move by Delta exactly when a move is
# accepted, and the best-so-far must be the running minimum of the current length
def test_logs_acceptance_decisions_consistent_with_the_moves(recorded_run):
    result, us = recorded_run
    h = result.history
    draws = iter(us)

    previous_current = previous_best = 94.15
    for T, delta, accepted, current, best in zip(h["T"], h["delta"], h["accepted"],
                                                 h["current_length"], h["best_length"]):
        if delta > 0:
            assert accepted == (next(draws) < math.exp(-delta / T))
        else:
            assert accepted
        expected_current = previous_current + delta if accepted else previous_current
        assert current == pytest.approx(expected_current)
        assert best <= previous_best + 1e-9
        assert best == pytest.approx(min(previous_best, current))
        previous_current, previous_best = current, best

    assert next(draws, None) is None          # u was drawn for Delta > 0 only
    assert result.best_length == pytest.approx(previous_best)


def test_current_may_get_worse_but_best_so_far_never_does(baseline_result):
    current = baseline_result.history["current_length"]
    best = baseline_result.history["best_length"]

    assert np.any(np.diff(current) > 0)
    assert np.all(np.diff(best) <= 1e-9)
    assert np.all(best <= current + 1e-9)


def test_descent_variant_never_increases_the_current_length(instance):
    result = SimulatedAnnealing(instance, seed=7, accept_worsening=False).run()
    current = result.history["current_length"]

    assert result.n_worsening_accepted == 0
    assert np.all(np.diff(current) <= 1e-9)
    assert result.final_length == pytest.approx(result.best_length)


def test_trace_holds_the_first_candidates(baseline_result):
    trace = baseline_result.trace

    assert len(trace) == 10
    assert [row["iteration"] for row in trace] == list(range(10))
    for row in trace:
        has_draw = row["delta"] > 0
        assert (row["p"] is not None) == has_draw
        assert (row["u"] is not None) == has_draw


def test_acceptance_percentages_are_nan_without_worsening_proposals():
    result = SAResult(best_tour=[], best_length=0.0, final_tour=[], final_length=0.0,
                      initial_length=0.0, n_moves=0, n_temperature_levels=0,
                      n_improving_proposed=0, n_neutral_proposed=0, n_worsening_proposed=0,
                      n_worsening_accepted=0, n_accepted=0)

    assert math.isnan(result.worsening_acceptance_pct)
    assert math.isnan(result.mean_worsening_delta)


# the recorded (i, j) of the accepted moves rebuild the run tour by tour
def test_history_moves_replay_to_the_recorded_lengths(instance, baseline_result):
    nb = sa_tsp.TwoOptNeighbourhood(instance)
    h = baseline_result.history
    tour = list(BASELINE_TOUR)

    for t in range(baseline_result.n_moves):
        assert h["delta"][t] == pytest.approx(nb.delta(tour, (int(h["i"][t]), int(h["j"][t]))))
        if h["accepted"][t]:
            tour = nb.apply(tour, (int(h["i"][t]), int(h["j"][t])))
        assert instance.tour_length(tour) == pytest.approx(h["current_length"][t])

    assert tour == baseline_result.final_tour
