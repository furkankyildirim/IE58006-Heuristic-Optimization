"""
IE 58006 (Heuristic Optimization) -- Assignment #1
Simulated Annealing for the 20-city Euclidean TSP.

Object-oriented implementation.  Each part of the assignment becomes one class,
so the responsibilities stay separated and testable:

    TSPInstance          B1  solution representation and objective
    TwoOptNeighbourhood  B2  the move set M, the four-edge Delta, the reversal
    GeometricCooling     B3  the temperature schedule
    SimulatedAnnealing   B3/B4  acceptance rule, main loop, current vs best-so-far
    SAResult                 the read-only outcome of a single run

Everything is implemented from scratch following the simulated annealing frame
prescribed by the assignment:

    1  T <- Tinit
    2  while T > Tend do
    3      randomly generate m in M
    4      Delta = f(s (+) m) - f(s)
    5      randomly generate 0 < u < 1
    6      if Delta < 0 or exp(-Delta/T) > u then m is accepted
    7          s <- s (+) m
    8      T <- alpha * T                    (here: only every `interval` moves)

`SimulatedAnnealing.run` is a direct transcription of those eight lines; the
per-run bookkeeping lives in `_RunState` so that the loop stays readable and the
solver object itself is immutable and reusable.

No optimization / TSP / simulated-annealing library is used.  numpy is used only
as an array container and random-number generator, matplotlib only for plotting.

Implementation choices that are not fixed by the assignment text are marked with
"CHOICE:" and are repeated in Appendix A of the report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- #
# Problem instance: 20-city Euclidean TSP (Assignment #1, page 1)
# --------------------------------------------------------------------------- #

CITY_COORDS = np.array(
    [
        (0.5, 0.5),   # 0
        (2.0, 0.8),   # 1
        (4.2, 0.5),   # 2
        (5.4, 2.0),   # 3
        (5.0, 4.0),   # 4
        (3.2, 5.1),   # 5
        (1.0, 4.7),   # 6
        (0.2, 3.0),   # 7
        (2.3, 2.2),   # 8
        (3.8, 2.8),   # 9
        (6.8, 0.7),   # 10
        (8.5, 1.1),   # 11
        (9.2, 3.4),   # 12
        (8.1, 5.2),   # 13
        (6.3, 5.5),   # 14
        (1.1, 7.0),   # 15
        (3.6, 7.4),   # 16
        (6.0, 7.2),   # 17
        (8.8, 7.0),   # 18
        (9.7, 5.5),   # 19
    ],
    dtype=float,
)

# Baseline initial tour.  Each city is stored exactly once; the tour is closed
# implicitly by returning from the last city to city 0.
BASELINE_TOUR = [0, 4, 1, 7, 3, 9, 2, 6, 8, 5, 15, 12, 18, 10, 16, 13, 11, 17, 14, 19]

# Baseline SA parameters (Assignment B3).
T0_BASELINE = 3.0
TMIN_BASELINE = 0.02
ALPHA_BASELINE = 0.90
COOLING_INTERVAL = 20          # reduce T every 20 candidate moves
SEED_BASELINE = 7

# Tolerance used when comparing tour lengths.  Distances are rounded to two
# decimals, so genuine ties are exact; this epsilon only absorbs the float
# round-off that accumulates in the incremental length update.
EPS = 1e-9


# --------------------------------------------------------------------------- #
# B1. Solution representation and objective
# --------------------------------------------------------------------------- #

class TSPInstance:
    """The problem: city coordinates, distance matrix and objective function.

    A solution is a plain Python list holding each city index exactly once; the
    tour is closed implicitly by returning from the last city to the first.
    """

    def __init__(self, coords: np.ndarray = CITY_COORDS):
        """Build the instance and pre-compute its distance matrix.

        Args:
            coords: Array of shape (n, 2) with the (x, y) coordinate of each
                city. Defaults to the 20 cities of the assignment sheet.
        """
        self.coords = np.asarray(coords, dtype=float)
        self.n = len(self.coords)
        self.D = self._distance_matrix()

    def _distance_matrix(self) -> np.ndarray:
        """Compute the symmetric Euclidean distance matrix of the instance.

        Each entry is rounded to two decimals, as prescribed:

            d_ij = round( sqrt((x_i - x_j)^2 + (y_i - y_j)^2), 2 )

        Returns:
            An (n, n) float array with a zero diagonal.
        """
        n = self.n
        D = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j:
                    dx = self.coords[i, 0] - self.coords[j, 0]
                    dy = self.coords[i, 1] - self.coords[j, 1]
                    D[i, j] = round(math.sqrt(dx * dx + dy * dy), 2)
        return D

    def distance(self, a: int, b: int) -> float:
        """Look up the distance between two cities.

        Args:
            a: Index of the first city.
            b: Index of the second city.

        Returns:
            The rounded Euclidean distance between city `a` and city `b`.
        """
        return float(self.D[a, b])

    def tour_length(self, tour) -> float:
        """Evaluate the objective function on a tour.

        Args:
            tour: Sequence of city indices, each appearing exactly once.

        Returns:
            Length of the closed tour: the sum of the consecutive edges plus
            the edge that returns from the last city to the first.
        """
        n = len(tour)
        return float(sum(self.D[tour[k], tour[(k + 1) % n]] for k in range(n)))

    def __len__(self) -> int:
        """Returns: The number of cities in the instance."""
        return self.n

    def __repr__(self) -> str:
        """Returns: A short description of the instance."""
        return f"TSPInstance(n={self.n})"


# --------------------------------------------------------------------------- #
# B2. Random 2-opt neighbourhood
# --------------------------------------------------------------------------- #

class TwoOptNeighbourhood:
    """The move set M of a closed tour.

    A move is a pair of tour positions i < j.  It removes the edges
    (t_i, t_{i+1}) and (t_j, t_{j+1}) and adds (t_i, t_j) and (t_{i+1}, t_{j+1}),
    which is realised by reversing the sub-path between positions i+1 and j.
    """

    def __init__(self, instance: TSPInstance):
        """Bind the neighbourhood to an instance.

        Args:
            instance: The problem whose distance matrix the moves are scored on.
        """
        self.instance = instance
        self.n = instance.n

    def is_valid(self, i: int, j: int) -> bool:
        """Test whether a position pair denotes a genuine 2-opt move.

        Two position pairs are degenerate and are excluded, because they remove
        and add exactly the same two edges:

          * j == i + 1         -> the two removed edges share the city t_{i+1};
          * (i, j) == (0, n-1) -> reversing the whole tour gives the same closed tour.

        Args:
            i: First tour position.
            j: Second tour position; must satisfy i < j.

        Returns:
            True if (i, j) is one of the n(n-3)/2 valid moves.
        """
        n = self.n
        return 0 <= i < j <= n - 1 and (j - i) >= 2 and not (i == 0 and j == n - 1)

    def __len__(self) -> int:
        """Size of the move set M.

        CHOICE: the move set has n(n-3)/2 = 170 distinct moves for n = 20, the
        standard number of 2-opt moves of a symmetric closed tour.

        Returns:
            The number of valid moves.
        """
        return self.n * (self.n - 3) // 2

    def random_move(self, rng: np.random.Generator) -> tuple[int, int]:
        """Draw one valid move uniformly at random (line 3 of the SA frame).

        CHOICE: two positions are drawn uniformly from {0,...,n-1}, ordered, and
        redrawn while the pair is degenerate.  Rejection sampling keeps the
        distribution uniform over the 170 valid moves.

        Args:
            rng: Seeded generator; it is the only source of randomness, so the
                run is reproducible.

        Returns:
            A valid position pair (i, j) with i < j.
        """
        while True:
            a, b = rng.integers(0, self.n, size=2)
            i, j = (int(a), int(b)) if a < b else (int(b), int(a))
            if self.is_valid(i, j):
                return i, j

    def delta(self, tour, move: tuple[int, int]) -> float:
        """Cost change of a move, using only the four affected edges:

            Delta = d(t_i,t_j) + d(t_{i+1},t_{j+1}) - d(t_i,t_{i+1}) - d(t_j,t_{j+1})

        Index j+1 is taken modulo n so that the closing edge is handled correctly.
        This costs O(1) instead of the O(n) of a full re-evaluation.

        Args:
            tour: The tour the move would be applied to.
            move: The position pair (i, j) returned by `random_move`.

        Returns:
            f(s (+) m) - f(s); negative for an improving move.
        """
        i, j = move
        n, D = len(tour), self.instance.D
        t_i, t_i1 = tour[i], tour[i + 1]
        t_j, t_j1 = tour[j], tour[(j + 1) % n]
        return float(D[t_i, t_j] + D[t_i1, t_j1] - D[t_i, t_i1] - D[t_j, t_j1])

    def apply(self, tour, move: tuple[int, int]) -> list:
        """Apply a move to a tour (line 7 of the SA frame).

        Args:
            tour: The tour to move away from; it is left unchanged.
            move: The position pair (i, j) to apply.

        Returns:
            A new tour in which the sub-path between positions i+1 and j is
            reversed, which replaces the two removed edges by the two added ones.
        """
        i, j = move
        new_tour = list(tour)
        new_tour[i + 1: j + 1] = reversed(new_tour[i + 1: j + 1])
        return new_tour

    def edges(self, tour, move: tuple[int, int]):
        """Name the four cities a move touches, read *before* it is applied.

        Used only for the detailed B5 trace.

        Args:
            tour: The tour the move is about to be applied to.
            move: The position pair (i, j).

        Returns:
            A pair (removed, added); each is itself a pair of (city, city)
            tuples, so removed = ((t_i, t_i+1), (t_j, t_j+1)) and
            added = ((t_i, t_j), (t_i+1, t_j+1)).
        """
        i, j = move
        n = len(tour)
        a, b = tour[i], tour[i + 1]
        c, d = tour[j], tour[(j + 1) % n]
        return ((a, b), (c, d)), ((a, c), (b, d))

    def __repr__(self) -> str:
        """Returns: A short description of the move set."""
        return f"TwoOptNeighbourhood(n={self.n}, |M|={len(self)})"


# --------------------------------------------------------------------------- #
# B3. Cooling schedule
# --------------------------------------------------------------------------- #

class GeometricCooling:
    """Geometric schedule T_k = T0 * alpha^k, reduced once every `interval`
    candidate moves rather than after every single move.

    Iterating over the object yields the temperature of each level while
    T > Tmin, which is lines 2 and 8 of the SA frame.
    """

    def __init__(self, T0: float = T0_BASELINE, Tmin: float = TMIN_BASELINE,
                 alpha: float = ALPHA_BASELINE, interval: int = COOLING_INTERVAL):
        """Define the schedule.

        Args:
            T0: Initial temperature T_init.
            Tmin: Stopping temperature T_end; the loop runs while T > Tmin.
            alpha: Cooling factor, 0 < alpha < 1.
            interval: Candidate moves performed at each temperature level.

        Raises:
            ValueError: If alpha is outside (0, 1) or Tmin is not in (0, T0).
        """
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if not 0.0 < Tmin < T0:
            raise ValueError("Tmin must satisfy 0 < Tmin < T0")
        self.T0, self.Tmin, self.alpha, self.interval = T0, Tmin, alpha, interval

    @property
    def n_levels(self) -> int:
        """Returns: The number of temperature levels,
        ceil( log(Tmin/T0) / log(alpha) )."""
        return math.ceil(math.log(self.Tmin / self.T0) / math.log(self.alpha))

    @property
    def n_moves(self) -> int:
        """Total number of candidate moves a run will perform.

        CHOICE: the loop runs while T > Tmin, so the total effort is
        deterministic and known before the run starts.

        Returns:
            n_levels * interval.
        """
        return self.n_levels * self.interval

    def temperature_at(self, move_index: int) -> float:
        """Temperature in force during a given candidate move (A2).

        Args:
            move_index: 0-based index of the candidate move.

        Returns:
            T0 * alpha ** (move_index // interval).
        """
        return self.T0 * self.alpha ** (move_index // self.interval)

    def __iter__(self):
        """Walk the schedule, which is lines 2 and 8 of the SA frame.

        Yields:
            The temperature of each level, for as long as T > Tmin.
        """
        T = self.T0
        while T > self.Tmin:
            yield T
            T *= self.alpha

    def __repr__(self) -> str:
        """Returns: A short description of the schedule."""
        return (f"GeometricCooling(T0={self.T0}, Tmin={self.Tmin}, "
                f"alpha={self.alpha}, interval={self.interval})")


# --------------------------------------------------------------------------- #
# Outcome of one run
# --------------------------------------------------------------------------- #

@dataclass
class SAResult:
    """Everything a single SA run produces."""
    best_tour: list
    best_length: float
    final_tour: list
    final_length: float
    initial_length: float
    n_moves: int                       # candidate moves performed before T <= Tmin
    n_temperature_levels: int
    n_improving_proposed: int          # Delta < 0
    n_neutral_proposed: int            # Delta == 0
    n_worsening_proposed: int          # Delta > 0
    n_worsening_accepted: int
    n_accepted: int
    sum_worsening_delta: float = 0.0   # sum of Delta over proposals with Delta > 0
    trace: list = field(default_factory=list)       # detailed rows (first moves)
    history: dict = field(default_factory=dict)     # per-iteration arrays
    params: dict = field(default_factory=dict)

    @property
    def worsening_acceptance_pct(self) -> float:
        """Returns: The percentage of *proposed worsening* moves (Delta > 0)
        that were accepted, or NaN if none was proposed."""
        if self.n_worsening_proposed == 0:
            return float("nan")
        return 100.0 * self.n_worsening_accepted / self.n_worsening_proposed

    @property
    def mean_worsening_delta(self) -> float:
        """Returns: The average size of a *proposed* uphill step, or NaN if none
        was proposed. It grows as the tour improves."""
        if self.n_worsening_proposed == 0:
            return float("nan")
        return self.sum_worsening_delta / self.n_worsening_proposed


# --------------------------------------------------------------------------- #
# B4. Per-run state: current solution, best-so-far solution, counters, logs
# --------------------------------------------------------------------------- #

class _RunState:
    """Mutable state of one SA run.

    Keeping it out of `SimulatedAnnealing` means the solver object carries only
    its configuration: it can be run repeatedly, and `run` reads like the frame.
    """

    HISTORY_KEYS = ("iteration", "T", "i", "j", "current_length", "best_length",
                    "delta", "accepted")

    def __init__(self, instance: TSPInstance, initial_tour,
                 trace_first: int, keep_history: bool):
        """Start a run from a given tour.

        Args:
            instance: The problem, used to evaluate the starting tour and to
                re-check the bookkeeping at the end.
            initial_tour: The starting tour; it is copied, not modified.
            trace_first: How many of the first candidate moves to store in full
                detail for the B5 table.
            keep_history: Whether to store the per-iteration arrays the plots need.
        """
        self.instance = instance
        self.current = list(initial_tour)
        self.current_len = instance.tour_length(self.current)
        self.initial_len = self.current_len

        # B4: the best-so-far solution is stored separately from the current one.
        self.best = list(self.current)
        self.best_len = self.current_len

        self.it = 0
        self.levels = 0
        self.trace_first = trace_first
        self.keep_history = keep_history
        self.trace: list = []
        self.history = {k: [] for k in self.HISTORY_KEYS}

        self.n_improving = self.n_neutral = self.n_worsening = 0
        self.n_worsening_accepted = self.n_accepted = 0
        self.sum_worsening_delta = 0.0

    @property
    def tracing(self) -> bool:
        """Returns: True while the detailed trace is still being filled."""
        return len(self.trace) < self.trace_first

    def count(self, delta: float, accepted: bool) -> None:
        """Update the acceptance statistics, counted over *proposed* moves.

        Args:
            delta: Cost change of the proposed move.
            accepted: Whether the acceptance rule took it.

        Returns:
            None.
        """
        if delta < 0:
            self.n_improving += 1
        elif delta == 0:
            self.n_neutral += 1
        else:
            self.n_worsening += 1
            self.sum_worsening_delta += delta
            if accepted:
                self.n_worsening_accepted += 1

    def apply(self, move, delta: float, neighbourhood: TwoOptNeighbourhood) -> None:
        """Move to the neighbour (line 7), then run the B4 best-so-far update.

        The length is maintained incrementally; the best-so-far tour is copied
        only on a strict improvement.

        Args:
            move: The accepted position pair (i, j).
            delta: Its cost change, added to the current length.
            neighbourhood: The move set that knows how to apply the move.

        Returns:
            None.
        """
        self.current = neighbourhood.apply(self.current, move)
        self.current_len += delta
        self.n_accepted += 1
        if self.current_len < self.best_len - EPS:
            self.best = list(self.current)
            self.best_len = self.current_len

    def record(self, T, move, edges, delta, p, u, accepted) -> None:
        """Log one candidate move, *after* the acceptance decision was carried out.

        Args:
            T: Temperature in force for this move.
            move: The proposed position pair (i, j).
            edges: The (removed, added) city pairs, or None when not tracing.
            delta: Cost change of the proposal.
            p: Acceptance probability, or None where the rule did not need one.
            u: The uniform draw, or None where none was made.
            accepted: Whether the move was taken.

        Returns:
            None.
        """
        if self.tracing:
            removed, added = edges
            self.trace.append({
                "iteration": self.it, "T": T, "i": move[0], "j": move[1],
                "removed_edges": removed, "added_edges": added,
                "delta": delta, "p": p, "u": u,
                "decision": "accepted" if accepted else "rejected",
                "current_length": self.current_len, "best_length": self.best_len,
            })
        if self.keep_history:
            for key, value in zip(self.HISTORY_KEYS,
                                  (self.it, T, move[0], move[1], self.current_len,
                                   self.best_len, delta, accepted)):
                self.history[key].append(value)
        self.it += 1

    def result(self, params: dict) -> SAResult:
        """Validate the bookkeeping and freeze the run into an `SAResult`.

        Args:
            params: The configuration to record alongside the outcome.

        Returns:
            An `SAResult` holding the best and final tours, the acceptance
            counters, the trace and (if requested) the per-iteration history.

        Raises:
            AssertionError: If the incrementally maintained length disagrees
                with a fresh evaluation of the tour.
        """
        # The incrementally updated length must match a fresh evaluation of the
        # tour; this guards against a wrong delta or a wrong sub-path reversal.
        assert abs(self.instance.tour_length(self.current) - self.current_len) < 1e-6
        assert abs(self.instance.tour_length(self.best) - self.best_len) < 1e-6

        history = {}
        if self.keep_history:
            history = {k: np.array(v, dtype=bool) if k == "accepted" else np.array(v)
                       for k, v in self.history.items()}

        return SAResult(
            best_tour=self.best, best_length=self.best_len,
            final_tour=self.current, final_length=self.current_len,
            initial_length=self.initial_len,
            n_moves=self.it, n_temperature_levels=self.levels,
            n_improving_proposed=self.n_improving,
            n_neutral_proposed=self.n_neutral,
            n_worsening_proposed=self.n_worsening,
            n_worsening_accepted=self.n_worsening_accepted,
            n_accepted=self.n_accepted,
            sum_worsening_delta=self.sum_worsening_delta,
            trace=self.trace, history=history, params=params,
        )


# --------------------------------------------------------------------------- #
# B3 / B4. The solver
# --------------------------------------------------------------------------- #

class SimulatedAnnealing:
    """Simulated annealing over a random 2-opt neighbourhood.

    The object holds configuration only, so the same solver can be run again
    (and with the same seed it returns the same result).
    """

    def __init__(self, instance: TSPInstance, schedule: GeometricCooling | None = None,
                 neighbourhood: TwoOptNeighbourhood | None = None,
                 seed: int = SEED_BASELINE, trace_first: int = 10,
                 keep_history: bool = True, accept_worsening: bool = True):
        """Configure a solver.

        Args:
            instance: The problem to solve.
            schedule: Temperature schedule; defaults to the baseline schedule
                of B3 (T0 = 3.0, Tmin = 0.02, alpha = 0.90, every 20 moves).
            neighbourhood: Move set; defaults to 2-opt over `instance`.
            seed: Seed of the run's generator, which fixes the whole run.
            trace_first: Number of first candidate moves stored in full detail
                for the B5 table.
            keep_history: Whether to store current / best / T per iteration for
                the B5 plot.
            accept_worsening: If False, every worsening move is rejected. This
                turns the procedure into a random-order 2-opt descent and is
                used only as a reference curve in Part D; it is NOT used to
                guide or tune the SA search. The draw of u is kept, so that
                both variants consume the same random stream.
        """
        self.instance = instance
        self.schedule = schedule if schedule is not None else GeometricCooling()
        self.neighbourhood = neighbourhood or TwoOptNeighbourhood(instance)
        self.seed = seed
        self.trace_first = trace_first
        self.keep_history = keep_history
        self.accept_worsening = accept_worsening

    @property
    def params(self) -> dict:
        """Returns: The configuration of this solver, as a plain dict, for
        recording alongside a result."""
        s = self.schedule
        return {"T0": s.T0, "Tmin": s.Tmin, "alpha": s.alpha,
                "cooling_interval": s.interval, "seed": self.seed}

    @staticmethod
    def acceptance_probability(delta: float, T: float) -> float:
        """Metropolis acceptance probability of a proposed move.

        Args:
            delta: Cost change of the proposal.
            T: Current temperature.

        Returns:
            exp(-delta / T) for a worsening move, 1.0 for delta <= 0.
        """
        return 1.0 if delta <= 0 else math.exp(-delta / T)

    def decide(self, delta: float, T: float,
               rng: np.random.Generator) -> tuple[bool, float | None, float | None]:
        """Apply the acceptance rule, which is lines 5-6 of the frame.

        Args:
            delta: Cost change of the proposed move.
            T: Current temperature.
            rng: The run's generator; u is drawn from it for Delta > 0 only.

        Returns:
            A triple (accepted, p, u). `p` and `u` are None where the rule does
            not need them, i.e. whenever Delta <= 0.
        """
        if delta < 0:
            return True, None, None                   # improving -> always accepted
        if delta == 0:
            # CHOICE: Delta == 0 gives p = exp(0) = 1 > u for every u, so the
            # acceptance rule accepts it.  It is counted as "neutral", not as
            # a worsening move, in the acceptance statistics.
            return True, None, None
        p = math.exp(-delta / T)
        # CHOICE: u is drawn only when it is needed, i.e. for Delta > 0,
        # exactly as prescribed in B3 of the assignment.
        u = float(rng.random())
        return bool(u < p) and self.accept_worsening, p, u

    def run(self, initial_tour=BASELINE_TOUR) -> SAResult:
        """Run simulated annealing; a transcription of the eight-line frame.

        Args:
            initial_tour: Starting tour; defaults to the baseline tour of the
                assignment sheet. It is copied, not modified.

        Returns:
            An `SAResult` with the best-so-far tour and its length, the final
            current tour, the acceptance counters, the B5 trace and, if
            `keep_history` is set, the per-iteration arrays.
        """
        rng = np.random.default_rng(self.seed)
        nb = self.neighbourhood
        state = _RunState(self.instance, initial_tour, self.trace_first,
                          self.keep_history)

        for T in self.schedule:                             # lines 2 and 8
            state.levels += 1
            for _ in range(self.schedule.interval):
                move = nb.random_move(rng)                  # line 3
                delta = nb.delta(state.current, move)       # line 4
                edges = nb.edges(state.current, move) if state.tracing else None
                accepted, p, u = self.decide(delta, T, rng)  # lines 5-6
                state.count(delta, accepted)
                if accepted:
                    state.apply(move, delta, nb)            # line 7
                state.record(T, move, edges, delta, p, u, accepted)

        return state.result(self.params)

    def __repr__(self) -> str:
        """Returns: A short description of the solver's configuration."""
        return (f"SimulatedAnnealing({self.instance!r}, {self.schedule!r}, "
                f"seed={self.seed})")


# --------------------------------------------------------------------------- #
# Self-check (B1 implementation check: the baseline tour must measure 94.15)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    instance = TSPInstance()
    L0 = instance.tour_length(BASELINE_TOUR)
    print(f"baseline initial tour length = {L0:.2f}  (expected 94.15)")
    assert abs(L0 - 94.15) < 1e-6, "distance / tour-length code does not match the check value"

    res = SimulatedAnnealing(instance, GeometricCooling(), seed=SEED_BASELINE).run()
    print(f"baseline run: best = {res.best_length:.2f} after {res.n_moves} candidate moves "
          f"({res.n_temperature_levels} temperature levels)")
    print(f"worsening moves accepted: {res.n_worsening_accepted}/{res.n_worsening_proposed} "
          f"= {res.worsening_acceptance_pct:.1f}%")
    print("best tour:", res.best_tour)
