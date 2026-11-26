"""
IE 58006 (Heuristic Optimization) -- Assignment #2
Tabu Search for the 20-city Euclidean TSP.

Object-oriented implementation.  Each part of the assignment becomes one class,
so the responsibilities stay separated and testable:

    TSPInstance          B1  solution representation and objective
    TwoOptNeighbourhood  B2  the 170 moves, the four-edge Delta, the reversal
    FixedTenure          B3  tabu duration d (constant)
    RandomTenure         C2  tabu duration drawn uniformly from [dmin, dmax]
    TabuMemory           B3  short-term memory: when an edge may be re-inserted
    FrequencyMemory      C3  long-term memory: how often an edge was inserted
    TabuSearch           B2/B4  best admissible move, aspiration, main loop
    TSResult                 the read-only outcome of a single run

Everything is implemented from scratch following the elementary tabu search
frame of Chapter 9 (with the long-term penalty of C3 as an option):

    1  s* <- s; initialise tabu and frequency memories
    2  for l = 1, ..., l_max do
    3      for every 2-opt move m of s: Delta(m) from the four affected edges
    4      m is admissible if it is not tabu, or if it is aspired
           (f(s) + Delta(m) < f(s*))
    5      choose the admissible m minimising  Delta(m) + F [c(e1) + c(e2)],
           even if Delta(m) > 0
    6      s <- s (+) m; make the two removed edges tabu for the next d iterations
    7      c(e) <- c(e) + 1 for the two inserted edges
    8      if f(s) < f(s*) then s* <- s

`TabuSearch.run` is a direct transcription of those lines; the per-run
bookkeeping lives in `_RunState` so that the loop stays readable and the
solver object itself carries configuration only.

No optimization / TSP / tabu-search library is used.  numpy is used only as an
array container and random-number generator, matplotlib only for plotting.

Implementation choices that are not fixed by the assignment text are marked with
"CHOICE:" and are repeated in Appendix A of the report.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------- #
# Problem instance: 20-city Euclidean TSP (Assignment #2, page 1)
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

# Baseline TS parameters (Assignment, Part B).
LMAX_BASELINE = 100            # iterations = selected moves
TENURE_BASELINE = 7            # fixed tabu duration d

# Tolerance used when comparing lengths, Deltas and scores.  Distances are
# rounded to two decimals, so genuine ties are exact; this epsilon only absorbs
# the float round-off of sums such as 2.61 + 1.79 - 1.91 - 2.33.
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
        # The same matrix as nested lists: scalar look-ups in the 170-move scan
        # are several times faster on lists than on a numpy array.
        self.D_list = self.D.tolist()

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
        """Returns: The rounded Euclidean distance between cities `a` and `b`."""
        return self.D_list[a][b]

    def tour_length(self, tour) -> float:
        """Evaluate the objective function on a tour.

        Args:
            tour: Sequence of city indices, each appearing exactly once.

        Returns:
            Length of the closed tour: the sum of the consecutive edges plus
            the edge that returns from the last city to the first.
        """
        n, D = len(tour), self.D_list
        return float(sum(D[tour[k]][tour[(k + 1) % n]] for k in range(n)))

    def __len__(self) -> int:
        """Returns: The number of cities in the instance."""
        return self.n

    def __repr__(self) -> str:
        """Returns: A short description of the instance."""
        return f"TSPInstance(n={self.n})"


def canonical(tour) -> tuple:
    """A key that is identical for every list encoding the same closed tour.

    CHOICE: two tours are "the same" iff they have the same edge set.  A closed
    undirected tour can be written starting from any city and in either
    direction.  The key rotates the list so that city 0 comes first and
    then takes the lexicographically smaller of the two directions.  It is used
    only to *count* repeated tours for the analysis of Part C; the search never
    reads it.

    Args:
        tour: A tour, each city exactly once.

    Returns:
        A tuple that is equal for two tours iff they have the same edge set.
    """
    k = list(tour).index(0)
    t = list(tour[k:]) + list(tour[:k])
    r = [t[0]] + t[:0:-1]
    return min(tuple(t), tuple(r))


# --------------------------------------------------------------------------- #
# B2. Full 2-opt neighbourhood
# --------------------------------------------------------------------------- #

class TwoOptNeighbourhood:
    """The 2-opt move set of a closed tour.

    A move is a pair of tour positions i < j.  It removes the edges
    (t_i, t_{i+1}) and (t_j, t_{j+1}) and inserts (t_i, t_j) and
    (t_{i+1}, t_{j+1}), which is realised by reversing the sub-path between
    positions i+1 and j.  Position 0 is never part of a reversal, so the first
    city of the tour never moves.
    """

    def __init__(self, instance: TSPInstance):
        """Bind the neighbourhood to an instance and list its moves.

        Args:
            instance: The problem whose distance matrix the moves are scored on.
        """
        self.instance = instance
        self.n = instance.n
        # CHOICE: the moves are enumerated -- and therefore scanned -- in
        # lexicographic order of (i, j).  Keeping the first candidate of a tie
        # is then exactly the prescribed "smallest (i, j)" tie-break.
        self.moves = [(i, j) for i in range(self.n) for j in range(i + 1, self.n)
                      if self.is_valid(i, j)]

    def is_valid(self, i: int, j: int) -> bool:
        """Test whether a position pair denotes a genuine 2-opt move.

        Two kinds of pairs are excluded, because they remove and insert exactly
        the same two edges (the assignment's "adjacent-edge moves and reversal
        of the full tour"):

          * j == i + 1         -> the two removed edges share the city t_{i+1};
          * (i, j) == (0, n-1) -> the two removed edges share the city t_0, and
                                  the reversal gives the same closed tour.

        Args:
            i: First tour position.
            j: Second tour position.

        Returns:
            True if (i, j) is one of the n(n-3)/2 valid moves.
        """
        n = self.n
        return 0 <= i < j <= n - 1 and (j - i) >= 2 and not (i == 0 and j == n - 1)

    def __len__(self) -> int:
        """Returns: The number of valid moves, n(n-3)/2 = 170 for n = 20."""
        return len(self.moves)

    def __iter__(self):
        """Yields: The valid moves (i, j) in lexicographic order."""
        return iter(self.moves)

    def delta(self, tour, move: tuple[int, int]) -> float:
        """Cost change of a move, using only the four affected edges:

            Delta = d(t_i,t_j) + d(t_{i+1},t_{j+1}) - d(t_i,t_{i+1}) - d(t_j,t_{j+1})

        Index j+1 is taken modulo n so that the closing edge is handled correctly.
        This costs O(1) instead of the O(n) of a full re-evaluation.

        Args:
            tour: The tour the move would be applied to.
            move: The position pair (i, j).

        Returns:
            f(s (+) m) - f(s); negative for an improving move.
        """
        i, j = move
        n, D = len(tour), self.instance.D_list
        a, b = tour[i], tour[i + 1]
        c, d = tour[j], tour[(j + 1) % n]
        return D[a][c] + D[b][d] - D[a][b] - D[c][d]

    def edges(self, tour, move: tuple[int, int]):
        """Name the edges a move removes and inserts, read *before* it is applied.

        Args:
            tour: The tour the move is about to be applied to.
            move: The position pair (i, j).

        Returns:
            A pair (removed, inserted), each a pair of (city, city) tuples:
            removed = ((t_i, t_i+1), (t_j, t_j+1)) and
            inserted = ((t_i, t_j), (t_i+1, t_j+1)).
        """
        i, j = move
        n = len(tour)
        a, b = tour[i], tour[i + 1]
        c, d = tour[j], tour[(j + 1) % n]
        return ((a, b), (c, d)), ((a, c), (b, d))

    def apply(self, tour, move: tuple[int, int]) -> list:
        """Apply a move to a tour.

        Args:
            tour: The tour to move away from; it is left unchanged.
            move: The position pair (i, j) to apply.

        Returns:
            A new tour in which the sub-path between positions i+1 and j is
            reversed, which replaces the two removed edges by the two inserted.
        """
        i, j = move
        new_tour = list(tour)
        new_tour[i + 1: j + 1] = reversed(new_tour[i + 1: j + 1])
        return new_tour

    def __repr__(self) -> str:
        """Returns: A short description of the move set."""
        return f"TwoOptNeighbourhood(n={self.n}, |M|={len(self)})"


# --------------------------------------------------------------------------- #
# B3 / C2. Tabu duration
# --------------------------------------------------------------------------- #

class FixedTenure:
    """A constant tabu duration d (B3, C1)."""

    randomized = False

    def __init__(self, d: int = TENURE_BASELINE):
        """Args:
            d: Number of iterations a removed edge stays forbidden; d = 0
                switches the short-term memory off.

        Raises:
            ValueError: If d is negative.
        """
        if d < 0:
            raise ValueError("the tabu duration must be non-negative")
        self.d = int(d)

    def draw(self, rng: np.random.Generator | None) -> int:
        """Returns: d; the generator is not touched."""
        return self.d

    def __repr__(self) -> str:
        """Returns: A short description of the tenure rule."""
        return f"FixedTenure(d={self.d})"


class RandomTenure:
    """A tabu duration drawn afresh, uniformly from {dmin, ..., dmax}, at every
    selected move (C2)."""

    randomized = True

    def __init__(self, dmin: int, dmax: int):
        """Args:
            dmin: Smallest duration that can be drawn.
            dmax: Largest duration that can be drawn (inclusive).

        Raises:
            ValueError: If 0 <= dmin <= dmax does not hold.
        """
        if not 0 <= dmin <= dmax:
            raise ValueError("need 0 <= dmin <= dmax")
        self.dmin, self.dmax = int(dmin), int(dmax)

    def draw(self, rng: np.random.Generator) -> int:
        """Draw one duration.

        CHOICE: one integer per selected move, from the run's own seeded
        generator, shared by both removed edges of that move.

        Args:
            rng: The run's generator; it is the only source of randomness.

        Returns:
            An integer uniformly distributed on {dmin, ..., dmax}.
        """
        return int(rng.integers(self.dmin, self.dmax + 1))

    def __repr__(self) -> str:
        """Returns: A short description of the tenure rule."""
        return f"RandomTenure([{self.dmin}, {self.dmax}])"


# --------------------------------------------------------------------------- #
# B3. Short-term (recency) memory
# --------------------------------------------------------------------------- #

class TabuMemory:
    """Short-term memory over undirected edges.

    `allowed_from[u][v]` is the first iteration at which edge {u, v} may be
    inserted again (the matrix T_ij of the Chapter 9 slides).  The convention is
    the one of Part A1(c): a move executed at iteration l with duration d makes
    its removed edges tabu during iterations l+1, ..., l+d, and they become
    allowed again at iteration l+d+1.  With d = 0 nothing is ever tabu.
    """

    def __init__(self, n: int):
        """Args:
            n: Number of cities; every edge starts out allowed.
        """
        self.n = n
        self.allowed_from = [[0] * n for _ in range(n)]

    def forbid(self, u: int, v: int, iteration: int, d: int) -> None:
        """Make edge {u, v} tabu for re-insertion during the next d iterations.

        CHOICE (fixed by Part A1(c)): allowed again from iteration l + d + 1, so
        the edge is tabu at l+1, ..., l+d.  The status is stored symmetrically:
        tabu[u][v] = tabu[v][u].

        Args:
            u, v: The two end cities of the removed edge.
            iteration: The iteration l at which the edge was removed.
            d: The tabu duration.

        Returns:
            None.
        """
        self.allowed_from[u][v] = self.allowed_from[v][u] = iteration + d + 1

    def is_tabu(self, u: int, v: int, iteration: int) -> bool:
        """Returns: True if edge {u, v} may not be inserted at `iteration`."""
        return iteration < self.allowed_from[u][v]

    def n_tabu_edges(self, iteration: int) -> int:
        """Returns: How many of the n(n-1)/2 edges are tabu at `iteration`."""
        return sum(1 for u in range(self.n) for v in range(u + 1, self.n)
                   if self.is_tabu(u, v, iteration))


# --------------------------------------------------------------------------- #
# C3. Long-term (frequency) memory
# --------------------------------------------------------------------------- #

class FrequencyMemory:
    """c[u][v] = number of times undirected edge {u, v} has been inserted by a
    selected move.

    CHOICE: all counts start at zero; the edges of the initial tour are not
    counted, since they were never inserted by a move.
    """

    def __init__(self, n: int):
        """Args:
            n: Number of cities; every count starts at zero.
        """
        self.n = n
        self.count = [[0] * n for _ in range(n)]

    def record(self, u: int, v: int) -> None:
        """Count one insertion of edge {u, v}, symmetrically.

        Returns:
            None.
        """
        self.count[u][v] += 1
        self.count[v][u] = self.count[u][v]


# --------------------------------------------------------------------------- #
# Outcome of one run
# --------------------------------------------------------------------------- #

@dataclass
class TSResult:
    """Everything a single TS run produces."""
    best_tour: list
    best_length: float
    best_iteration: int                # iteration at which s* was last improved
    final_tour: list
    final_length: float
    initial_length: float
    n_iterations: int                  # selected moves performed
    n_improving: int                   # selected moves with Delta < 0
    n_neutral: int                     # selected moves with Delta == 0
    n_worsening: int                   # selected moves with Delta > 0
    n_aspiration_used: int             # selected moves that were tabu but aspired
    n_aspired_candidates: int          # tabu candidates that met the aspiration test
    n_improving_forbidden: int         # iterations where every improving move was tabu
    n_default_aspiration: int          # iterations without any admissible move
    n_ties: int                        # iterations decided by the (i, j) tie-break
    n_distinct_tours: int              # distinct tours visited, initial one included
    n_repeated_visits: int             # visits to a tour already visited before
    first_repeat: int | None           # first iteration that revisited a tour
    mean_tabu_candidates: float        # average number of tabu moves per iteration
    trace: list = field(default_factory=list)       # detailed rows (first iterations)
    history: dict = field(default_factory=dict)     # per-iteration arrays
    params: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# B4. Per-run state: current solution, best-so-far solution, counters, logs
# --------------------------------------------------------------------------- #

class _RunState:
    """Mutable state of one TS run.

    Keeping it out of `TabuSearch` means the solver object carries only its
    configuration: it can be run repeatedly, and `run` reads like the frame.
    """

    # per-iteration arrays; entry 0 is the initial tour (no move)
    HISTORY_KEYS = ("iteration", "i", "j", "delta", "score", "tabu", "aspired",
                    "tenure", "n_tabu", "best_raw_delta", "current_length",
                    "best_length", "repeated")

    def __init__(self, instance: TSPInstance, initial_tour, trace_first: int,
                 keep_history: bool):
        """Start a run from a given tour.

        Args:
            instance: The problem, used to evaluate the starting tour and to
                re-check the bookkeeping at the end.
            initial_tour: The starting tour; it is copied, not modified.
            trace_first: How many of the first iterations to store in full
                detail for the B5 table.
            keep_history: Whether to store the per-iteration arrays.
        """
        self.instance = instance
        self.current = list(initial_tour)
        self.current_len = instance.tour_length(self.current)
        self.initial_len = self.current_len

        # B4: the best-so-far solution is stored separately from the current one.
        self.best = list(self.current)
        self.best_len = self.current_len
        self.best_iteration = 0

        self.trace_first = trace_first
        self.keep_history = keep_history
        self.trace: list = []
        self.history = {k: [] for k in self.HISTORY_KEYS}

        self.n_improving = self.n_neutral = self.n_worsening = 0
        self.n_aspiration_used = self.n_aspired_candidates = 0
        self.n_improving_forbidden = self.n_default_aspiration = 0
        self.n_ties = 0
        self.sum_tabu_candidates = 0
        self.n_iterations = 0

        # Analysis only (C1, C3): every complete tour visited, by canonical key.
        # The search never consults this set.
        self.visited = {canonical(self.current)}
        self.n_repeated = 0
        self.first_repeat = None

        if keep_history:
            self._append(iteration=0, i=-1, j=-1, delta=np.nan, score=np.nan,
                         tabu=False, aspired=False, tenure=-1, n_tabu=0,
                         best_raw_delta=np.nan, current_length=self.current_len,
                         best_length=self.best_len, repeated=False)

    def _append(self, **row) -> None:
        """Append one row to the per-iteration arrays."""
        for k in self.HISTORY_KEYS:
            self.history[k].append(row[k])

    def apply(self, move, delta: float, neighbourhood: TwoOptNeighbourhood,
              iteration: int) -> bool:
        """Move to the selected neighbour (line 6), then run the B4 update (line 8).

        The length is maintained incrementally; the best-so-far tour is copied
        only on a strict improvement, so f(s*) is monotone non-increasing.

        Args:
            move: The selected position pair (i, j).
            delta: Its true (unpenalised) cost change.
            neighbourhood: The move set that knows how to apply the move.
            iteration: The current iteration number.

        Returns:
            True if the new current tour had already been visited before.
        """
        self.current = neighbourhood.apply(self.current, move)
        self.current_len += delta
        self.n_iterations += 1
        # CHOICE: |Delta| <= EPS counts as neutral, not as worsening or improving.
        if delta < -EPS:
            self.n_improving += 1
        elif delta > EPS:
            self.n_worsening += 1
        else:
            self.n_neutral += 1
        if self.current_len < self.best_len - EPS:
            self.best = list(self.current)
            self.best_len = self.current_len
            self.best_iteration = iteration

        key = canonical(self.current)
        repeated = key in self.visited
        if repeated:
            self.n_repeated += 1
            if self.first_repeat is None:
                self.first_repeat = iteration
        else:
            self.visited.add(key)
        return repeated

    def record(self, iteration, move, edges, delta, score, tabu, aspired, tenure,
               n_tabu, best_raw_delta, repeated) -> None:
        """Log one iteration, *after* the selected move was carried out.

        Args:
            iteration: Iteration number l (1-based).
            move: The selected position pair (i, j).
            edges: The (removed, inserted) city pairs of the move.
            delta: True cost change of the move.
            score: Penalised score used for the selection (== delta if F = 0).
            tabu: Whether the move was tabu.
            aspired: Whether it was admitted by the aspiration criterion.
            tenure: Tabu duration given to its removed edges.
            n_tabu: Number of tabu candidates at this iteration.
            best_raw_delta: Smallest Delta over *all* 170 moves, tabu or not.
            repeated: Whether the new current tour had been visited before.

        Returns:
            None.
        """
        if len(self.trace) < self.trace_first:
            removed, inserted = edges
            self.trace.append({
                "iteration": iteration, "i": move[0], "j": move[1],
                "removed_edges": removed, "inserted_edges": inserted,
                "delta": delta, "score": score, "tabu": tabu, "aspired": aspired,
                "tenure": tenure, "n_tabu": n_tabu,
                "current_length": self.current_len, "best_length": self.best_len,
            })
        if self.keep_history:
            self._append(iteration=iteration, i=move[0], j=move[1], delta=delta,
                         score=score, tabu=tabu, aspired=aspired, tenure=tenure,
                         n_tabu=n_tabu, best_raw_delta=best_raw_delta,
                         current_length=self.current_len, best_length=self.best_len,
                         repeated=repeated)

    def result(self, params: dict) -> TSResult:
        """Validate the bookkeeping and freeze the run into a `TSResult`.

        Args:
            params: The configuration to record alongside the outcome.

        Returns:
            A `TSResult`.

        Raises:
            AssertionError: If the incrementally maintained length disagrees
                with a fresh evaluation of the tour.
        """
        # The incrementally updated length must match a fresh evaluation of the
        # tour; this guards against a wrong Delta or a wrong sub-path reversal.
        assert abs(self.instance.tour_length(self.current) - self.current_len) < 1e-6
        assert abs(self.instance.tour_length(self.best) - self.best_len) < 1e-6

        history = {}
        if self.keep_history:
            history = {k: np.array(v) for k, v in self.history.items()}

        n_it = max(self.n_iterations, 1)
        return TSResult(
            best_tour=self.best, best_length=self.best_len,
            best_iteration=self.best_iteration,
            final_tour=self.current, final_length=self.current_len,
            initial_length=self.initial_len, n_iterations=self.n_iterations,
            n_improving=self.n_improving, n_neutral=self.n_neutral,
            n_worsening=self.n_worsening,
            n_aspiration_used=self.n_aspiration_used,
            n_aspired_candidates=self.n_aspired_candidates,
            n_improving_forbidden=self.n_improving_forbidden,
            n_default_aspiration=self.n_default_aspiration, n_ties=self.n_ties,
            n_distinct_tours=len(self.visited), n_repeated_visits=self.n_repeated,
            first_repeat=self.first_repeat,
            mean_tabu_candidates=self.sum_tabu_candidates / n_it,
            trace=self.trace, history=history, params=params,
        )


# --------------------------------------------------------------------------- #
# B2 / B4. The solver
# --------------------------------------------------------------------------- #

@dataclass
class _Choice:
    """The candidate retained by one scan of the neighbourhood."""
    move: tuple
    delta: float
    score: float
    tabu: bool
    aspired: bool


class TabuSearch:
    """Tabu search over the full best-improvement 2-opt neighbourhood.

    The object holds configuration only, so the same solver can be run again
    (and with the same seed it returns the same result).
    """

    def __init__(self, instance: TSPInstance, tenure=None, F: float = 0.0,
                 lmax: int = LMAX_BASELINE, seed: int | None = None,
                 neighbourhood: TwoOptNeighbourhood | None = None,
                 trace_first: int = 15, keep_history: bool = True,
                 aspiration: bool = True):
        """Configure a solver.

        Args:
            instance: The problem to solve.
            tenure: A `FixedTenure` or `RandomTenure`; defaults to the
                baseline FixedTenure(7).
            F: Frequency-penalty factor of C3; 0 switches long-term memory off.
            lmax: Number of iterations (selected moves).
            seed: Seed of the run's generator. Only `RandomTenure` draws from it;
                with a fixed tenure the search is fully deterministic.
            neighbourhood: Move set; defaults to 2-opt over `instance`.
            trace_first: Number of first iterations stored in full detail.
            keep_history: Whether to store the per-iteration arrays.
            aspiration: If False, a tabu move is never admissible. Used only as
                a reference variant in the report (what aspiration buys); it is
                NOT used to guide or tune the search.
        """
        self.instance = instance
        self.tenure = tenure if tenure is not None else FixedTenure()
        self.F = float(F)
        self.lmax = int(lmax)
        self.seed = seed
        self.neighbourhood = neighbourhood or TwoOptNeighbourhood(instance)
        self.trace_first = trace_first
        self.keep_history = keep_history
        self.aspiration = aspiration

    @property
    def params(self) -> dict:
        """Returns: The configuration of this solver, as a plain dict."""
        return {"tenure": repr(self.tenure), "F": self.F, "lmax": self.lmax,
                "seed": self.seed, "aspiration": self.aspiration}

    @staticmethod
    def admissible(is_tabu: bool, candidate_length: float, best_length: float,
                   aspiration: bool = True) -> tuple[bool, bool]:
        """The admissibility rule of B3/B4 (also used to answer Part A2).

        A non-tabu move is always admissible. A tabu move is admissible only if
        the aspiration criterion holds: its *true* (unpenalised) tour length is
        strictly smaller than the global best-so-far length.

        Args:
            is_tabu: Whether at least one inserted edge is currently tabu.
            candidate_length: f(s) + Delta(m), the true length after the move.
            best_length: f(s*), the best-so-far length.
            aspiration: Whether the aspiration criterion is in force.

        Returns:
            A pair (admissible, aspired); `aspired` is True only for a tabu move
            that is admitted by the aspiration criterion.
        """
        if not is_tabu:
            return True, False
        # CHOICE: aspiration only lifts the tabu status; with F > 0 an aspired
        # move is still ranked by its penalised score like every other move.
        aspired = aspiration and candidate_length < best_length - EPS
        return aspired, aspired

    def select(self, state: _RunState, tabu: TabuMemory, freq: FrequencyMemory,
               iteration: int):
        """Scan all 170 moves and keep the best admissible one (lines 3-5).

        A move is tabu if *either* of its inserted edges is tabu.  A tabu move
        is admissible only if it is aspired: its true length f(s) + Delta is
        strictly below f(s*).  Among admissible moves the one with the smallest
        score Delta + F [c(e1) + c(e2)] is kept, even if Delta > 0; the scan
        runs in lexicographic (i, j) order and a later candidate replaces the
        incumbent only if its score is smaller by more than EPS, so ties go to
        the smallest (i, j).

        Args:
            state: The run state (current tour, current and best lengths).
            tabu: Short-term memory.
            freq: Long-term memory (read only when F > 0).
            iteration: Current iteration l.

        Returns:
            A pair (choice, info). `choice` is a `_Choice`, or None if no move
            is admissible. `info` holds the diagnostics of the scan: number of
            tabu and aspired candidates, the smallest Delta over all moves, and
            whether an improving move existed / was admissible.
        """
        tour, D, n = state.current, self.instance.D_list, len(state.current)
        cur_len, best_len, F, cnt = state.current_len, state.best_len, self.F, freq.count
        allowed_from = tabu.allowed_from

        best, tied = None, False
        n_tabu = n_aspired = 0
        best_raw = math.inf
        improving_exists = improving_admissible = False
        for move in self.neighbourhood.moves:
            i, j = move
            a, b = tour[i], tour[i + 1]
            c, d = tour[j], tour[(j + 1) % n]
            delta = D[a][c] + D[b][d] - D[a][b] - D[c][d]          # four edges only
            if delta < best_raw:
                best_raw = delta
            improving = delta < -EPS
            improving_exists |= improving

            # B3: tabu if either inserted edge {a,c} or {b,d} is tabu.
            is_tabu = iteration < allowed_from[a][c] or iteration < allowed_from[b][d]
            admissible, aspired = self.admissible(is_tabu, cur_len + delta, best_len,
                                                  self.aspiration)
            n_tabu += is_tabu
            n_aspired += aspired
            if not admissible:
                continue
            improving_admissible |= improving

            score = delta + F * (cnt[a][c] + cnt[b][d]) if F else delta
            if best is None or score < best.score - EPS:
                best, tied = _Choice(move, delta, score, is_tabu, aspired), False
            elif score <= best.score + EPS:
                tied = True                         # equal score: keep the smaller (i, j)

        info = {"n_tabu": n_tabu, "n_aspired": n_aspired, "best_raw_delta": best_raw,
                "improving_forbidden": improving_exists and not improving_admissible,
                "tie": tied}
        return best, info

    def default_aspiration(self, state: _RunState, tabu: TabuMemory, iteration: int):
        """Fallback when every move is tabu and none is aspired.

        CHOICE ("aspiration by default"): take the tabu move whose restriction
        expires soonest, i.e. the one minimising the later of the two
        allowed-from iterations of its inserted edges; ties go to the smallest
        (i, j).  The run counts how often this happens; in every experiment of
        the report it never does.

        Returns:
            A `_Choice` flagged as tabu and not aspired.
        """
        tour, n = state.current, len(state.current)
        nb = self.neighbourhood

        def expiry(move):
            i, j = move
            a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
            return max(tabu.allowed_from[a][c], tabu.allowed_from[b][d])

        move = min(nb.moves, key=lambda m: (expiry(m), m))
        delta = nb.delta(tour, move)
        return _Choice(move, delta, delta, True, False)

    def run(self, initial_tour=BASELINE_TOUR) -> TSResult:
        """Run tabu search; a transcription of the frame in the module docstring.

        Args:
            initial_tour: Starting tour; defaults to the baseline tour of the
                assignment sheet. It is copied, not modified.

        Returns:
            A `TSResult` with the best-so-far tour and its length, the final
            current tour, the move counters, the B5 trace and, if
            `keep_history` is set, the per-iteration arrays.
        """
        rng = np.random.default_rng(self.seed)
        nb, n = self.neighbourhood, self.instance.n
        state = _RunState(self.instance, initial_tour, self.trace_first, self.keep_history)
        tabu = TabuMemory(n)                                          # line 1
        freq = FrequencyMemory(n)

        # CHOICE: l_max counts selected moves; iteration 0 is the initial tour.
        for it in range(1, self.lmax + 1):                            # line 2
            choice, info = self.select(state, tabu, freq, it)         # lines 3-5
            if choice is None:
                state.n_default_aspiration += 1
                choice = self.default_aspiration(state, tabu, it)
            state.sum_tabu_candidates += info["n_tabu"]
            state.n_aspired_candidates += info["n_aspired"]
            state.n_improving_forbidden += int(info["improving_forbidden"])
            state.n_ties += int(info["tie"])
            if choice.aspired:
                state.n_aspiration_used += 1

            edges = nb.edges(state.current, choice.move)
            (r1, r2), (e1, e2) = edges
            d = self.tenure.draw(rng)
            tabu.forbid(*r1, it, d)                                   # line 6
            tabu.forbid(*r2, it, d)
            freq.record(*e1)                                          # line 7
            freq.record(*e2)
            repeated = state.apply(choice.move, choice.delta, nb, it)  # lines 6, 8
            state.record(it, choice.move, edges, choice.delta, choice.score,
                         choice.tabu, choice.aspired, d, info["n_tabu"],
                         info["best_raw_delta"], repeated)

        return state.result(self.params)

    def __repr__(self) -> str:
        """Returns: A short description of the solver's configuration."""
        return (f"TabuSearch({self.instance!r}, {self.tenure!r}, F={self.F}, "
                f"lmax={self.lmax}, seed={self.seed})")


def steepest_descent(instance: TSPInstance, initial_tour=BASELINE_TOUR,
                     neighbourhood: TwoOptNeighbourhood | None = None):
    """Best-improvement 2-opt descent: the same scan as TS, but it stops at the
    first tour without an improving move.

    Used only as a *reference* in the report (where a memoryless search gets
    stuck); it never guides or tunes the tabu search.

    Args:
        instance: The problem.
        initial_tour: Starting tour; it is copied, not modified.
        neighbourhood: Move set; defaults to 2-opt over `instance`.

    Returns:
        A triple (tour, length, iterations) of the 2-opt local optimum reached.
    """
    nb = neighbourhood or TwoOptNeighbourhood(instance)
    tour, length, it = list(initial_tour), instance.tour_length(initial_tour), 0
    while True:
        best_move, best_delta = None, -EPS
        for move in nb.moves:
            delta = nb.delta(tour, move)
            if delta < best_delta - EPS:
                best_move, best_delta = move, delta
        if best_move is None:
            return tour, length, it
        tour = nb.apply(tour, best_move)
        length += best_delta
        it += 1


def is_two_opt_local_optimum(instance: TSPInstance, tour, strict: bool = False) -> bool:
    """Test whether no 2-opt move shortens a tour.

    Args:
        instance: The problem.
        tour: The tour to test.
        strict: If True, also require that no move leaves the length unchanged.

    Returns:
        True if every one of the 170 moves has Delta >= 0 (> 0 if strict).
    """
    nb = TwoOptNeighbourhood(instance)
    limit = EPS if strict else -EPS
    return all(nb.delta(tour, m) > limit for m in nb.moves)


# --------------------------------------------------------------------------- #
# Self-check (B1 implementation check: the baseline tour must measure 94.15)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    instance = TSPInstance()
    L0 = instance.tour_length(BASELINE_TOUR)
    print(f"baseline initial tour length = {L0:.2f}  (expected 94.15)")
    assert abs(L0 - 94.15) < 1e-6, "distance / tour-length code does not match the check value"

    res = TabuSearch(instance, FixedTenure(TENURE_BASELINE)).run()
    print(f"baseline run (d={TENURE_BASELINE}, lmax={LMAX_BASELINE}): best = "
          f"{res.best_length:.2f} found at iteration {res.best_iteration}")
    print(f"worsening moves selected: {res.n_worsening}; aspiration used: "
          f"{res.n_aspiration_used}; repeated tours: {res.n_repeated_visits}")
    print("best tour:", res.best_tour)
