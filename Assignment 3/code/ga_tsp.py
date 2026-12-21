"""
IE 58006 (Heuristic Optimization) -- Assignment #3
Genetic algorithm for the 20-city Euclidean TSP.

Object-oriented implementation.  Each part of the assignment becomes one class
or function, so the responsibilities stay separated and testable:

    TSPInstance             B1  coordinates, distance matrix (built once), objective
    RankSelection           A1/B2  rank weights w_r = (mu - r + 1)^p, roulette wheel
    order_crossover         A2/B2  OX: copy a segment of P1, scan P2 cyclically, rotate
    swap_mutation           A2/B2  swap two non-zero positions
    EvaluationBudget            the common protocol: at most B candidate evaluations
    ElitistSurvival         B2  (mu + lambda): keep the best mu of parents and children
    DistinctCycleSurvival   C2  keep the best representative of each distinct cycle
    TwoOptNeighbourhood     C3  the 170 moves and the four-edge Delta
    PeriodicTwoOpt          C3  one best-improvement 2-opt step on every fifth child
    GeneticAlgorithm        B2/B3  the generational loop
    GAResult                    the read-only outcome of a single run

The generational loop follows the elementary GA frame (with the local search of
C3 as an option):

    1  build the initial population P of mu tours and evaluate it
    2  while evaluations remain:
    3      rank P by increasing length
    4      repeat mu times (or until the budget is spent):
    5          select two parents by rank-based roulette wheel, with replacement
    6          with prob. p_c apply OX, otherwise copy the first parent
    7          with prob. p_m swap two cities
    8          evaluate the child once; optionally apply 2-opt (memetic GA)
    9      P <- survivors of P + children; update the best-so-far tour

Tour lengths are stored as integers in units of 0.01.  Every distance is
rounded to two decimals, so this is exact: equal lengths compare equal and
the prescribed tie rules are applied on genuine ties, never on float noise.

No optimization / TSP / genetic-algorithm library is used.  numpy is used only
as an array container and random-number generator, matplotlib only for plotting.

Implementation choices that are not fixed by the assignment text are marked with
"CHOICE:" and are repeated in Appendix A of the report.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import accumulate

import numpy as np

# --------------------------------------------------------------------------- #
# Problem instance: 20-city Euclidean TSP (Assignment #3, page 1)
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
BASELINE_TOUR = (0, 4, 1, 7, 3, 9, 2, 6, 8, 5, 15, 12, 18, 10, 16, 13, 11, 17, 14, 19)

# Baseline GA parameters (Assignment, Part B and common protocol).
MU_BASELINE = 30               # population size mu
PC_BASELINE = 0.90             # crossover probability p_c
PM_BASELINE = 0.10             # mutation probability p_m (per child)
BUDGET = 12_000                # candidate evaluations per run, initial tours included
LS_EVERY = 5                   # memetic GA: local search on every fifth child

SCALE = 100                    # lengths are stored as integers in units of 1/SCALE


def to_length(c: int) -> float:
    """Returns: A length stored in hundredths, as an ordinary float."""
    return c / SCALE


# --------------------------------------------------------------------------- #
# B1. Representation and objective
# --------------------------------------------------------------------------- #

class TSPInstance:
    """The problem: city coordinates, distance matrix and objective function.

    A tour is a sequence holding each city index exactly once, with city 0
    first; it is closed implicitly by returning from the last city to city 0.
    """

    def __init__(self, coords: np.ndarray = CITY_COORDS):
        """Build the instance and compute its distance matrix, once.

        Args:
            coords: Array of shape (n, 2) with the (x, y) coordinate of each
                city. Defaults to the 20 cities of the assignment sheet.
        """
        self.coords = np.asarray(coords, dtype=float)
        self.n = len(self.coords)
        self.D = self._distance_matrix()
        # CHOICE: lengths are kept in hundredths, as nested lists of ints.
        # Every distance has two decimals, so integer sums are exact and equal
        # lengths compare equal; scalar look-ups are also fast on lists.
        self.Dc = [[int(round(SCALE * x)) for x in row] for row in self.D.tolist()]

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

    def length_c(self, tour) -> int:
        """Evaluate the objective function on a tour, in hundredths.

        Args:
            tour: Sequence of city indices, each appearing exactly once.

        Returns:
            100 times the closed-tour length: the consecutive edges plus the
            edge that returns from the last city to the first.
        """
        Dc = self.Dc
        prev = tour[-1]
        total = 0
        for c in tour:
            total += Dc[prev][c]
            prev = c
        return total

    def tour_length(self, tour) -> float:
        """Returns: The closed-tour length of `tour` as a float."""
        return to_length(self.length_c(tour))

    def is_feasible(self, tour) -> bool:
        """Test the representation invariant of every tour the GA stores.

        Returns:
            True if `tour` is a permutation of 0, ..., n-1 that starts at city 0.
        """
        return len(tour) == self.n and tour[0] == 0 and sorted(tour) == list(range(self.n))

    def __len__(self) -> int:
        """Returns: The number of cities in the instance."""
        return self.n

    def __repr__(self) -> str:
        """Returns: A short description of the instance."""
        return f"TSPInstance(n={self.n})"


def canonical(tour) -> tuple:
    """A key that is identical for every tour encoding the same undirected cycle.

    Every tour stored by the GA starts at city 0, so rotation is already fixed;
    the key is the lexicographically smaller of the two directions.  Two tours
    have the same key iff they have the same edge set.

    Args:
        tour: A tour with city 0 first.

    Returns:
        A tuple that is equal for two tours iff they have the same edge set.
    """
    t = tuple(tour)
    r = (t[0],) + t[:0:-1]
    return t if t <= r else r


def edge_set(tour) -> set:
    """Returns: The undirected edges of the closed tour, closing edge included,
    each written as (smaller city, larger city)."""
    n = len(tour)
    return {(min(tour[k], tour[(k + 1) % n]), max(tour[k], tour[(k + 1) % n]))
            for k in range(n)}


def edge_distance(s, t) -> float:
    """The edge diversity of two tours, D(s, t) = 1 - |E(s) & E(t)| / n.

    Returns:
        0 for the same cycle, 1 for two tours without a common edge.
    """
    return 1.0 - len(edge_set(s) & edge_set(t)) / len(s)


def population_diversity(tours) -> float:
    """Average edge diversity over all mu (mu - 1) / 2 unordered pairs.

    Duplicates are included as pairs with D = 0.  CHOICE: instead of comparing every
    pair, count for every edge e the number c_e of tours that contain it; then
    the sum over pairs of |E(s) & E(t)| equals the sum over edges of
    c_e (c_e - 1) / 2.  This is exact and costs O(mu n) instead of O(mu^2 n).

    Args:
        tours: The population, at least two tours of the same length n.

    Returns:
        The mean of D(s, t) over all unordered pairs of the population.
    """
    mu, n = len(tours), len(tours[0])
    counts: dict = {}
    for t in tours:
        prev = t[-1]
        for c in t:
            key = (prev, c) if prev < c else (c, prev)
            counts[key] = counts.get(key, 0) + 1
            prev = c
    shared = sum(c * (c - 1) // 2 for c in counts.values())
    return 1.0 - shared / (n * (mu * (mu - 1) // 2))


def unique_cycles(tours) -> int:
    """Returns: How many distinct undirected cycles the population contains."""
    return len({canonical(t) for t in tours})


# --------------------------------------------------------------------------- #
# A1 / B2. Rank-based roulette-wheel selection
# --------------------------------------------------------------------------- #

class RankSelection:
    """Rank-based selection with weights w_r = (mu - r + 1)^p.

    Rank r = 1 is the shortest tour.  CHOICE: the roulette wheel is laid out in
    rank order: rank r owns the interval [W_{r-1} / W, W_r / W), where W_r is
    the cumulative weight of ranks 1, ..., r and W = W_mu.
    """

    def __init__(self, mu: int, p: float = 1):
        """Args:
            mu: Population size (number of ranks).
            p: Selection-pressure exponent; the GA of Part B uses p = 1.
        """
        self.mu, self.p = int(mu), p
        self.weights = [(self.mu - r + 1) ** p for r in range(1, self.mu + 1)]
        self.cumulative = list(accumulate(self.weights))
        self.total = self.cumulative[-1]

    def probabilities(self) -> list:
        """Returns: The selection probability w_r / W of each rank."""
        return [w / self.total for w in self.weights]

    def intervals(self) -> list:
        """Returns: The roulette interval [lo, hi) of each rank."""
        lo = [0] + self.cumulative[:-1]
        return [(a / self.total, b / self.total) for a, b in zip(lo, self.cumulative)]

    def pick(self, u: float) -> int:
        """Map one uniform number to a rank.

        Args:
            u: A number in [0, 1).

        Returns:
            The 0-based rank index r - 1 whose interval contains u, i.e. the
            first rank with u W < W_r.  The weights are integers for p = 1 and
            p = 2, so the comparison is exact.
        """
        return bisect_right(self.cumulative, u * self.total)

    def draw(self, rng: np.random.Generator) -> int:
        """Returns: One rank index drawn with the probabilities of the wheel."""
        return self.pick(rng.random())

    def __repr__(self) -> str:
        """Returns: A short description of the operator."""
        return f"RankSelection(mu={self.mu}, p={self.p})"


# --------------------------------------------------------------------------- #
# A2 / B2. Variation operators
# --------------------------------------------------------------------------- #

def two_positions(rng: np.random.Generator, lo: int, hi: int) -> tuple[int, int]:
    """Draw two distinct positions uniformly from {lo, ..., hi}.

    CHOICE: the first position is uniform on {lo, ..., hi}, the second uniform
    on the remaining hi - lo values.  Every ordered pair of distinct positions
    is then equally likely, and so is every unordered pair.

    Args:
        rng: The run's generator.
        lo: Smallest admissible position.
        hi: Largest admissible position (inclusive).

    Returns:
        Two distinct positions (i, j), in the order they were drawn.
    """
    i = int(rng.integers(lo, hi + 1))
    j = int(rng.integers(lo, hi))
    if j >= i:
        j += 1
    return i, j


def rotate_to_zero(tour) -> list:
    """Returns: The same cycle, in the same direction, starting at city 0."""
    k = tour.index(0)
    return list(tour[k:]) + list(tour[:k])


def order_crossover(p1, p2, a: int, b: int, details: bool = False):
    """Order crossover (OX) with the convention of the assignment sheet.

    1. Copy the segment p1[a..b] (inclusive) to the beginning of the child.
    2. Locate the last copied city in p2.
    3. Scan p2 cyclically, starting right after that city, and append every
       city that is not yet in the child.
    4. Rotate the child so that it begins with city 0, keeping its direction.

    The child is always a permutation: every city is copied or appended once.

    CHOICE: the scan passes city 0 like any other city, and the rotation keeps
    the child's own direction (it is never reversed).

    Args:
        p1: First parent; it donates the segment.
        p2: Second parent; it donates the relative order of the other cities.
        a: First position of the segment.
        b: Last position of the segment (inclusive), a <= b.
        details: If True, also return the intermediate steps (Part A2).

    Returns:
        The rotated child as a list or, if `details` is set, a pair
        (child, info) with the segment, the scan order and the unrotated child.
    """
    n = len(p1)
    segment = list(p1[a:b + 1])
    used = [False] * n
    for c in segment:
        used[c] = True
    k = list(p2).index(segment[-1])
    scan = [p2[(k + 1 + t) % n] for t in range(n)]
    raw = segment + [c for c in scan if not used[c]]
    child = rotate_to_zero(raw)
    if details:
        return child, {"segment": segment, "last": segment[-1], "scan": scan,
                       "appended": raw[len(segment):], "raw": raw}
    return child


def swap_mutation(tour, i: int, j: int) -> list:
    """Swap the cities at positions i and j.

    Args:
        tour: The tour to mutate; it is left unchanged.
        i, j: Two distinct non-zero positions, so city 0 stays first.

    Returns:
        The mutated tour as a new list.
    """
    t = list(tour)
    t[i], t[j] = t[j], t[i]
    return t


# --------------------------------------------------------------------------- #
# Common protocol. Evaluation budget
# --------------------------------------------------------------------------- #

class EvaluationBudget:
    """Counts candidate evaluations and refuses to exceed the budget B.

    Charged: every initial tour, every newly scored child (even a duplicate),
    and every 2-opt candidate examined by the local search.  Not charged:
    re-using a stored length for ranking, survival or plotting.
    CHOICE: the post-run audit and the diagnostics are not charged either,
    because the search never reads them.
    """

    def __init__(self, total: int = BUDGET):
        """Args:
            total: The budget B.
        """
        self.total = int(total)
        self.used = 0

    @property
    def remaining(self) -> int:
        """Returns: The number of evaluations still available."""
        return self.total - self.used

    def charge(self, k: int = 1) -> None:
        """Consume k evaluations.

        Raises:
            RuntimeError: If the charge would exceed the budget.
        """
        if k > self.remaining:
            raise RuntimeError("evaluation budget exceeded")
        self.used += k


# --------------------------------------------------------------------------- #
# B2 / C2. Survivor selection
# --------------------------------------------------------------------------- #
#
# An individual is the pair (length in hundredths, tour as a tuple).  Sorting
# such pairs ranks by increasing length and breaks ties lexicographically by
# the stored permutation; Python's sort is stable, so identical pairs keep
# their input order.  That is exactly the prescribed tie rule.
# CHOICE: the input order of a survival pool is the parents in rank order,
# followed by the children in the order they were generated.

class ElitistSurvival:
    """(mu + lambda) survival: the best mu of parents and children."""

    name = "elitist"

    def select(self, pool, mu: int):
        """Args:
            pool: Parents (in rank order) followed by the children (in the
                order they were generated).
            mu: Number of survivors.

        Returns:
            A pair (survivors, filled): the best mu individuals in rank
            order, and 0 (no slot is ever filled by a duplicate on purpose).
        """
        return sorted(pool)[:mu], 0


class DistinctCycleSurvival:
    """C2: keep the best representative of each distinct undirected cycle.

    The sorted pool is processed from the best individual down; an individual
    is retained only if its cycle has not been retained yet, until mu
    survivors are selected.  If the pool holds fewer than mu distinct cycles,
    the remaining slots are filled with the best unused individuals, even if
    they are duplicates.  No evaluation is spent.
    """

    name = "distinct"

    def select(self, pool, mu: int):
        """Args:
            pool: Parents followed by children, as for `ElitistSurvival`.
            mu: Number of survivors.

        Returns:
            A pair (survivors, filled): the survivors in rank order, and the
            number of slots that had to be filled with duplicates.
        """
        chosen, unused, seen = [], [], set()
        for ind in sorted(pool):
            key = canonical(ind[1])
            if len(chosen) < mu and key not in seen:
                seen.add(key)
                chosen.append(ind)
            else:
                unused.append(ind)
        filled = max(0, mu - len(chosen))
        # CHOICE: the survivors are stored in rank order (fills included).
        return sorted(chosen + unused[:filled]), filled


# --------------------------------------------------------------------------- #
# C3. 2-opt neighbourhood and the memetic local search
# --------------------------------------------------------------------------- #

class TwoOptNeighbourhood:
    """The 2-opt move set of a closed tour (as in Assignment #2).

    A move is a pair of tour positions i < j.  It removes the edges at
    positions i and j, (t_i, t_{i+1}) and (t_j, t_{j+1}), and inserts
    (t_i, t_j) and (t_{i+1}, t_{j+1}) by reversing positions i+1, ..., j.
    Position 0 is never reversed, so city 0 stays first.  The pairs j = i + 1
    and (0, n-1) remove and insert the same two edges and are excluded, which
    leaves n (n - 3) / 2 = 170 valid moves for n = 20.
    """

    def __init__(self, instance: TSPInstance):
        """Args:
            instance: The problem whose distance matrix the moves are scored on.
        """
        self.instance = instance
        n = self.n = instance.n
        # CHOICE: lexicographic order of (i, j); keeping the first candidate of
        # a tie is then the prescribed "smallest (i, j)" tie-break.
        self.moves = [(i, j) for i in range(n) for j in range(i + 2, n)
                      if not (i == 0 and j == n - 1)]

    def __len__(self) -> int:
        """Returns: The number of valid moves, 170 for n = 20."""
        return len(self.moves)

    def delta_c(self, tour, move) -> int:
        """Four-edge cost change of a move, in hundredths.

        Delta = d(t_i,t_j) + d(t_i+1,t_j+1) - d(t_i,t_i+1) - d(t_j,t_j+1)
        """
        i, j = move
        n, Dc = len(tour), self.instance.Dc
        a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
        return Dc[a][c] + Dc[b][d] - Dc[a][b] - Dc[c][d]

    def apply(self, tour, move) -> list:
        """Returns: A new tour with positions i+1, ..., j reversed."""
        i, j = move
        t = list(tour)
        t[i + 1: j + 1] = t[i + 1: j + 1][::-1]
        return t

    def best_improving(self, tour):
        """Scan all moves and return the best strictly improving one.

        Ties go to the lexicographically smallest (i, j): the scan runs in that
        order and a later move replaces the incumbent only if strictly better.

        Returns:
            A pair (move, delta_c); move is None if no move improves.
        """
        n, Dc = len(tour), self.instance.Dc
        best_move, best_delta = None, 0
        for i, j in self.moves:
            a, b, c, d = tour[i], tour[i + 1], tour[j], tour[(j + 1) % n]
            delta = Dc[a][c] + Dc[b][d] - Dc[a][b] - Dc[c][d]
            if delta < best_delta:
                best_move, best_delta = (i, j), delta
        return best_move, best_delta


class PeriodicTwoOpt:
    """C3: one best-improvement 2-opt step on every k-th generated child.

    CHOICE: the children are numbered 1, 2, ... across generations, and a scan
    is a single best-improvement move, not a descent to a local optimum.  A scan
    examines all 170 moves and is charged 170 evaluations whether or not a move
    is accepted.
    Applying the chosen move costs nothing extra: its length follows from the
    stored length and the four-edge Delta.  If fewer than 170 evaluations
    remain, the scan is skipped.
    """

    def __init__(self, instance: TSPInstance, every: int = LS_EVERY):
        """Args:
            instance: The problem.
            every: The period k (k = 5: children 5, 10, 15, ...).
        """
        self.nb = TwoOptNeighbourhood(instance)
        self.every = int(every)
        self.cost = len(self.nb)

    def applies_to(self, child_index: int) -> bool:
        """Returns: True if the child with this 1-based index is due a scan."""
        return child_index % self.every == 0

    def improve(self, tour: list, length_c: int, budget: EvaluationBudget):
        """Charge one scan and execute the best strictly improving move, if any.

        Args:
            tour: The evaluated child.
            length_c: Its stored length in hundredths.
            budget: The run's budget; it must hold at least 170 evaluations.

        Returns:
            A triple (tour, length_c, improved).
        """
        budget.charge(self.cost)
        move, delta = self.nb.best_improving(tour)
        if move is None:
            return tour, length_c, False
        return self.nb.apply(tour, move), length_c + delta, True

    def __repr__(self) -> str:
        """Returns: A short description of the local search."""
        return f"PeriodicTwoOpt(every={self.every}, cost={self.cost})"


# --------------------------------------------------------------------------- #
# Outcome of one run
# --------------------------------------------------------------------------- #

@dataclass
class GAResult:
    """Everything a single GA run produces.  Lengths are floats."""
    best_tour: list
    best_length: float
    initial_best_length: float          # best of the initial population
    n_evaluations: int                  # evaluations charged, initial tours included
    n_generations: int                  # generational loops (survival steps)
    n_offspring: int                    # children generated and evaluated
    n_crossover: int                    # children produced by OX
    n_mutated: int                      # children that were mutated
    n_ls_scans: int                     # 2-opt scans (170 evaluations each)
    n_ls_improved: int                  # scans that executed a move
    ls_gain: float                      # total length removed by local search
    n_filled: int                       # C2: survivor slots filled with duplicates
    n_fill_generations: int             # C2: generations that needed a fill
    final_population: list              # (length, tour) in rank order
    final_diversity: float              # mean pairwise edge diversity
    final_unique: int                   # distinct cycles in the final population
    runtime: float                      # seconds, diagnostics excluded
    n_checks: int = 0                   # stored lengths re-verified by the audit
    history: dict = field(default_factory=dict)     # per-generation arrays
    best_log: list = field(default_factory=list)    # (evaluations, best length)
    params: dict = field(default_factory=dict)

    def best_at(self, checkpoints) -> np.ndarray:
        """Best-so-far length after a given number of evaluations.

        Args:
            checkpoints: Evaluation counts, e.g. 500, 1000, ..., 12000.

        Returns:
            For each checkpoint, the length of the best tour known when that
            many evaluations had been charged (the latest entry of the log).
        """
        evals = [e for e, _ in self.best_log]
        lens = [L for _, L in self.best_log]
        return np.array([lens[bisect_right(evals, c) - 1] for c in checkpoints])


# --------------------------------------------------------------------------- #
# B2 / B3. The genetic algorithm
# --------------------------------------------------------------------------- #

class GeneticAlgorithm:
    """Generational GA with rank selection, OX, swap mutation and pluggable
    survival and local search.

    The object holds configuration only, so the same solver can be run again
    and, with the same seed, returns the same result.
    """

    HISTORY_KEYS = ("generation", "evaluations", "best", "mean", "worst",
                    "unique", "diversity", "best_so_far", "children",
                    "clone_children", "filled")

    def __init__(self, instance: TSPInstance, mu: int = MU_BASELINE,
                 pc: float = PC_BASELINE, pm: float = PM_BASELINE,
                 budget: int = BUDGET, seed: int | None = 0,
                 survival=None, local_search=None, pressure: float = 1,
                 diagnostics: bool = True, audit: bool = False):
        """Configure a solver.

        Args:
            instance: The problem to solve.
            mu: Population size; also the number of children per generation.
            pc: Crossover probability.
            pm: Mutation probability per child.
            budget: Evaluation budget B, initial tours included.
            seed: Seed of the run's generator, the only source of randomness.
            survival: An `ElitistSurvival` (default) or `DistinctCycleSurvival`.
            local_search: None, or a `PeriodicTwoOpt` for the memetic GA.
            pressure: Exponent p of the rank weights; Part B uses p = 1.
            diagnostics: Record the per-generation arrays (best, mean, worst,
                unique cycles, diversity).  CHOICE: their cost is excluded
                from the measured runtime.
            audit: Re-check feasibility and stored lengths of every survivor at
                every generation (B3).  Excluded from the runtime and never
                charged to the budget, since the search does not read it.
        """
        if budget < mu:
            raise ValueError("the budget must cover the initial population")
        self.instance = instance
        self.mu, self.pc, self.pm = int(mu), float(pc), float(pm)
        self.budget = int(budget)
        self.seed = seed
        self.survival = survival or ElitistSurvival()
        self.local_search = local_search
        self.selection = RankSelection(self.mu, pressure)
        self.diagnostics = diagnostics
        self.audit = audit

    @property
    def variant(self) -> str:
        """Returns: "memetic", "distinct" or "plain"."""
        if self.local_search is not None:
            return "memetic"
        return "distinct" if self.survival.name == "distinct" else "plain"

    @property
    def params(self) -> dict:
        """Returns: The configuration of this solver, as a plain dict."""
        return {"mu": self.mu, "pc": self.pc, "pm": self.pm, "budget": self.budget,
                "seed": self.seed, "variant": self.variant,
                "pressure": self.selection.p}

    def initial_tours(self, rng: np.random.Generator) -> list:
        """B1: the baseline tour and mu - 1 random permutations of 1..19.

        CHOICE: the baseline tour is individual 0; the random tours follow in
        the order they are drawn, each one `rng.permutation` of 1, ..., n-1
        preceded by city 0.  Duplicates are not removed.

        Returns:
            mu tours as lists.
        """
        n = self.instance.n
        tours = [list(BASELINE_TOUR)]
        for _ in range(self.mu - 1):
            tours.append([0] + rng.permutation(np.arange(1, n)).tolist())
        return tours

    def make_child(self, ranked, rng: np.random.Generator):
        """Lines 5-7: select two parents, recombine, mutate.

        CHOICE (order of the random draws for one child): u for parent 1,
        u for parent 2, u for crossover, the two cut positions (only if OX is
        applied), u for mutation, the two swap positions (only if mutated).

        Args:
            ranked: The parent population in rank order; it is not modified.
            rng: The run's generator.

        Returns:
            A triple (child, crossed, mutated).
        """
        n = self.instance.n
        p1 = ranked[self.selection.draw(rng)][1]
        p2 = ranked[self.selection.draw(rng)][1]
        crossed = rng.random() < self.pc
        if crossed:
            a, b = sorted(two_positions(rng, 1, n - 1))
            child = order_crossover(p1, p2, a, b)
        else:
            child = list(p1)                       # copy of the first parent
        mutated = rng.random() < self.pm
        if mutated:
            i, j = two_positions(rng, 1, n - 1)
            child[i], child[j] = child[j], child[i]
        return child, crossed, mutated

    def run(self) -> GAResult:
        """Run the GA; a transcription of the frame in the module docstring.

        Returns:
            A `GAResult` with the best-so-far tour, the final population, the
            counters and, if `diagnostics` is set, the per-generation arrays.
        """
        t0 = time.perf_counter()
        t_diag = 0.0
        inst, mu = self.instance, self.mu
        rng = np.random.default_rng(self.seed)
        budget = EvaluationBudget(self.budget)
        ls = self.local_search
        hist = {k: [] for k in self.HISTORY_KEYS}
        n_checks = 0

        # line 1: initial population, one evaluation per tour
        pop = []
        best_c, best_tour, best_log = None, None, []
        for tour in self.initial_tours(rng):
            L = inst.length_c(tour)
            budget.charge(1)
            pop.append((L, tuple(tour)))
            if best_c is None or L < best_c:
                best_c, best_tour = L, tuple(tour)
                best_log.append((budget.used, to_length(L)))
        pop.sort()
        initial_best = pop[0][0]

        def record(generation, children, clones, filled):
            """Store the per-generation diagnostics and, if asked, audit."""
            nonlocal t_diag, n_checks
            t = time.perf_counter()
            if self.audit:
                for L, tour in pop:
                    assert inst.is_feasible(tour), "infeasible tour in the population"
                    assert inst.length_c(tour) == L, "stored length disagrees"
                    n_checks += 1
            if self.diagnostics:
                lens = [L for L, _ in pop]
                tours = [t_ for _, t_ in pop]
                row = {"generation": generation, "evaluations": budget.used,
                       "best": to_length(min(lens)), "mean": to_length(sum(lens) / mu),
                       "worst": to_length(max(lens)), "unique": unique_cycles(tours),
                       "diversity": population_diversity(tours),
                       "best_so_far": to_length(best_c), "children": children,
                       "clone_children": clones, "filled": filled}
                for k in self.HISTORY_KEYS:
                    hist[k].append(row[k])
            t_diag += time.perf_counter() - t

        record(0, 0, 0, 0)

        generation = n_offspring = n_cross = n_mut = 0
        n_scans = n_impr = gain = n_filled = n_fill_gen = 0
        while budget.remaining > 0:                                   # line 2
            generation += 1
            ranked = pop                         # line 3: pop is kept in rank order
            children = []
            clones = 0
            seen = None
            if self.diagnostics:
                t = time.perf_counter()
                seen = {canonical(t_) for _, t_ in ranked}
                t_diag += time.perf_counter() - t
            while len(children) < mu and budget.remaining > 0:        # line 4
                child, crossed, mutated = self.make_child(ranked, rng)  # lines 5-7
                L = inst.length_c(child)                              # line 8
                budget.charge(1)
                n_offspring += 1
                n_cross += crossed
                n_mut += mutated
                # CHOICE: the best-so-far is replaced on a strict improvement
                # only and logged with the evaluation count reached.
                if L < best_c:
                    best_c, best_tour = L, tuple(child)
                    best_log.append((budget.used, to_length(L)))
                if (ls is not None and ls.applies_to(n_offspring)
                        and budget.remaining >= ls.cost):
                    child, L2, improved = ls.improve(child, L, budget)
                    n_scans += 1
                    if improved:
                        n_impr += 1
                        gain += L - L2
                        L = L2
                        if L < best_c:
                            best_c, best_tour = L, tuple(child)
                            best_log.append((budget.used, to_length(L)))
                child = tuple(child)
                children.append((L, child))
                if seen is not None:
                    t = time.perf_counter()
                    key = canonical(child)
                    clones += key in seen
                    seen.add(key)
                    t_diag += time.perf_counter() - t
            # line 9: (mu + lambda) survival on the parents followed by the children
            pop, filled = self.survival.select(ranked + children, mu)
            n_filled += filled
            n_fill_gen += filled > 0
            record(generation, len(children), clones, filled)

        assert budget.used == budget.total == (mu + n_offspring + n_scans * (ls.cost if ls else 0))
        # The best-so-far is tracked separately; elitism keeps it in the population.
        assert best_c == pop[0][0] and inst.length_c(best_tour) == best_c
        assert inst.is_feasible(best_tour)
        for L, tour in pop:
            assert inst.is_feasible(tour) and inst.length_c(tour) == L
        n_checks += len(pop) + 1

        tours = [t_ for _, t_ in pop]
        t = time.perf_counter()
        final_div, final_uni = population_diversity(tours), unique_cycles(tours)
        t_diag += time.perf_counter() - t
        runtime = time.perf_counter() - t0 - t_diag

        history = {k: np.array(v) for k, v in hist.items()} if self.diagnostics else {}
        return GAResult(
            best_tour=list(best_tour), best_length=to_length(best_c),
            initial_best_length=to_length(initial_best),
            n_evaluations=budget.used, n_generations=generation,
            n_offspring=n_offspring, n_crossover=n_cross, n_mutated=n_mut,
            n_ls_scans=n_scans, n_ls_improved=n_impr, ls_gain=to_length(gain),
            n_filled=n_filled, n_fill_generations=n_fill_gen,
            final_population=[(to_length(L), list(t_)) for L, t_ in pop],
            final_diversity=final_div, final_unique=final_uni, runtime=runtime,
            n_checks=n_checks, history=history, best_log=best_log, params=self.params,
        )

    def __repr__(self) -> str:
        """Returns: A short description of the solver's configuration."""
        return (f"GeneticAlgorithm({self.instance!r}, mu={self.mu}, pc={self.pc}, "
                f"pm={self.pm}, budget={self.budget}, seed={self.seed}, "
                f"variant={self.variant})")


# --------------------------------------------------------------------------- #
# Self-check (B1 implementation check: the baseline tour must measure 94.15)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    instance = TSPInstance()
    L0 = instance.tour_length(BASELINE_TOUR)
    print(f"baseline initial tour length = {L0:.2f}  (expected 94.15)")
    assert abs(L0 - 94.15) < 1e-9, "distance / tour-length code does not match the check value"

    res = GeneticAlgorithm(instance, seed=0, audit=True).run()
    print(f"baseline run (mu={MU_BASELINE}, pc={PC_BASELINE}, pm={PM_BASELINE}, "
          f"B={BUDGET}, seed 0): initial best {res.initial_best_length:.2f}, "
          f"final best {res.best_length:.2f} after {res.n_evaluations} evaluations "
          f"and {res.n_generations} generations")
    print(f"final diversity {res.final_diversity:.3f}, unique cycles {res.final_unique}")
    print("best tour:", res.best_tour)
