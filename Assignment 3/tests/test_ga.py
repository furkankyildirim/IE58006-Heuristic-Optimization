"""B2-B3 and C2-C3: the generational loop, survival, budget and local search.

The central test re-implements the GA independently from the assignment text
-- float lengths rounded to two decimals instead of integer hundredths, an
explicit (length, permutation, input index) sort key instead of a stable sort,
a linear scan of the roulette wheel, an OX written as a plain walk, and a
2-opt scan that re-evaluates every neighbour in full -- and checks that the
solver ends with exactly the same population.
"""

import numpy as np
import pytest

from ga_tsp import (
    BASELINE_TOUR, BUDGET, DistinctCycleSurvival, ElitistSurvival, EvaluationBudget,
    GeneticAlgorithm, PeriodicTwoOpt, TSPInstance, TwoOptNeighbourhood, canonical,
)


def reference_ga(instance, mu, pc, pm, budget, seed, distinct=False, ls_every=None):
    """A deliberately naive GA, written from the assignment text."""
    n = instance.n
    rng = np.random.default_rng(seed)

    def length(t):
        return round(sum(instance.D[t[k], t[(k + 1) % n]] for k in range(n)), 2)

    def key(ind):                           # (length, permutation, input order)
        return ind[0], tuple(ind[1]), ind[2]

    def positions():
        i = int(rng.integers(1, n))
        j = int(rng.integers(1, n - 1))
        return i, (j + 1 if j >= i else j)

    tours = [list(BASELINE_TOUR)] + [[0] + [int(c) for c in rng.permutation(np.arange(1, n))]
                                     for _ in range(mu - 1)]
    pop = sorted(((length(t), t, k) for k, t in enumerate(tours)), key=key)
    used, k_child = mu, 0
    W = mu * (mu + 1) // 2
    pairs = [(i, j) for i in range(n) for j in range(i + 2, n) if not (i == 0 and j == n - 1)]
    while used < budget:
        children = []
        while len(children) < mu and used < budget:
            par = []
            for _ in range(2):
                u, acc = rng.random(), 0
                for r in range(mu):
                    acc += mu - r
                    if u * W < acc:
                        par.append(pop[r][1])
                        break
            if rng.random() < pc:
                a, b = sorted(positions())
                seg = par[0][a:b + 1]
                child = list(seg)
                idx = par[1].index(seg[-1])
                for t in range(1, n + 1):
                    c = par[1][(idx + t) % n]
                    if c not in child:
                        child.append(c)
                z = child.index(0)
                child = child[z:] + child[:z]
            else:
                child = list(par[0])
            if rng.random() < pm:
                i, j = positions()
                child[i], child[j] = child[j], child[i]
            L = length(child)
            used += 1
            k_child += 1
            if ls_every and k_child % ls_every == 0 and budget - used >= len(pairs):
                used += len(pairs)
                cands = []
                for i, j in pairs:
                    nt = child[:i + 1] + child[i + 1:j + 1][::-1] + child[j + 1:]
                    if length(nt) < L - 1e-9:
                        cands.append((length(nt), i, j, nt))
                if cands:
                    L, _, _, child = min(cands, key=lambda c: c[:3])
            children.append((L, child))
        pool = [(L, t, k) for k, (L, t) in enumerate([(p[0], p[1]) for p in pop] + children)]
        pool.sort(key=key)
        if not distinct:
            pop = pool[:mu]
        else:
            chosen, rest, seen = [], [], set()
            for ind in pool:
                t = ind[1]
                c = min(tuple(t), tuple([t[0]] + t[:0:-1]))
                if len(chosen) < mu and c not in seen:
                    seen.add(c)
                    chosen.append(ind)
                else:
                    rest.append(ind)
            pop = sorted(chosen + rest[:mu - len(chosen)], key=key)
        pop = [(L, t, k) for k, (L, t, _) in enumerate(pop)]
    return [(L, t) for L, t, _ in pop], used


def final(result):
    return [(round(L, 2), t) for L, t in result.final_population]


@pytest.mark.parametrize("mu,pm,seed", [(10, 0.0, 0), (10, 0.3, 4), (30, 0.1, 0), (60, 0.3, 12)])
def test_plain_ga_matches_an_independent_implementation(instance, mu, pm, seed):
    res = GeneticAlgorithm(instance, mu=mu, pm=pm, seed=seed, budget=3000).run()
    ref, used = reference_ga(instance, mu, 0.9, pm, 3000, seed)
    assert used == res.n_evaluations == 3000
    assert final(res) == ref


@pytest.mark.parametrize("seed", [10, 11])
def test_distinct_ga_matches_an_independent_implementation(instance, seed):
    res = GeneticAlgorithm(instance, mu=20, pm=0.3, seed=seed, budget=3000,
                           survival=DistinctCycleSurvival()).run()
    ref, _ = reference_ga(instance, 20, 0.9, 0.3, 3000, seed, distinct=True)
    assert final(res) == ref


@pytest.mark.parametrize("seed", [10, 15])
def test_memetic_ga_matches_an_independent_implementation(instance, seed):
    res = GeneticAlgorithm(instance, mu=20, pm=0.3, seed=seed, budget=4000,
                           local_search=PeriodicTwoOpt(instance)).run()
    ref, used = reference_ga(instance, 20, 0.9, 0.3, 4000, seed, ls_every=5)
    assert used == res.n_evaluations == 4000
    assert final(res) == ref


# ---- budget ----------------------------------------------------------------- #

@pytest.mark.parametrize("mu,gens", [(10, 1199), (30, 399), (60, 199)])
def test_full_budget_and_generation_counts(instance, mu, gens):
    res = GeneticAlgorithm(instance, mu=mu, seed=0, diagnostics=False).run()
    assert res.n_evaluations == BUDGET and res.n_generations == gens
    assert res.n_offspring == BUDGET - mu


def test_last_partial_batch(instance):
    res = GeneticAlgorithm(instance, mu=30, seed=0, budget=1000).run()
    assert res.n_evaluations == 1000
    assert res.history["children"][-1] == (1000 - 30) % 30 == 10
    assert len(res.final_population) == 30


def test_memetic_budget_accounting(instance):
    res = GeneticAlgorithm(instance, mu=60, pm=0.3, seed=10,
                           local_search=PeriodicTwoOpt(instance)).run()
    assert res.n_evaluations == BUDGET == 60 + res.n_offspring + 170 * res.n_ls_scans
    # every fifth child is scanned while 170 evaluations remain
    assert res.n_ls_scans == min(res.n_offspring // 5, (BUDGET - 60) // 175)


def test_budget_refuses_to_overspend():
    b = EvaluationBudget(5)
    b.charge(5)
    with pytest.raises(RuntimeError):
        b.charge(1)


# ---- survival ----------------------------------------------------------------- #

def test_elitist_survival_breaks_ties_by_permutation():
    pool = [(100, (0, 2, 1)), (90, (0, 3, 1)), (100, (0, 1, 2)), (90, (0, 3, 1))]
    survivors, _ = ElitistSurvival().select(pool, 3)
    assert survivors == [(90, (0, 3, 1)), (90, (0, 3, 1)), (100, (0, 1, 2))]


def test_distinct_survival_keeps_one_per_cycle_and_fills():
    t = (0, 1, 2, 3, 4)
    r = (0, 4, 3, 2, 1)                       # the same cycle, reversed
    u = (0, 2, 1, 3, 4)
    pool = [(10, t), (10, r), (12, u), (12, u), (10, t)]
    survivors, filled = DistinctCycleSurvival().select(pool, 4)
    assert filled == 2
    assert survivors == [(10, t), (10, t), (10, r), (12, u)]
    assert len({canonical(x[1]) for x in survivors}) == 2


# ---- local search -------------------------------------------------------------- #

def test_two_opt_step_takes_the_best_move_with_lexicographic_ties():
    grid = TSPInstance(np.array([(x, y) for y in range(4) for x in range(5)], dtype=float))
    nb = TwoOptNeighbourhood(grid)
    rng = np.random.default_rng(5)
    for _ in range(200):
        tour = [0] + rng.permutation(np.arange(1, 20)).tolist()
        deltas = [(nb.delta_c(tour, m), m) for m in nb.moves]
        best = min(deltas)
        move, dc = nb.best_improving(tour)
        if best[0] < 0:
            assert (dc, move) == best
            assert grid.length_c(nb.apply(tour, move)) == grid.length_c(tour) + dc
        else:
            assert move is None


def test_local_search_charges_the_whole_scan(instance, baseline_tour):
    ls = PeriodicTwoOpt(instance)
    b = EvaluationBudget(1000)
    tour, L, improved = ls.improve(baseline_tour, instance.length_c(baseline_tour), b)
    assert b.used == 170 and improved and L == instance.length_c(tour) < 9415
    assert [ls.applies_to(k) for k in range(1, 11)] == [False] * 4 + [True] + [False] * 4 + [True]


# ---- run-level invariants ---------------------------------------------------------- #

@pytest.mark.parametrize("variant", ["plain", "distinct", "memetic"])
def test_elitism_and_feasibility(instance, variant):
    kw = {"distinct": {"survival": DistinctCycleSurvival()},
          "memetic": {"local_search": PeriodicTwoOpt(instance)}}.get(variant, {})
    res = GeneticAlgorithm(instance, mu=30, pm=0.3, seed=3, audit=True, **kw).run()
    h = res.history
    assert np.all(np.diff(h["best"]) <= 1e-9)                # population best never worsens
    assert np.allclose(h["best"], h["best_so_far"])
    lens = [L for _, L in res.best_log]
    assert all(x > y for x, y in zip(lens, lens[1:]))
    assert res.best_length == res.final_population[0][0]
    assert all(instance.is_feasible(t) for _, t in res.final_population)


def test_same_seed_same_run(instance):
    a = GeneticAlgorithm(instance, seed=7).run()
    b = GeneticAlgorithm(instance, seed=7).run()
    c = GeneticAlgorithm(instance, seed=8).run()
    assert final(a) == final(b) and a.best_log == b.best_log
    assert final(a) != final(c)


def test_initial_population(instance):
    ga = GeneticAlgorithm(instance, mu=30, seed=0)
    tours = ga.initial_tours(np.random.default_rng(0))
    assert len(tours) == 30 and tours[0] == list(BASELINE_TOUR)
    assert all(instance.is_feasible(t) for t in tours)


def test_best_at_reads_the_latest_logged_value(instance):
    res = GeneticAlgorithm(instance, seed=0).run()
    evals = [e for e, _ in res.best_log]
    assert res.best_at([evals[0]])[0] == res.best_log[0][1]
    assert res.best_at([BUDGET])[0] == res.best_length
    assert res.best_at([evals[1] - 1])[0] == res.best_log[0][1]
