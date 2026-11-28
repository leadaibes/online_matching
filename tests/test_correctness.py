"""Correctness tests.  Run:  python -m pytest tests/ -q"""
import itertools
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from algorithms.online import greedy, ranking, weighted_ranking, perturbed_greedy
from algorithms.offline_opt import opt, brute_force_opt
from generators.instances import (FAMILIES, arrivals_random, arrivals_fixed,
                                  arrivals_stages, arrivals_eps, triangular_blocks)
from lp.lower_bound_lp import solve

G = np.load(os.path.join(os.path.dirname(__file__), "..", "lp", "g_6x10.npy"))


def tiny_graph(rng, nL, nR, p, weighted=True):
    w = rng.integers(1, 10, nL).astype(float) if weighted else np.ones(nL)
    adj = [sorted(np.flatnonzero(rng.random(nL) < p).tolist()) for _ in range(nR)]
    return nL, w, adj


def check_matching(nL, w, adj, match, total):
    used = [v for v in match if v >= 0]
    assert len(used) == len(set(used)), "offline vertex used twice"
    for u, v in enumerate(match):
        if v >= 0:
            assert v in adj[u], "non-edge used"
    assert abs(total - sum(w[v] for v in used)) < 1e-9


# 1. outputs are valid matchings, and never beat OPT --------------------------------
@pytest.mark.parametrize("seed", range(40))
def test_valid_matchings_and_opt_bound(seed):
    rng = np.random.default_rng(seed)
    nL, w, adj = tiny_graph(rng, int(rng.integers(1, 9)), int(rng.integers(1, 9)), 0.4)
    o = opt(nL, w, adj)
    order, times = arrivals_random(len(adj), rng)
    for tot, match in (greedy(nL, w, adj, order),
                       ranking(nL, w, adj, order, rng),
                       weighted_ranking(nL, w, adj, order, times, G, rng),
                       perturbed_greedy(nL, w, adj, order, rng)):
        check_matching(nL, w, adj, match, tot)
        assert tot <= o + 1e-9


# 2. solver OPT equals brute force on graphs with up to 8 vertices per side ---------
@pytest.mark.parametrize("seed", range(200))
def test_opt_matches_brute_force(seed):
    rng = np.random.default_rng(1000 + seed)
    nL, w, adj = tiny_graph(rng, int(rng.integers(1, 9)), int(rng.integers(1, 9)),
                            float(rng.uniform(0.1, 0.8)), weighted=bool(seed % 2))
    assert abs(opt(nL, w, adj) - brute_force_opt(nL, w, adj)) < 1e-9


# 3. the worked example of Section 3.5 gives exactly the expected values ------------
#    offline vertices A = 0, B = 1 (weight 1); online vertex u1 (index 0) can use A or B,
#    u2 (index 1) only A.
EX = (2, np.ones(2), [[0, 1], [0]])


def test_worked_example():
    nL, w, adj = EX
    assert opt(nL, w, adj) == 2
    # Greedy, u1 first: takes A -> 1
    assert greedy(nL, w, adj, [0, 1])[0] == 1
    # Ranking, u1 first: exact average over the two rank orders -> 1.5
    r = [ranking(nL, w, adj, [0, 1], y=y)[0] for y in ([0.1, 0.9], [0.9, 0.1])]
    assert np.mean(r) == 1.5
    # Greedy, random order: average over both orders -> 1.5
    assert np.mean([greedy(nL, w, adj, o)[0] for o in ([0, 1], [1, 0])]) == 1.5
    # Ranking, random order: all four (rank, order) combinations -> 1.75
    r = [ranking(nL, w, adj, o, y=y)[0] for o in ([0, 1], [1, 0])
         for y in ([0.1, 0.9], [0.9, 0.1])]
    assert np.mean(r) == 1.75
    # weighted Ranking with equal weights does the same four cases
    r = [weighted_ranking(nL, w, adj, o, [0.0, 0.5], G, y=y)[0]
         for o in ([0, 1], [1, 0]) for y in ([0.05, 0.95], [0.95, 0.05])]
    assert np.mean(r) == 1.75


def test_worked_example_weighted():
    # w(A) = 3, w(B) = 1: OPT = 4 (B with u1, A with u2)
    nL, w, adj = 2, np.array([3.0, 1.0]), [[0, 1], [0]]
    assert opt(nL, w, adj) == 4
    assert greedy(nL, w, adj, [0, 1])[0] == 3       # greedy grabs A first


# 4. equal weights: weighted Ranking == unweighted Ranking when ranks fall in
#    different grid cells (f is then strictly increasing in the rank) -------------
@pytest.mark.parametrize("seed", range(30))
def test_equal_weights_reduce_to_ranking(seed):
    rng = np.random.default_rng(5000 + seed)
    nL = int(rng.integers(2, 10))
    nL, w, adj = tiny_graph(rng, nL, int(rng.integers(1, 10)), 0.5, weighted=False)
    n = G.shape[1] - 1
    cells = rng.choice(n, nL, replace=False)           # distinct rank cells
    y = (cells + rng.random(nL)) / n
    order, times = arrivals_random(len(adj), rng)
    a = ranking(nL, w, adj, order, y=y)[1]
    b = weighted_ranking(nL, w, adj, order, times, G, y=y)[1]
    assert a == b


# 5. generators and arrival models ----------------------------------------------------
@pytest.mark.parametrize("fam", list(FAMILIES))
def test_generators(fam):
    rng = np.random.default_rng(7)
    g = FAMILIES[fam](200, rng)
    assert len(g["adj"]) == g["nL"] == len(g["w"])
    assert sorted(g["adv_order"]) == list(range(len(g["adj"])))
    for a in g["adj"]:
        assert all(0 <= v < g["nL"] for v in a)
    for order, times in (arrivals_random(200, rng), arrivals_fixed(g["adv_order"]),
                         arrivals_stages(g["adv_order"], rng),
                         arrivals_eps(g["adv_order"], rng, 0.3)):
        assert sorted(order) == list(range(200))
        assert all(0 <= t < 1 for t in times) and times == sorted(times)


def test_triangular_greedy_half():
    g = triangular_blocks(100)
    assert opt(g["nL"], g["w"], g["adj"]) == 100
    tot, _ = greedy(g["nL"], g["w"], g["adj"], g["adv_order"])
    assert tot == 50


# 6. LP reproduces the values published by Peng & Tang (m = n) ------------------------
@pytest.mark.parametrize("m,val", [(1, 0.5), (2, 0.625), (3, 0.641723), (4, 0.657429)])
def test_lp_matches_paper(m, val):
    assert abs(solve(m, m)[0] - val) < 5e-7


def test_g_is_valid():
    m, n = G.shape[0] - 1, G.shape[1] - 1
    assert np.all(np.diff(G, axis=1) >= -1e-9)     # non-decreasing in rank
    assert np.all(np.diff(G, axis=0) <= 1e-9)      # non-increasing in time
    assert np.allclose(G[:, n], 1) and np.allclose(G[m, :n], 0)


# 7. fast OR-Tools OPT agrees with SciPy's exact assignment solver on larger graphs ---
@pytest.mark.parametrize("fam", list(FAMILIES))
def test_opt_matches_scipy(fam):
    from algorithms.offline_opt import opt_scipy
    rng = np.random.default_rng(11)
    g = FAMILIES[fam](500, rng)
    a, b = opt(g["nL"], g["w"], g["adj"]), opt_scipy(g["nL"], g["w"], g["adj"])
    assert abs(a - b) <= 1e-9 * b


# 8. perturbed greedy: equal weights -> exactly Ranking (1 - e^(y-1) is strictly
#    decreasing in y); worked example with w(A)=3, w(B)=1 at known ranks ----------
@pytest.mark.parametrize("seed", range(30))
def test_perturbed_equal_weights_is_ranking(seed):
    rng = np.random.default_rng(7000 + seed)
    nL, w, adj = tiny_graph(rng, int(rng.integers(2, 10)), int(rng.integers(1, 10)), 0.5, weighted=False)
    y = rng.random(nL)
    order, _ = arrivals_random(len(adj), rng)
    assert ranking(nL, w, adj, order, y=y)[1] == perturbed_greedy(nL, w, adj, order, y=y)[1]


def test_perturbed_example():
    nL, w, adj = 2, np.array([3.0, 1.0]), [[0, 1], [0]]
    # A takes B's place only if 1 - e^(yB-1) > 3 (1 - e^(yA-1)); yA = 0.99, yB = 0.0
    assert perturbed_greedy(nL, w, adj, [0, 1], y=[0.99, 0.0])[0] == 4
    assert perturbed_greedy(nL, w, adj, [0, 1], y=[0.5, 0.0])[0] == 3


# 9. my LP equals a literal translation of the authors' own notebook ------------------
@pytest.mark.parametrize("m,n", [(1, 1), (2, 2), (3, 3), (2, 5), (4, 3)])
def test_lp_matches_authors_code(m, n):
    from lp.authors_port import solve_authors
    assert abs(solve(m, n)[0] - solve_authors(m, n)) < 1e-9
