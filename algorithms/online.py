"""Online algorithms for vertex-weighted bipartite matching: Greedy, Ranking,
weighted Ranking (Peng-Tang) and perturbed greedy (Aggarwal et al. 2011).

Terms follow the paper: L = offline vertices (known in advance, weight w[v]) and
R = online vertices (arrive one by one).  A graph is (nL, w, adj): nL offline
vertices with weights w[v], and adj[u] the offline neighbours N(u) of online vertex u
(sorted by index).  `order` is the arrival sequence of online vertices; `times`
(weighted Ranking only) gives each arrival's time x(u) in [0, 1).
Every function returns (total_weight, match) where match[u] is u's offline vertex or -1.
All four run in O(|L| + |R| + |E|) time: one pass over N(u) per arrival.
"""
import numpy as np


def greedy(nL, w, adj, order):
    """Match each arriving online vertex to its heaviest unmatched neighbour; ties to the smaller index."""
    free = [True] * nL
    match = [-1] * len(adj)
    total = 0.0
    for u in order:
        best, bw = -1, -1.0
        for v in adj[u]:
            if free[v] and w[v] > bw:      # strict '>' keeps the smallest index on ties
                best, bw = v, w[v]
        if best >= 0:
            free[best] = False
            match[u] = best
            total += w[best]
    return total, match


def ranking(nL, w, adj, order, rng=None, y=None):
    """Karp-Vazirani-Vazirani Ranking: free neighbour with the smallest random rank.
    Ignores weights when choosing; total is still reported in weight."""
    if y is None:
        y = rng.random(nL)
    y = y.tolist() if hasattr(y, "tolist") else list(y)
    free = [True] * nL
    match = [-1] * len(adj)
    total = 0.0
    for u in order:
        best, by = -1, 2.0
        for v in adj[u]:
            if free[v] and y[v] < by:
                best, by = v, y[v]
        if best >= 0:
            free[best] = False
            match[u] = best
            total += w[best]
    return total, match


def weighted_ranking(nL, w, adj, order, times, G, rng=None, y=None):
    """Peng-Tang weighted Ranking with grid f(x, y) = G[floor(m x), floor(n y)].
    Online vertex u (arriving at time x) takes the unmatched neighbour maximising
    w[v] * (1 - f(x, y[v])); ties go to the smaller rank y[v]."""
    m, n = G.shape[0] - 1, G.shape[1] - 1
    if y is None:
        y = rng.random(nL)
    y = np.asarray(y)
    J = np.minimum((y * n).astype(int), n - 1)
    wa = np.asarray(w, dtype=float)
    # score[i][v] = w[v] * (1 - G[i, J[v]]) for each time stage i (precomputed, O(m |L|))
    score = [(wa * (1.0 - G[i, J])).tolist() for i in range(m + 1)]
    yl = y.tolist()
    free = [True] * nL
    match = [-1] * len(adj)
    total = 0.0
    for u, x in zip(order, times):
        s = score[min(int(x * m), m)]
        best, bs, by = -1, -1.0, 2.0
        for v in adj[u]:
            if free[v]:
                sv = s[v]
                if sv > bs or (sv == bs and yl[v] < by):
                    best, bs, by = v, sv, yl[v]
        if best >= 0:
            # utility w(1 - f) >= 0 always, so u always takes its best free neighbour
            free[best] = False
            match[u] = best
            total += w[best]
    return total, match


def perturbed_greedy(nL, w, adj, order, rng=None, y=None):
    """Aggarwal, Goel, Karande, Mehta (SODA 2011): each offline vertex draws y ~ U[0,1];
    each online vertex takes the unmatched neighbour maximising w[v] * (1 - e^(y[v] - 1)).
    The best-known algorithm for worst-case order: (1 - 1/e)-competitive.
    It ignores arrival times; ties go to the smaller rank."""
    if y is None:
        y = rng.random(nL)
    y = np.asarray(y, dtype=float)
    score = (np.asarray(w, dtype=float) * (1.0 - np.exp(y - 1.0))).tolist()
    yl = y.tolist()
    free = [True] * nL
    match = [-1] * len(adj)
    total = 0.0
    for u in order:
        best, bs, by = -1, -1.0, 2.0
        for v in adj[u]:
            if free[v]:
                sv = score[v]
                if sv > bs or (sv == bs and yl[v] < by):
                    best, bs, by = v, sv, yl[v]
        if best >= 0:
            free[best] = False
            match[u] = best
            total += w[best]
    return total, match
