"""Offline optimum (evaluation only; never called by the online algorithms).

Vertex-weighted maximum matching as a min-cost flow, solved with Google OR-Tools'
SimpleMinCostFlow (C++, cost-scaling push-relabel):

    source -> online vertex u       capacity 1, cost 0
    online u -> offline vertex v    capacity 1, cost -round(SCALE * w[v])   for (u, v) in E
    offline vertex v -> sink        capacity 1, cost 0
    source -> sink                  capacity |R|, cost 0   (lets online vertices stay unmatched)

with supply |R| at the source.  Costs must be integers, so weights are scaled by
SCALE = 10^6 / max(w) and rounded; the matched weight is then summed with the
exact weights.  Rounding can only change which of several near-optimal matchings
is returned, by at most |R| * 0.5 / SCALE * max(w) in total, i.e. a relative error
below 10^-6 here.  Tests check it against SciPy's exact assignment solver and
against brute force.
"""
import numpy as np
from ortools.graph.python import min_cost_flow
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


def opt(nL, w, adj):
    nR = len(adj)
    w = np.asarray(w, dtype=float)
    if nL == 0 or nR == 0:
        return 0.0
    scale = 1e6 / max(float(w.max()), 1e-12)
    deg = np.fromiter((len(a) for a in adj), dtype=np.int64, count=nR)
    E = int(deg.sum())
    if E == 0:
        return 0.0
    us = np.repeat(np.arange(nR, dtype=np.int64), deg)
    vs = np.concatenate([np.asarray(a, dtype=np.int64) for a in adj if len(a)])
    S, T = nR + nL, nR + nL + 1
    tails = np.concatenate([np.full(nR, S), us, nR + np.arange(nL), [S]])
    heads = np.concatenate([np.arange(nR), nR + vs, np.full(nL, T), [T]])
    caps = np.concatenate([np.ones(nR + E + nL, dtype=np.int64), [nR]])
    costs = np.concatenate([np.zeros(nR, dtype=np.int64),
                            -np.rint(w[vs] * scale).astype(np.int64),
                            np.zeros(nL + 1, dtype=np.int64)])
    f = min_cost_flow.SimpleMinCostFlow()
    arcs = f.add_arcs_with_capacity_and_unit_cost(tails, heads, caps, costs)
    supplies = np.zeros(nR + nL + 2, dtype=np.int64)
    supplies[S], supplies[T] = nR, -nR
    f.set_nodes_supplies(np.arange(nR + nL + 2), supplies)
    status = f.solve()
    if status != f.OPTIMAL:
        raise RuntimeError(f"min cost flow status {status}")
    flow = f.flows(arcs[nR:nR + E])
    return float(w[vs[flow > 0]].sum())


def opt_scipy(nL, w, adj):
    """Exact alternative: rectangular assignment with one dummy offline vertex per online vertex
    (SciPy LAPJVsp).  Exact in floating point but slow beyond ~10^4 vertices."""
    nR = len(adj)
    w = np.asarray(w, dtype=float)
    C = float(w.max()) + 1.0 if nL else 1.0
    indptr, indices, data = [0], [], []
    for u, a in enumerate(adj):
        indices += list(a) + [nL + u]
        data += list(C - w[list(a)]) + [C]
        indptr.append(len(indices))
    M = csr_matrix((data, indices, indptr), shape=(nR, nL + nR))
    _, cols = min_weight_full_bipartite_matching(M)
    return float(w[cols[cols < nL]].sum())


def brute_force_opt(nL, w, adj):
    """Exhaustive search over all matchings (tests only; tiny graphs)."""
    best = 0.0
    nR = len(adj)

    def rec(u, used, val):
        nonlocal best
        if u == nR:
            best = max(best, val)
            return
        rec(u + 1, used, val)
        for v in adj[u]:
            if not used & (1 << v):
                rec(u + 1, used | (1 << v), val + w[v])

    rec(0, 0, 0.0)
    return best
