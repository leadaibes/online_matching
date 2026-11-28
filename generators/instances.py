"""Instance generators.  Each returns dict(nL, w, adj, adv_order, name) where
adv_order is the family's adversarial arrival order (most flexible online vertices first) and,
for the real-world family, real_order is the true chronological order."""
import csv
import os

import numpy as np
from scipy.spatial import cKDTree

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "uber-apr14.csv")


def _flexible_first(adj):
    deg = np.fromiter((len(a) for a in adj), dtype=np.int64, count=len(adj))
    return np.argsort(-deg, kind="stable").tolist()


def random_graph(n, rng, d=5.0):
    """Erdos-Renyi bipartite: each edge w.p. p = d/n; weights U[1, 100]."""
    p = min(1.0, d / n)
    w = rng.uniform(1, 100, n)
    deg = rng.binomial(n, p, n)
    adj = [sorted(rng.choice(n, k, replace=False).tolist()) for k in deg]
    return dict(nL=n, w=w, adj=adj, adv_order=_flexible_first(adj), name="Random")


def skewed_graph(n, rng, d=5.0, alpha=1.5):
    """Same graph model as random, heavy-tailed Pareto(1.5) weights (scaled to >= 1)."""
    g = random_graph(n, rng, d)
    g["w"] = 1.0 + rng.pareto(alpha, n) * 10.0
    g["name"] = "Skewed"
    return g


def zones_graph(n, rng, d=5, zone_size=50, home=0.9, zipf=1.2):
    """Offline vertices in k zones; each online vertex picks a home zone with Zipf-skewed popularity
    (so busy zones are over-subscribed) and draws each of its d neighbours from the
    home zone w.p. 0.9, otherwise from anywhere.  Weights U[1, 100]."""
    k = max(2, n // zone_size)
    zone_of = np.arange(n) % k
    members = [np.flatnonzero(zone_of == z) for z in range(k)]
    pop = 1.0 / np.arange(1, k + 1) ** zipf
    pop /= pop.sum()
    homes = rng.choice(k, n, p=pop)
    w = rng.uniform(1, 100, n)
    adj = []
    for u in range(n):
        s = set()
        for _ in range(d):
            if rng.random() < home:
                s.add(int(rng.choice(members[homes[u]])))
            else:
                s.add(int(rng.integers(n)))
        adj.append(sorted(s))
    return dict(nL=n, w=w, adj=adj, adv_order=_flexible_first(adj), name="Structured")


def triangular_blocks(n, rng=None, block=50):
    """Disjoint copies of the Karp-Vazirani-Vazirani upper-triangular graph.
    In a block of size B, online vertex i can use offline vertices 0..B-1-i (block-local),
    so the perfect matching is i <-> B-1-i, while Greedy with smallest-index ties takes
    offline vertex i and gets only about half.  Unit weights.  Adversarial order: i = 0,1,...
    in every block (most flexible first)."""
    adj, order_by_i = [], []
    nb = max(1, n // block)
    B = n // nb
    for b in range(nb):
        base = b * B
        for i in range(B):
            adj.append(list(range(base, base + B - i)))
    nn = nb * B
    # adversarial order: all i = 0 first (across blocks), then i = 1, ...
    adv = [b * B + i for i in range(B) for b in range(nb)]
    return dict(nL=nn, w=np.ones(nn), adj=adj, adv_order=adv, name="Adversarial")


_UBER = None


def _load_uber():
    global _UBER
    if _UBER is None:
        lat, lon = [], []
        with open(DATA) as f:
            r = csv.reader(f)
            next(r)
            for row in r:
                lat.append(float(row[1])); lon.append(float(row[2]))
        _UBER = (np.array(lat), np.array(lon))
    return _UBER


def uber_graph(n, rng, radius_km=1.0, k=10, weighted=True):
    """Real-world ride-hailing instance from NYC Uber pickups, April 2014
    (NYC TLC via FiveThirtyEight).  A random contiguous window of 2n consecutive
    pickups (the file is in chronological order within each day) is split: the
    first n pickup locations are the offline vertices (idle cars), the next n are the
    online vertices (ride requests) in their real order.  An online vertex can use its
    k nearest offline vertices within radius_km.  Weights U[1, 100] (semi-synthetic: the data has no fares)."""
    lat, lon = _load_uber()
    N = len(lat)
    start = int(rng.integers(0, N - 2 * n))
    la, lo = lat[start:start + 2 * n], lon[start:start + 2 * n]
    # equirectangular projection to km
    X = np.c_[lo * 111.32 * np.cos(np.radians(40.75)), la * 110.57]
    tree = cKDTree(X[:n])
    dist, idx = tree.query(X[n:], k=min(k, n), distance_upper_bound=radius_km)
    adj = [sorted(int(v) for v, dd in zip(ix, ds) if np.isfinite(dd)) for ix, ds in zip(idx, dist)]
    w = rng.uniform(1, 100, n) if weighted else np.ones(n)
    return dict(nL=n, w=w, adj=adj, adv_order=_flexible_first(adj),
                real_order=list(range(n)), name="Real-world (Uber NYC)")


FAMILIES = {
    "random": random_graph,
    "structured": zones_graph,
    "adversarial": triangular_blocks,
    "skewed": skewed_graph,
    "uber": uber_graph,
}


# ---------------------------------------------------------------- arrival models
def arrivals_random(nR, rng):
    """Uniformly random order; times are the sorted i.i.d. U[0,1) arrival times."""
    return rng.permutation(nR).tolist(), np.sort(rng.random(nR)).tolist()


def arrivals_fixed(order):
    """A fixed (e.g. adversarial or chronological) order, times x = i/|R|."""
    n = len(order)
    return list(order), [i / n for i in range(n)]


def arrivals_stages(adv_order, rng, m=2):
    """Paper's m-stage model: each online vertex independently lands in one of m stages
    uniformly at random; inside a stage the adversarial order is kept.  Times are
    spread evenly inside [s/m, (s+1)/m)."""
    n = len(adv_order)
    st = rng.integers(0, m, n)
    order, times = [], []
    for s in range(m):
        block = [u for u, t in zip(adv_order, st) if t == s]
        L = len(block)
        order += block
        times += [(s + (i / L if L else 0)) / m for i in range(L)]
    return order, times


def arrivals_eps(adv_order, rng, eps):
    """eps-corrupted random order: the eps*|R| most dangerous online vertices (the head of
    the adversarial order) arrive first in adversarial order, the rest follow in
    random order.  eps = 0 is random order, eps = 1 is fully adversarial."""
    n = len(adv_order)
    h = int(round(eps * n))
    head = list(adv_order[:h])
    tail = list(adv_order[h:])
    rng.shuffle(tail)
    order = head + tail
    return order, [i / n for i in range(n)]
