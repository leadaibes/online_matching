"""Discretized lower-bound LP of Peng & Tang (EC 2025), Section 3.1.

Built directly from the continuous bound Gamma(f, alpha, beta) of their Lemma 2.2,
with f piecewise constant on an m x n grid:  f(x, y) = g(floor(m x), floor(n y)),
g non-increasing in the time index i, non-decreasing in the rank index j,
g(i, n) = 1 and g(m, j) = 0 for j < n.

beta is a monotone grid path b_0 <= ... <= b_{m-1} (b_m = n); alpha may be any grid
path with a_i >= b_i, and the minimisation over alpha separates per stage i, which
is what the auxiliary variable h(i, b) captures.

    maximise  Gamma
    s.t. for every b:
       Gamma <= (1/n) sum_j (1 - b^-_j/m) g(b^-_j, j) - (1/m) sum_i b_i/n + (1/m) sum_i h(i,b)
    for every b, i, and j >= b_i:
       h(i,b) <= j/n + (1 - j/n + b_i/n)(1 - g(i,j)) + (1/n) sum_{k >= j} g(b^-_k, k)

Solved with SciPy's HiGHS interface.  Usage:  python -m lp.lower_bound_lp 4 4
"""
import itertools
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def monotone_paths(m, n):
    """All non-decreasing vectors (b_0..b_{m-1}) with entries in {0..n}."""
    return itertools.combinations_with_replacement(range(n + 1), m)


def solve(m, n, verbose=False):
    nb_g = m * n                         # free g(i, j), i < m, j < n
    paths = list(monotone_paths(m, n))
    P = len(paths)
    # variable layout: [Gamma, g(0..m-1, 0..n-1), h(p, i)]
    def gi(i, j):
        return 1 + i * n + j
    def hi(p, i):
        return 1 + nb_g + p * m + i
    nvar = 1 + nb_g + P * m

    rows, cols, vals, rhs = [], [], [], []
    r = 0

    def add(coef, b):
        nonlocal r
        for c, v in coef.items():
            rows.append(r); cols.append(c); vals.append(v)
        rhs.append(b)
        r += 1

    for p, b in enumerate(paths):
        bfull = list(b) + [n]
        # b^-_j = min{i : b_i > j}
        binv = [next(i for i in range(m + 1) if bfull[i] > j) for j in range(n)]
        # g(b^-_k, k) as (coef dict, constant)
        def gterm(k):
            i = binv[k]
            if i == m:
                return None, 0.0          # g(m, k) = 0 for k < n
            return gi(i, k), None
        # main constraint:  Gamma - (1/n) sum (1-binv/m) g - (1/m) sum h <= -(1/m) sum b_i/n
        coef = {0: 1.0}
        for j in range(n):
            c, _ = gterm(j)
            if c is not None:
                coef[c] = coef.get(c, 0.0) - (1 - binv[j] / m) / n
        for i in range(m):
            coef[hi(p, i)] = coef.get(hi(p, i), 0.0) - 1.0 / m
        add(coef, -sum(b) / (m * n))
        # auxiliary constraints
        for i in range(m):
            for j in range(b[i], n + 1):
                # h <= j/n + (1 - j/n + b_i/n)(1 - g(i,j)) + (1/n) sum_{k>=j} g(binv_k, k)
                A = 1 - j / n + b[i] / n
                coef = {hi(p, i): 1.0}
                const = j / n + A
                if j < n:
                    coef[gi(i, j)] = coef.get(gi(i, j), 0.0) + A
                else:
                    const -= A            # g(i, n) = 1
                for k in range(j, n):
                    c, _ = gterm(k)
                    if c is not None:
                        coef[c] = coef.get(c, 0.0) - 1.0 / n
                add(coef, const)
    # monotonicity of g: g(i,j) <= g(i,j+1);  g(i+1,j) <= g(i,j)
    for i in range(m):
        for j in range(n - 1):
            add({gi(i, j): 1.0, gi(i, j + 1): -1.0}, 0.0)
    for i in range(m - 1):
        for j in range(n):
            add({gi(i + 1, j): 1.0, gi(i, j): -1.0}, 0.0)

    A = coo_matrix((vals, (rows, cols)), shape=(r, nvar)).tocsr()
    c = np.zeros(nvar); c[0] = -1.0
    bounds = [(None, None)] + [(0, 1)] * nb_g + [(None, None)] * (P * m)
    t0 = time.perf_counter()
    res = linprog(c, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method="highs")
    dt = time.perf_counter() - t0
    if res.status != 0:
        raise RuntimeError(res.message)
    G = np.ones((m + 1, n + 1))
    G[:m, :n] = res.x[1:1 + nb_g].reshape(m, n)
    G[m, :n] = 0.0
    if verbose:
        print(f"m={m} n={n} paths={P} rows={r} vars={nvar} Gamma={-res.fun:.6f} ({dt:.1f}s)")
    return -res.fun, G, dict(paths=P, rows=r, vars=nvar, seconds=dt)


if __name__ == "__main__":
    m, n = int(sys.argv[1]), int(sys.argv[2])
    gamma, G, info = solve(m, n, verbose=True)
    np.save(f"lp/g_{m}x{n}.npy", G)
    np.set_printoptions(precision=3, suppress=True)
    print(G)
