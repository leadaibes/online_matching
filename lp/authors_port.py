"""Cross-check only: a literal translation of the authors' own lower-bound notebook
(lower_bound.ipynb in https://github.com/ahqspxy/ranking-numerical, written for Gurobi)
to SciPy/HiGHS.  Same variables, indexing and constraints as the notebook.
Run:  python -m lp.authors_port   (compares it with lp/lower_bound_lp.py)"""
import math, sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def solve_authors(m, n):
    l = []
    def gen(k, cur=[], start=0):
        if k == 0: l.append(cur); return
        for i in range(start, n + 1): gen(k - 1, cur + [i], i)
    gen(m)
    def inverse_vector(beta):
        invb, j = [], 0
        for i in range(n):
            while j < m and beta[j] <= i: j += 1
            invb.append(j)
        return invb
    def order(b, k):
        r = math.comb(m + n - k, m - k) - math.comb(m + n - k - b[k], m - k)
        for i in range(k, m - 1):
            r += math.comb(m + n - i - 1 - b[i], m - 1 - i) - math.comb(m + n - i - 1 - b[i + 1], m - 1 - i)
        return r
    F = lambda y, x: y * (m + 1) + x                  # f[y, x]: y = rank (0..n), x = time (0..m)
    nf = (n + 1) * (m + 1); R = nf
    H = lambda i, o: nf + 1 + i * len(l) + o
    nv = nf + 1 + (m + 1) * len(l)
    rows, cols, vals, rhs = [], [], [], []; r = 0
    def add(d, b):
        nonlocal r
        for c, v in d.items(): rows.append(r); cols.append(c); vals.append(v)
        rhs.append(b); r += 1
    for b in l:
        beta = inverse_vector(b)
        d = {R: 1.0}; const = 0.0
        for i in range(n):
            d[F(i, beta[i])] = d.get(F(i, beta[i]), 0) - (1 - beta[i] / m) / n
            const += beta[i] / m / n
        for i in range(m):
            d[H(i, order(b, i))] = d.get(H(i, order(b, i)), 0) - 1 / m
        add(d, const - 1)                              # R - ... <= const - 1
    for i in range(m):
        for b in l[0:math.comb(m + n - i, m - i)]:
            beta = inverse_vector(b)
            for j in range(b[i], n + 1):
                c = 1 - j / n + b[i] / n
                d = {H(i, order(b, i)): 1.0}
                d[F(j, i)] = d.get(F(j, i), 0) + c
                for k in range(j, n):
                    d[F(k, beta[k])] = d.get(F(k, beta[k]), 0) - 1 / n
                add(d, c + j / n)
    bounds = [(None, None)] * nv; bounds[R] = (0, 1)
    eq_r, eq_c, eq_v, eq_b = [], [], [], []; e = 0
    def addeq(d, b):
        nonlocal e
        for c, v in d.items(): eq_r.append(e); eq_c.append(c); eq_v.append(v)
        eq_b.append(b); e += 1
    for x in range(m + 1):
        addeq({F(n, x): 1.0}, 1.0)
        for y in range(n + 1):
            if F(y, x) != F(min(y + 1, n), x): add({F(y, x): 1.0, F(min(y + 1, n), x): -1.0}, 0.0)
            if F(y, x) != F(y, min(x + 1, m)): add({F(y, min(x + 1, m)): 1.0, F(y, x): -1.0}, 0.0)
    for i in range(n):
        addeq({F(i, m): 1.0}, 0.0)
    A = coo_matrix((vals, (rows, cols)), shape=(r, nv)).tocsr()
    Aeq = coo_matrix((eq_v, (eq_r, eq_c)), shape=(e, nv)).tocsr()
    c = np.zeros(nv); c[R] = -1
    res = linprog(c, A_ub=A, b_ub=rhs, A_eq=Aeq, b_eq=eq_b, bounds=bounds, method="highs")
    return -res.fun

if __name__ == "__main__":
    from lp.lower_bound_lp import solve
    for m, n in [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (2, 6), (3, 6), (4, 7), (7, 7)]:
        a = solve_authors(m, n); b = solve(m, n)[0]
        print(f"m={m} n={n}  authors' LP {a:.6f}   my LP {b:.6f}   diff {abs(a-b):.1e}")
