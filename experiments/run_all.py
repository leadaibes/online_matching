"""Run every experiment of the report and write CSVs to results/ and figures to figures/.

    python experiments/run_all.py            # everything (about 10 minutes on 2 cores)
    python experiments/run_all.py quality    # one part: quality | timing | stress
                                             #   | density | search | figures
All randomness comes from numpy.random.default_rng with the seeds listed below.
"""
import csv
import os
import sys
import time
import tracemalloc

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from algorithms.online import greedy, ranking, weighted_ranking, perturbed_greedy
from algorithms.offline_opt import opt
from generators.instances import (FAMILIES, arrivals_random, arrivals_fixed,
                                  arrivals_stages, arrivals_eps)

G = np.load(os.path.join(ROOT, "lp", "g_6x10.npy"))      # certified Gamma = 0.679466
G2 = np.load(os.path.join(ROOT, "lp", "g_2x40.npy"))     # certified 0.663281 (2 stages)
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)

# (graphs, seeds per graph) by size
REPS = {100: (10, 30), 1000: (10, 30), 10000: (5, 10), 100000: (2, 3)}
FAM_ORDER = ["random", "structured", "adversarial", "skewed", "uber"]


def write(name, rows):
    with open(os.path.join(RES, name), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", name, len(rows), "rows", flush=True)


def run_three(g, order, times, rng, Gf=G, prng=None):
    """Greedy, Ranking, weighted Ranking (and perturbed greedy when prng is given;
    it has its own generator so adding it left every other number unchanged)."""
    a = (g["nL"], g["w"], g["adj"])
    out = {}
    out["greedy"] = greedy(*a, order)[0]
    out["ranking"] = ranking(*a, order, rng)[0]
    out["wranking"] = weighted_ranking(*a, order, times, Gf, rng)[0]
    if prng is not None:
        out["perturbed"] = perturbed_greedy(*a, order, prng)[0]
    return out


# ------------------------------------------------------------------- 7.1 quality
def quality():
    rows = []
    for fi, fam in enumerate(FAM_ORDER):
        for n, (ng, ns) in REPS.items():
            for gi in range(ng):
                grng = np.random.default_rng([1, fi, n, gi])
                g = FAMILIES[fam](n, grng)
                o = opt(g["nL"], g["w"], g["adj"])
                E = sum(map(len, g["adj"]))
                for s in range(ns):
                    rng = np.random.default_rng([2, fi, n, gi, s])
                    order, times = arrivals_random(len(g["adj"]), rng)
                    r = run_three(g, order, times, rng,
                                  prng=np.random.default_rng([13, fi, n, gi, s]))
                    for alg, val in r.items():
                        rows.append(dict(family=fam, n=n, graph=gi, seed=s, E=E,
                                         alg=alg, value=val, opt=o, ratio=val / o))
            print("quality", fam, n, flush=True)
    write("quality.csv", rows)


# ------------------------------------------------------------- 7.2 time / memory
def timing(only=None):
    rows = []
    sizes = [1000, 3000, 10000, 30000, 100000]
    algs = {
        "greedy": lambda g, o, t, r: greedy(g["nL"], g["w"], g["adj"], o),
        "ranking": lambda g, o, t, r: ranking(g["nL"], g["w"], g["adj"], o, r),
        "wranking": lambda g, o, t, r: weighted_ranking(g["nL"], g["w"], g["adj"], o, t, G, r),
        "perturbed": lambda g, o, t, r: perturbed_greedy(g["nL"], g["w"], g["adj"], o, r),
    }
    if only:
        algs = {k: v for k, v in algs.items() if k in only}
    for fi, fam in enumerate(["random", "adversarial", "uber"]):
        for n in sizes:
            g = FAMILIES[fam](n, np.random.default_rng([3, fi, n]))
            E = sum(map(len, g["adj"]))
            t0 = time.perf_counter(); opt(g["nL"], g["w"], g["adj"]); topt = time.perf_counter() - t0
            for alg, fn in algs.items():
                ts = []
                for rep in range(5):
                    rng = np.random.default_rng([4, fi, n, rep])
                    order, times = arrivals_random(len(g["adj"]), rng)
                    t0 = time.perf_counter(); fn(g, order, times, rng); ts.append(time.perf_counter() - t0)
                rng = np.random.default_rng([5, fi, n])
                order, times = arrivals_random(len(g["adj"]), rng)
                tracemalloc.start(); fn(g, order, times, rng)
                peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
                rows.append(dict(family=fam, n=n, E=E, alg=alg, seconds=float(np.median(ts)),
                                 peak_bytes=peak, opt_seconds=topt))
            print("timing", fam, n, flush=True)
    if only:                                   # add rows to an existing timing.csv
        import pandas as pd
        old = pd.read_csv(os.path.join(RES, "timing.csv"))
        old = old[~old.alg.isin(only)]
        rows = old.to_dict("records") + rows
    write("timing.csv", rows)


# ---------------------------------------------------------------- 8 stress test
def stress():
    rows = []
    plan = {1000: (10, 30), 10000: (3, 10)}
    for fi, fam in enumerate(["random", "skewed", "adversarial", "uber"]):
        for n, (ng, ns) in plan.items():
            for gi in range(ng):
                g = FAMILIES[fam](n, np.random.default_rng([6, fi, n, gi]))
                o = opt(g["nL"], g["w"], g["adj"])
                nR = len(g["adj"])
                for s in range(ns):
                    rng = np.random.default_rng([7, fi, n, gi, s])
                    models = {"random": arrivals_random(nR, rng),
                              "two-stage": arrivals_stages(g["adv_order"], rng, 2),
                              "adversarial": arrivals_fixed(g["adv_order"])}
                    for eps in (0.1, 0.25, 0.5, 0.75):
                        models[f"eps={eps}"] = arrivals_eps(g["adv_order"], rng, eps)
                    if "real_order" in g:
                        models["chronological"] = arrivals_fixed(g["real_order"])
                    for mi, (mname, (order, times)) in enumerate(models.items()):
                        r = run_three(g, order, times, rng,
                                      prng=np.random.default_rng([14, fi, n, gi, s, mi]))
                        if mname == "two-stage":
                            r["wranking_2x40"] = weighted_ranking(g["nL"], g["w"], g["adj"],
                                                                  order, times, G2, rng)[0]
                        for alg, val in r.items():
                            rows.append(dict(family=fam, n=n, graph=gi, seed=s, model=mname,
                                             alg=alg, ratio=val / o))
            print("stress", fam, n, flush=True)
    write("stress.csv", rows)


# ---------------------------------------------------- 7.3 density / weight sweep
def density():
    rows = []
    n = 1000
    for wi, wmode in enumerate(["equal", "uniform", "pareto"]):
        for d in (1, 2, 3, 5, 8, 12, 20):
            for gi in range(10):
                rng = np.random.default_rng([8, wi, d, gi])
                g = FAMILIES["random"](n, rng, d=d)
                if wmode == "equal":
                    g["w"] = np.ones(n)
                elif wmode == "pareto":
                    g["w"] = 1.0 + rng.pareto(1.5, n) * 10
                o = opt(g["nL"], g["w"], g["adj"])
                for s in range(20):
                    rr = np.random.default_rng([9, wi, d, gi, s])
                    for mname in ("random", "adversarial"):
                        order, times = (arrivals_random(n, rr) if mname == "random"
                                        else arrivals_fixed(g["adv_order"]))
                        r = run_three(g, order, times, rr, prng=np.random.default_rng(
                            [15, wi, d, gi, s, int(mname == "random")]))
                        for alg, val in r.items():
                            rows.append(dict(weights=wmode, d=d, graph=gi, seed=s,
                                             model=mname, alg=alg, ratio=val / o))
        print("density", wmode, flush=True)
    write("density.csv", rows)


# ------------------------------------- 8.x local search for bad small instances
def mc_ratio(nL, w, adj, samples, Gf):
    """Expected ALG/OPT under random order, by common random numbers."""
    o = opt(nL, w, adj)
    if o == 0:
        return 1.0, 1.0, 1.0
    tot = np.zeros(3)
    for y, perm, times in samples:
        order = [u for u in perm if u < len(adj)]
        tt = [t for u, t in zip(perm, times) if u < len(adj)]
        tot[0] += greedy(nL, w, adj, order)[0]
        tot[1] += ranking(nL, w, adj, order, y=y[:nL])[0]
        tot[2] += weighted_ranking(nL, w, adj, order, tt, Gf, y=y[:nL])[0]
    return tuple(tot / len(samples) / o)


def search():
    """Hill-climb over small graphs (|L| = |R| = 6, integer weights 1..10) to
    minimise weighted Ranking's expected ratio under random order.  Each candidate
    is scored on 2,000 common samples; the final graphs are re-scored on 100,000
    fresh samples.  Also scores Karp-Vazirani-Vazirani triangles of size B."""
    rows = []
    K = 6
    def make_samples(rng, S):
        out = []
        for _ in range(S):
            perm = rng.permutation(K).tolist()
            out.append((rng.random(K), perm, np.sort(rng.random(K)).tolist()))
        return out
    for restart in range(12):
        rng = np.random.default_rng([10, restart])
        samples = make_samples(rng, 2000)
        A = rng.random((K, K)) < 0.4
        w = rng.integers(1, 11, K).astype(float)
        def score(A, w):
            adj = [np.flatnonzero(A[u]).tolist() for u in range(K)]
            return mc_ratio(K, w, adj, samples, G)[2]
        cur = score(A, w)
        for it in range(400):
            A2, w2 = A.copy(), w.copy()
            if rng.random() < 0.7:
                i, j = rng.integers(K, size=2); A2[i, j] = not A2[i, j]
            else:
                w2[rng.integers(K)] = rng.integers(1, 11)
            s = score(A2, w2)
            if s <= cur:
                A, w, cur = A2, w2, s
        adj = [np.flatnonzero(A[u]).tolist() for u in range(K)]
        final = mc_ratio(K, w, adj, make_samples(np.random.default_rng([11, restart]), 100000), G)
        rows.append(dict(kind="local-search", id=restart, edges=int(A.sum()),
                         weights=" ".join(str(int(x)) for x in w),
                         adj=";".join(",".join(map(str, a)) for a in adj),
                         greedy=final[0], ranking=final[1], wranking=final[2]))
        print("search", restart, final, flush=True)
    for B in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
        from generators.instances import triangular_blocks
        g = triangular_blocks(B, block=B)
        rng = np.random.default_rng([12, B])
        S = 20000
        tot = np.zeros(3)
        for _ in range(S):
            order, times = arrivals_random(B, rng)
            r = run_three(g, order, times, rng)
            tot += [r["greedy"], r["ranking"], r["wranking"]]
        rr = tot / S / B
        rows.append(dict(kind="triangle", id=B, edges=B * (B + 1) // 2, weights="1",
                         adj="", greedy=rr[0], ranking=rr[1], wranking=rr[2]))
        print("triangle", B, rr, flush=True)
    write("search.csv", rows)


PARTS = dict(quality=quality, timing=timing, timing_perturbed=lambda: timing(["perturbed"]), stress=stress, density=density, search=search)

if __name__ == "__main__":
    which = sys.argv[1:] or list(PARTS) + ["figures"]
    for p in which:
        if p == "figures":
            import make_figures
            make_figures.main()
        else:
            t0 = time.perf_counter()
            PARTS[p]()
            print(f"[{p}] {time.perf_counter() - t0:.0f}s", flush=True)
