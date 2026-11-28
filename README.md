# Online vertex-weighted bipartite matching: an empirical study of Ranking

CMPS641 course project (Track B), Lea Deaibes. Paper studied: B. Peng and Z. G. Tang,
*Revisiting Ranking for Online Bipartite Matching with Random Arrivals: the Primal-Dual
Analysis*, ACM EC 2025.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests/ -q              # 324 correctness tests, about 5 s
python experiments/run_all.py           # every experiment + figures, about 10 min
```

Run one part with `python experiments/run_all.py <part>`, where `<part>` is
`quality`, `timing`, `timing_perturbed`, `stress`, `density`, `search` or `figures`.

## Layout

| Path | Contents |
|---|---|
| `algorithms/online.py` | Greedy, Ranking, perturbed greedy (Aggarwal et al. 2011), weighted Ranking (grid f) |
| `algorithms/offline_opt.py` | Offline optimum, the solver-library baseline: OR-Tools min-cost flow (main), SciPy assignment and brute force (checks) |
| `lp/lower_bound_lp.py` | Peng–Tang discretized lower-bound LP, solved with SciPy/HiGHS |
| `lp/authors_port.py` | Cross-check: the authors' own lower-bound notebook (github.com/ahqspxy/ranking-numerical, Gurobi) translated to HiGHS; gives identical values |
| `lp/g_6x10.npy`, `lp/g_2x40.npy` | The f grids used in the experiments (certified 0.679466 and 0.663281) |
| `generators/instances.py` | Instance families and arrival models |
| `experiments/run_all.py`, `make_figures.py` | Experiments → `results/*.csv`, `figures/*.png` |
| `tests/test_correctness.py` | Correctness tests |
| `data/uber-apr14.csv` | NYC Uber pickups, April 2014 (see below) |

To regenerate the f grids: `python -m lp.lower_bound_lp 6 10` (about 3 min) and
`python -m lp.lower_bound_lp 2 40` (a few seconds).

## Seeds, times and outputs

All randomness uses `numpy.random.default_rng` with a seed list that encodes the
experiment, family, size, graph and repetition (for example `[1, family, n, graph]`
for graph generation in `quality`); see each function in `run_all.py`.

| Part | Seeds | Time (2-core Xeon 2.1 GHz) | Output |
|---|---|---|---|
| quality | `[1,…]` graphs, `[2,…]` runs | 150 s | `results/quality.csv`, `figures/fig1_quality.png` |
| timing | `[3,…]`–`[5,…]` | 60 s | `results/timing.csv`, `results/slopes.csv`, `figures/fig2_timing.png` |
| stress | `[6,…]`, `[7,…]` | 70 s | `results/stress.csv`, `figures/fig3_stress.png` |
| density | `[8,…]`, `[9,…]` | 25 s | `results/density.csv`, `figures/fig4_density.png` |
| search | `[10,…]`–`[12,…]` | 250 s | `results/search.csv` |

## Data

`data/uber-apr14.csv`: Uber pickups in New York City, April 2014 (564,516 rows:
time, latitude, longitude, base). Public records obtained from the NYC Taxi & Limousine
Commission under a Freedom of Information Law request and published by FiveThirtyEight at
https://github.com/fivethirtyeight/uber-tlc-foil-response. That repository carries no
licence file; FiveThirtyEight's data collection (github.com/fivethirtyeight/data) is
released under CC BY 4.0.

Perturbed greedy uses its own seeds (`[13,…]`, `[14,…]`, `[15,…]`), so adding it left every other result unchanged.
