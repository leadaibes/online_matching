"""Figures and summary tables from results/*.csv (called by run_all.py figures)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

COL = {"greedy": "#7a7a7a", "ranking": "#2b6cb0", "perturbed": "#805ad5", "wranking": "#dd6b20"}
LAB = {"greedy": "Greedy", "ranking": "Ranking", "perturbed": "Perturbed greedy", "wranking": "Weighted Ranking"}
FAMS = [("random", "Random"), ("structured", "Structured"), ("adversarial", "Adversarial"),
        ("skewed", "Skewed weights"), ("uber", "Real-world (Uber)")]
REFS = [(1 - 1 / np.e, "1−1/e"), (0.6862, "0.6862")]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200})


def refs(ax):
    for y, lab in REFS:
        ax.axhline(y, color="#444", lw=0.8, ls="--")
        ax.text(ax.get_xlim()[1], y, " " + lab, va="center", fontsize=7, color="#444")


def fig_quality():
    q = pd.read_csv(os.path.join(RES, "quality.csv"))
    fig, axes = plt.subplots(1, 5, figsize=(11, 2.8), sharey=True)
    for ax, (f, name) in zip(axes, FAMS):
        d = q[q.family == f]
        for alg in COL:
            s = d[d.alg == alg].groupby("n").ratio
            ax.plot(s.mean().index, s.mean().values, "o-", color=COL[alg], label=LAB[alg], ms=3.5)
            ax.fill_between(s.min().index, s.min().values, s.max().values, color=COL[alg], alpha=0.12, lw=0)
        ax.set_xscale("log"); ax.set_title(name); ax.set_xlabel("|L| = |R|")
        ax.set_ylim(0.5, 1.005)
        refs(ax)
    axes[0].set_ylabel("ALG / OPT (random order)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, "fig1_quality.png"))
    plt.close(fig)


def fig_timing():
    t = pd.read_csv(os.path.join(RES, "timing.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.9), sharey=True)
    slopes = []
    for ax, f in zip(axes, ["random", "adversarial", "uber"]):
        d = t[t.family == f]
        for alg in COL:
            s = d[d.alg == alg]
            k, c = np.polyfit(np.log(s.E), np.log(s.seconds), 1)
            slopes.append(dict(family=f, alg=alg, slope=k))
            ax.loglog(s.E, s.seconds, "o-", color=COL[alg], ms=3.5, label=f"{LAB[alg]} (slope {k:.2f})")
        s = d[d.alg == "greedy"]
        k, _ = np.polyfit(np.log(s.E), np.log(s.opt_seconds), 1)
        slopes.append(dict(family=f, alg="opt", slope=k))
        ax.loglog(s.E, s.opt_seconds, "s:", color="#2f855a", ms=3, label=f"OPT solver (slope {k:.2f})")
        ax.set_title(dict(FAMS)[f]); ax.set_xlabel("|E|")
        ax.legend(fontsize=6.5, frameon=False, loc="upper left")
    axes[0].set_ylabel("seconds (median of 5)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_timing.png"))
    plt.close(fig)
    pd.DataFrame(slopes).to_csv(os.path.join(RES, "slopes.csv"), index=False)


def fig_stress():
    s = pd.read_csv(os.path.join(RES, "stress.csv"))
    s = s[s.n == 1000]
    xs = [("random", 0.0), ("eps=0.1", 0.1), ("eps=0.25", 0.25), ("eps=0.5", 0.5),
          ("eps=0.75", 0.75), ("adversarial", 1.0)]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
    for ax, f in zip(axes, ["random", "skewed", "adversarial", "uber"]):
        d = s[s.family == f]
        for alg in COL:
            m = [d[(d.model == mo) & (d.alg == alg)].ratio.mean() for mo, _ in xs]
            lo = [d[(d.model == mo) & (d.alg == alg)].ratio.min() for mo, _ in xs]
            x = [e for _, e in xs]
            ax.plot(x, m, "o-", color=COL[alg], ms=3.5, label=LAB[alg])
            ax.plot(x, lo, ":", color=COL[alg], lw=1)
        ax.set_title(dict(FAMS)[f]); ax.set_xlabel("ε (share of adversarial prefix)")
        ax.set_ylim(0.45, 1.005)
        refs(ax)
    axes[0].set_ylabel("ALG / OPT  (solid mean, dotted min)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, "fig3_stress.png"))
    plt.close(fig)


def fig_density():
    d = pd.read_csv(os.path.join(RES, "density.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), sharey=True)
    for ax, wm in zip(axes, ["equal", "uniform", "pareto"]):
        x = d[(d.weights == wm) & (d.model == "random")]
        for alg in COL:
            m = x[x.alg == alg].groupby("d").ratio.mean()
            ax.plot(m.index, m.values, "o-", color=COL[alg], ms=3.5, label=LAB[alg])
        ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 8, 12, 20]); ax.set_xticklabels([1, 2, 3, 5, 8, 12, 20])
        ax.set_title({"equal": "Equal weights", "uniform": "Weights U[1,100]",
                      "pareto": "Pareto(1.5) weights"}[wm])
        ax.set_xlabel("expected degree d")
    axes[0].set_ylabel("mean ALG / OPT (random order)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, "fig4_density.png"))
    plt.close(fig)


def main():
    for fn in (fig_quality, fig_timing, fig_stress, fig_density):
        try:
            fn(); print("figure", fn.__name__)
        except FileNotFoundError as e:
            print("skip", fn.__name__, e)


if __name__ == "__main__":
    main()
