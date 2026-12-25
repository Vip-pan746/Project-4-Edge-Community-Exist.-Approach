"""
make_figures.py -- journal-style figures from the result tables written by analysis.py / run_ablation.py.

Figures (colour-blind-safe palette), saved to figures/ as PNG + PDF:
  fig1_primary_persistence   PRIMARY eFC edge-community adjusted eta^2 per walk-forward fold (market-neutral)
  fig2_method_comparison     mean adjusted eta^2 by similarity method and level (edge vs node), market-neutral
  fig3_beyond_node           eFC edge-community information BEYOND node-level groups (increment in adjusted R^2)
  fig4_synthetic             synthetic validation: detection rate and ARI vs the planted communities

Run:  python make_figures.py      (after analysis.py; fig3/fig4 also need run_ablation.py)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results"; FIG = "figures"; os.makedirs(FIG, exist_ok=True)
VIB = ["#EE7733", "#0077BB", "#33BBEE", "#EE3377", "#CC3311", "#009988", "#7B3FBF", "#F2C500", "#2E8B57", "#FF66CC"]
PRIMARY = "eFC|EDGE g=1.0|leiden"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110, "savefig.dpi": 300,
                     "font.family": "DejaVu Sans"})

def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    plt.close(fig); print(f"  wrote {FIG}/{name}.png / .pdf")

def _read(name):
    p = f"{OUT}/{name}"
    return pd.read_csv(p) if os.path.exists(p) else None

def fig1_primary_persistence(WF):
    d = WF[(WF.candidate == PRIMARY) & (WF.target == "corr(lag0)") & WF.neutral]
    if not len(d): return
    markets = sorted(d.market.unique()); fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for q, kind in enumerate(markets):
        dd = d[d.market == kind].sort_values("fold")
        ax.plot(dd.fold, dd.adj_eta2, "-o", color=VIB[q], label=kind, lw=1.8, ms=6)
        for f, e, p in zip(dd.fold, dd.adj_eta2, dd.p):
            ax.plot(f, e, "o", ms=9, mfc=VIB[q] if p < 0.05 else "white", mec=VIB[q], mew=1.6)
    ax.axhline(0, color="k", lw=0.6, ls="--"); ax.set_xlabel("walk-forward fold"); ax.set_ylabel("out-of-sample adjusted $\\eta^2$")
    ax.set_title("PRIMARY eFC edge communities: out-of-sample persistence\n(filled = $p<0.05$; market-neutral, lag-0 target)", fontweight="bold")
    ax.set_xticks(sorted(d.fold.unique())); ax.legend(frameon=False, title="market"); fig.tight_layout(); save(fig, "fig1_primary_persistence")

def fig2_method_comparison(WF):
    d = WF[(WF.target == "corr(lag0)") & WF.neutral & (WF.alg == "leiden")].copy()
    if not len(d): return
    d = d[d.level.isin(["edge", "node"])]
    tab = d.groupby(["market", "method", "level"]).adj_eta2.mean().reset_index()
    markets = sorted(tab.market.unique()); fig, axs = plt.subplots(1, len(markets), figsize=(5.2 * len(markets), 4.0), squeeze=False)
    for a_, kind in enumerate(markets):
        t = tab[tab.market == kind].sort_values("adj_eta2"); ax = axs[0, a_]
        cols = [VIB[1] if lv == "edge" else "0.6" for lv in t.level]
        ax.barh([f"{m} ({lv})" for m, lv in zip(t.method, t.level)], t.adj_eta2, color=cols)
        ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("mean out-of-sample adjusted $\\eta^2$"); ax.set_title(kind, fontweight="bold")
    fig.suptitle("Edge (blue) vs node (grey) communities by similarity method (market-neutral, Leiden)", fontweight="bold", y=1.02)
    fig.tight_layout(); save(fig, "fig2_method_comparison")

def fig3_beyond_node(INC):
    d = INC[(INC.method == "eFC") & (INC.gamma == 1.0)] if INC is not None else None
    if d is None or not len(d): return
    tab = d.groupby(["market", "base"]).inc_adj_r2.mean().reset_index()
    markets = sorted(tab.market.unique()); fig, ax = plt.subplots(figsize=(7.2, 3.8)); bases = sorted(tab.base.unique())
    x = np.arange(len(bases)); w = 0.8 / max(len(markets), 1)
    for q, kind in enumerate(markets):
        t = tab[tab.market == kind].set_index("base").reindex(bases)
        ax.bar(x + (q - (len(markets) - 1) / 2) * w, t.inc_adj_r2.values, w, color=VIB[q], label=kind)
    ax.axhline(0, color="k", lw=0.6); ax.set_xticks(x); ax.set_xticklabels(bases, rotation=20, ha="right")
    ax.set_ylabel("increment in adjusted $R^2$"); ax.set_title("eFC edge communities: information BEYOND node-level groups", fontweight="bold")
    ax.legend(frameon=False, title="market"); fig.tight_layout(); save(fig, "fig3_beyond_node")

def fig4_synthetic(SY):
    if SY is None or not len(SY): return
    g = SY.groupby(["loading", "method"]).agg(detect=("detected", "mean"), ARI=("ARI_planted", "mean")).reset_index()
    methods = sorted(g.method.unique()); loads = sorted(g.loading.unique())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8)); x = np.arange(len(loads)); w = 0.8 / max(len(methods), 1)
    for q, me in enumerate(methods):
        t = g[g.method == me].set_index("loading").reindex(loads)
        axs[0].bar(x + (q - (len(methods) - 1) / 2) * w, t.detect.values, w, color=VIB[q], label=me)
        axs[1].bar(x + (q - (len(methods) - 1) / 2) * w, t.ARI.values, w, color=VIB[q], label=me)
    axs[0].axhline(0.05, color="k", ls="--", lw=0.8, label="nominal 0.05"); axs[0].set_ylim(0, 1.05)
    axs[0].set_title("Detection rate (loading 0 = false positives)", fontweight="bold"); axs[0].set_ylabel("fraction with $p<0.05$")
    axs[1].set_title("ARI vs planted edge communities", fontweight="bold"); axs[1].set_ylabel("adjusted Rand index")
    for ax in axs: ax.set_xticks(x); ax.set_xticklabels([f"L={l:g}" for l in loads]); ax.set_xlabel("factor loading")
    axs[0].legend(frameon=False, fontsize=7); fig.tight_layout(); save(fig, "fig4_synthetic")

if __name__ == "__main__":
    WF = _read("walkforward_all.csv")
    if WF is None:
        raise SystemExit("results/walkforward_all.csv not found -- run analysis.py first")
    print("Drawing figures -> figures/")
    fig1_primary_persistence(WF)
    fig2_method_comparison(WF)
    fig3_beyond_node(_read("beyond_node_all.csv"))
    fig4_synthetic(_read("ablation_synthetic.csv"))
    print("Done.")
