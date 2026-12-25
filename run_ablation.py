"""
run_ablation.py -- robustness and ablation battery for the edge-community study.

Checks (all reuse analysis.py so the method is identical to the main run):
  1. Synthetic validation   -- planted overlapping edge communities: false-positive rate (loading 0) and power/ARI (STEP 13)
  2. Temporal placebo null  -- circular-shift each asset independently, re-run the PRIMARY edge-community test: structure must vanish
  3. Algorithm comparison   -- Leiden vs Louvain, and edge (eFC / Ahn-link) vs node partitions, on the walk-forward tables
  4. Hawkes R3 check        -- does the directed Hawkes comparator learn cross-asset structure (test gain over Poisson vs placebo)

Run:  python run_ablation.py      # writes results/ablation_*.csv  (set FAST=1 for a quick smoke run)
"""
import os
import numpy as np
import pandas as pd
import analysis as A
from analysis import (CFG, OUT, load_panel, make_view, refs_for, build_candidates, targets_from_block,
                      adj_eta2_perm, hawkes_gain, cluster, link_graph, efc_graph, edge_ts_fc, m_pearson,
                      additive_resid, ARI, PRIMARY)

# ----------------------------------------------------------------------------- 1. synthetic validation (STEP 13)
def simulate(L, rng, D=48, T=1700):
    """4 latent factors; 12 assets each plus ONE overlap asset per factor, so edge communities are NOT a node partition.
       Student-t factors with AR(1) log-vol; L = factor loading (0 => null, no pair structure)."""
    members = [set(range(12 * c, 12 * c + 12)) for c in range(4)]
    for c, a in enumerate((47, 11, 23, 35)): members[c].add(a)                     # overlap node: asset a also loads on factor c
    X = 0.5 * rng.standard_t(5, (T, 1)) * np.ones((1, D)) + rng.standard_normal((T, D))
    for c in range(4):
        h = np.zeros(T)
        for t in range(1, T): h[t] = 0.97 * h[t - 1] + 0.2 * rng.standard_normal()
        f = rng.standard_t(5, T) * np.exp(0.5 * h)
        for a in members[c]: X[:, a] += L * f
    i, j = np.triu_indices(D, 1); planted = -np.ones(len(i), int)
    for c in range(4):
        for p, (a, b) in enumerate(zip(i, j)):
            if a in members[c] and b in members[c] and planted[p] < 0: planted[p] = c
    return X, planted

def synthetic_validation():
    rows = []; rng = np.random.default_rng(31)
    for L in (0.0, 0.4, 0.7, 1.0):
        for rep in range(CFG["SYNTH_REPS"]):
            X, planted = simulate(L, rng)
            sd = pd.DataFrame(X).rolling(60).std().shift(1); Z = np.nan_to_num((pd.DataFrame(X) / sd).values[60:])
            T = len(Z); Ttr = int(0.6 * T); D = Z.shape[1]; ii, jj = np.triu_indices(D, 1)
            y = additive_resid(np.nan_to_num(np.corrcoef(Z[Ttr:].T)[ii, jj]), ii, jj, D); m = planted >= 0
            for nm, lab in (("Pearson (link)", cluster(link_graph(m_pearson(Z[:Ttr])), "leiden", 1.0, 3)),
                            ("eFC", cluster(efc_graph(edge_ts_fc(Z[:Ttr])), "leiden", 1.0, 2))):
                e, p = adj_eta2_perm(y, lab, CFG["SYNTH_PERM"], rng)
                rows.append(dict(loading=L, rep=rep, method=nm, adj_eta2=e, detected=p < 0.05,
                                 ARI_planted=ARI(planted[m], lab[m]) if L > 0 else np.nan))
    SY = pd.DataFrame(rows); SY.to_csv(f"{OUT}/ablation_synthetic.csv", index=False)
    print("\n[1] Synthetic: detection rate (p<0.05) and ARI vs planted (loading 0 = false-positive rate):")
    print(SY.groupby(["loading", "method"]).agg(detect=("detected", "mean"), ARI=("ARI_planted", "mean")).round(3).to_string())
    return SY

# ----------------------------------------------------------------------------- 2. temporal placebo null
def shift_placebo(Z, rng):
    """Circular-shift every asset's series by an independent random lag: marginals kept, cross-asset timing destroyed."""
    out = np.empty_like(Z)
    for a in range(Z.shape[1]): out[:, a] = np.roll(Z[:, a], int(rng.integers(1, Z.shape[0])))
    return out

def placebo_test(panels):
    rng = np.random.default_rng(7); rows = []
    for kind in ("nifty", "crypto"):
        V = make_view(panels[kind], True); T = V["T"]; blk = T // CFG["NB"]
        for k in CFG["FOLDS"]:
            Ttr, Tend = blk * k, blk * (k + 1)
            lab = cluster(efc_graph(edge_ts_fc(V["Z"][:Ttr])), "leiden", 1.0, max(CFG["RESTARTS"] // 2, 1))
            D = V["D"]; ii, jj = np.triu_indices(D, 1)
            y = additive_resid(np.nan_to_num(np.corrcoef(V["Z"][Ttr:Tend].T)[ii, jj]), ii, jj, D)
            e_real, p_real = adj_eta2_perm(y, lab, CFG["NPERM"], rng)
            Zp = shift_placebo(V["Z"][Ttr:Tend], rng)
            yp = additive_resid(np.nan_to_num(np.corrcoef(Zp.T)[ii, jj]), ii, jj, D)
            e_pl, p_pl = adj_eta2_perm(yp, lab, CFG["NPERM"], rng)
            rows.append(dict(market=kind, fold=k - 1, adj_eta2_real=e_real, p_real=p_real,
                             adj_eta2_placebo=e_pl, p_placebo=p_pl))
    PL = pd.DataFrame(rows); PL.to_csv(f"{OUT}/ablation_placebo.csv", index=False)
    print("\n[2] Temporal placebo (PRIMARY eFC edge partition; real vs circular-shift null, market-neutral):")
    print(PL.round(4).to_string(index=False))
    return PL

# ----------------------------------------------------------------------------- 3. algorithm comparison
def algorithm_comparison():
    f = f"{OUT}/walkforward_all.csv"
    if not os.path.exists(f):
        print("\n[3] algorithm comparison: run analysis.py first (walkforward_all.csv not found) -- skipped"); return None
    WF = pd.read_csv(f); WF["sig"] = WF["p"] < 0.05
    d = WF[(WF.target == "corr(lag0)") & WF.neutral]
    tab = d.groupby(["market", "method", "level", "alg"]).agg(
        folds_sig=("sig", "sum"), n=("sig", "size"), mean_adj_eta2=("adj_eta2", "mean")).reset_index()
    tab.to_csv(f"{OUT}/ablation_algorithms.csv", index=False)
    print("\n[3] Algorithm comparison (market-neutral, lag-0 target; folds significant and mean adjusted eta^2):")
    print(tab.sort_values(["market", "mean_adj_eta2"], ascending=[True, False]).round(4).to_string(index=False))
    return tab

# ----------------------------------------------------------------------------- 4. Hawkes R3 check
def hawkes_check(panels):
    rng = np.random.default_rng(99); rows = []
    for kind in ("nifty", "crypto"):
        V = make_view(panels[kind], True); T = V["T"]; Ttr = int(CFG["SPLIT"] * T)
        g_real, _, _, _ = hawkes_gain(V["B"][:T], Ttr, seed=0)
        Bp = np.zeros_like(V["B"])
        for a in range(V["D"]): Bp[:, a] = np.roll(V["B"][:, a], int(rng.integers(1, T)))
        g_pl, _, _, _ = hawkes_gain(Bp, Ttr, seed=0)
        rows.append(dict(market=kind, test_gain_real=g_real, test_gain_placebo=g_pl))
    HK = pd.DataFrame(rows); HK.to_csv(f"{OUT}/ablation_hawkes.csv", index=False)
    print("\n[4] Hawkes R3 check (held-out test-gain per event over Poisson; real vs circular-shift placebo):")
    print(HK.round(4).to_string(index=False))
    return HK

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    panels = {k: load_panel(k) for k in ("nifty", "crypto")}
    synthetic_validation()
    placebo_test(panels)
    algorithm_comparison()
    if CFG["RUN_HAWKES"]: hawkes_check(panels)
    print("\nAblation battery complete -> results/ablation_*.csv")
