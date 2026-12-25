# Edge communities in financial markets

Code and data release for the study of **edge (link) communities** in financial co-movement networks,
tested out-of-sample and benchmarked against node communities and a directed Hawkes-process comparator,
on Indian equities (Nifty-50) and a cryptocurrency panel.

The central question is whether markets carry structure at the level of **pairs of assets** (edge
communities, in the sense of Faskowitz et al.'s edge-centric functional connectivity and Ahn et al.'s
link communities) that is not reducible to **node-level** groupings such as sectors or liquidity tiers,
and whether that structure **persists out of sample**.

## Repository layout

| file | purpose |
|------|---------|
| `analysis.py` | core pipeline: data → standardised-shock views → similarity measures → node and edge communities → directed Hawkes (R3) comparator → walk-forward out-of-sample test. Writes `results/*.csv`. |
| `run_ablation.py` | robustness battery: synthetic planted-community validation, temporal placebo null, algorithm comparison (Leiden/Louvain, edge vs node), and the Hawkes R3 learning check. |
| `make_figures.py` | journal-style figures from the result tables. |
| `requirements.txt` | Python dependencies. |
| `data/` | `download_data.py` builds the two input panels; `data/README.md` documents their schema. |

## Method (summary)

1. **Views.** Returns are standardised into shocks `z = r / σ̂` with a past-only rolling volatility
   (`shift(1)`, so a shock never enters its own scale); an event is `|z| > τ` (τ = 2.5). Both a raw and a
   market-neutral (cross-sectional-mean-removed) view are analysed.
2. **Similarity (train rows only).** Pearson, Ledoit–Wolf partial correlation, co-exceedance Jaccard,
   rolling-window consensus, and the edge time-series FC of Faskowitz et al.
3. **Communities.** Node communities (Leiden / Louvain over the similarity graph) and **edge communities**
   (eFC cosine graph; Ahn et al. link graph), over a resolution sweep.
4. **Hawkes comparator (R3).** A continuous-time, directed dual-embedding conditional-kernel Hawkes model
   on the event stream; its learned cross-asset excitation is used as one more similarity.
5. **Out-of-sample test.** Expanding walk-forward: the partition is learned on the past only; the target is
   the next block's pair correlation with **node-additive effects removed**; the statistic is an adjusted
   η² with a label-permutation p-value, plus the **increment in adjusted R² beyond** node-level groups.
6. **Primary method, fixed a priori.** eFC + Leiden at resolution γ = 1 (to avoid selection on the test).

## How to run

```bash
pip install -r requirements.txt
python data/download_data.py     # build data/crypto_prices.npz and data/prices.npz (needs network)
python analysis.py               # walk-forward tests        -> results/walkforward_*.csv, beyond_node_all.csv
python run_ablation.py           # robustness battery        -> results/ablation_*.csv
python make_figures.py           # figures                   -> figures/*.png, *.pdf
```

Set `FAST=1` (e.g. `FAST=1 python analysis.py`) for a quick smoke run with fewer permutations, restarts
and seeds; use the default (`FAST=0`) to reproduce the reported numbers. All thresholds are fixed a priori
in `CFG` at the top of `analysis.py`; no threshold is tuned on a test segment, and every community partition
is learned on training rows only.

## Notes

- Crypto category labels are a coarse, assumed grouping reported only as a secondary reference; the objective
  node reference is the train-period liquidity tier.
- Results are reproducible up to small floating-point differences from PyTorch CPU multithreading.
