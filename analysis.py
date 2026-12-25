"""
analysis.py -- core pipeline for the edge-community study on financial markets.

Pipeline (all thresholds fixed a priori; none tuned on a test segment):
  STEP 1  configuration
  STEP 2  load the two price panels  (data/prices.npz, data/crypto_prices.npz)
  STEP 3  views = standardised shocks Z (past-only vol), event matrix B, raw / market-neutral
  STEP 4  similarity measures (train rows only): Pearson, partial corr, co-exceedance Jaccard, rolling corr, eFC
  STEP 5  node communities and edge (link) communities: Leiden / Louvain; eFC (Faskowitz et al.); Ahn link graph
  STEP 6  Hawkes comparator = the directed dual-embedding conditional-kernel model (R3) of the Hawkes paper
  STEP 7  out-of-sample edge-community test: node-additive effects removed, adjusted eta^2, permutation p, beyond-node increment
  STEP 8  walk-forward driver (train expanding, test = next block)
  STEP 9  PRIMARY edge-community method, fixed a priori: eFC + Leiden at gamma = 1

Run:  python analysis.py        # writes results/*.csv
The ablations/robustness live in run_ablation.py; the figures in make_figures.py. Both import from here.
"""
import os, sys, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import igraph as ig
import leidenalg as la
from sklearn.covariance import LedoitWolf
from sklearn.metrics import adjusted_rand_score as ARI

# ----------------------------------------------------------------------------- STEP 1: configuration
FAST = os.environ.get("FAST", "0") == "1"           # FAST=1 -> fewer permutations/restarts/seeds (quick smoke run only)
CFG = dict(
    TAU=2.5,                                  # event threshold in rolling-std units (co-exceedance Jaccard and Hawkes)
    VOL_WIN=60,                               # past-only rolling volatility window (shift(1): shock excluded from its own scale)
    SPLIT=0.70,                               # single split used for the diagnostics section
    NB=5, FOLDS=(2, 3, 4),                    # walk-forward: 5 blocks; train = blocks 1..k, test = block k+1
    GAMMAS=(0.5, 1.0, 2.0),                   # Leiden/Louvain resolution sweep (same for every method)
    NPERM=300 if FAST else 1000,              # permutations for every p-value
    RESTARTS=3 if FAST else 20,               # clustering restarts (best modularity kept)
    LEIDEN_ITER=2 if FAST else -1,            # Leiden iterations per restart (-1 = until convergence)
    LOO_RESTARTS=1 if FAST else 5,
    HAWKES_SEEDS=2 if FAST else 5, HAWKES_DIM=4, HAWKES_WD=1e-3,
    SYNTH_REPS=3 if FAST else 10, SYNTH_PERM=150 if FAST else 500,
    ROLL={"nifty": 250, "crypto": 540},       # rolling-window length (bars)
    SEED=0, RUN_HAWKES=True, RUN_SYNTH=True,
)
SEED = CFG["SEED"]; np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(2)
DATA = "data"; OUT = "results"; os.makedirs(OUT, exist_ok=True)

# Crypto category labels were NOT supplied by the data owner: a coarse CoinGecko-style ASSUMPTION, reported as a secondary
# reference only. The objective reference is the liquidity tier (train-period quote volume).
CRYPTO_GROUPS = {"BTC": "PoW_legacy", "LTC": "PoW_legacy", "ETC": "PoW_legacy", "ETH": "L1", "BNB": "L1", "SOL": "L1",
                 "ADA": "L1", "AVAX": "L1", "DOT": "L1", "TRX": "L1", "ATOM": "L1", "ALGO": "L1", "VET": "L1",
                 "XRP": "Pay_Meme", "DOGE": "Pay_Meme", "SAND": "Metaverse_Game", "MANA": "Metaverse_Game",
                 "CHZ": "Metaverse_Game", "UNI": "DeFi_Infra", "CRV": "DeFi_Infra", "LINK": "DeFi_Infra", "FIL": "DeFi_Infra"}

# ----------------------------------------------------------------------------- STEP 2: data
def find_file(kind):
    name = {"nifty": "prices.npz", "crypto": "crypto_prices.npz"}[kind]
    for r in (DATA, ".", "/content", "/mnt/user-data/attachments"):
        for dp, dirs, fs in os.walk(r):
            if dp.count(os.sep) - r.count(os.sep) >= 3: dirs[:] = []
            for f in fs:
                if f.endswith(name) and ((kind == "crypto") == ("crypto" in f)): return os.path.join(dp, f)
    raise FileNotFoundError(f"{kind}: {name} not found under ./{DATA}/ (run data/download_data.py first)")

def load_panel(kind):
    d = np.load(find_file(kind), allow_pickle=True)
    R = np.asarray(d["returns"], float); labels = [str(x) for x in d["labels"]]
    P = dict(kind=kind, qv=None)
    if kind == "nifty":
        groups = [str(x) for x in d["sectors"]]
    else:                                                       # drop first (NaN) row and coins with < 90% coverage
        qv = np.asarray(d["quote_vol"], float)[1:]; R = R[1:]
        keep = (1.0 - np.isnan(R).mean(0)) >= 0.90
        print("[crypto] dropped (coverage<90%):", [l for l, k in zip(labels, keep) if not k])
        R, qv, labels = R[:, keep], qv[:, keep], [l for l, k in zip(labels, keep) if k]
        groups = [CRYPTO_GROUPS.get(l, "Other") for l in labels]; P["qv"] = qv
    P.update(R=R, labels=labels, groups=groups); return P

# ----------------------------------------------------------------------------- STEP 3: views
def make_view(P, neutral):
    R = P["R"]; X = R - np.nanmean(R, axis=1, keepdims=True) if neutral else R
    df = pd.DataFrame(X); sd = df.rolling(CFG["VOL_WIN"]).std().shift(1)           # shift(1): scale excludes the shock itself
    Z = (df / sd).values[CFG["VOL_WIN"]:]; T, D = Z.shape
    B = (np.abs(Z) > CFG["TAU"]).astype(float); B[np.isnan(Z)] = 0.0
    V = dict(Z=np.nan_to_num(Z), B=B, T=T, D=D, neutral=neutral, kind=P["kind"], labels=P["labels"])
    V["group"] = np.array([sorted(set(P["groups"])).index(g) for g in P["groups"]])
    V["group_name"] = "sector" if P["kind"] == "nifty" else "category (assumed)"
    return V

def refs_for(P, V, Ttr):
    """Node-level reference partitions; the crypto liquidity tier uses TRAIN rows only (no look-ahead)."""
    refs = {V["group_name"]: V["group"]}
    if P["kind"] == "crypto":
        o = CFG["VOL_WIN"]; tm = np.nanmean(P["qv"][o:o + Ttr], 0)
        refs["liquidity tier"] = np.digitize(tm, np.quantile(tm, [1 / 3, 2 / 3]))
    return refs

# ----------------------------------------------------------------------------- STEP 4: similarity measures (train rows only)
def sym_offdiag(W):
    W = np.array(W, float); W = (W + W.T) / 2; np.fill_diagonal(W, 0.0); return np.clip(W, 0, None)
def m_pearson(Z): return sym_offdiag(np.corrcoef(Z.T))
def m_partial(Z):
    P = LedoitWolf().fit(Z).precision_; d = np.sqrt(np.diag(P)); return sym_offdiag(-P / np.outer(d, d))
def m_jaccard(B):
    inter = B.T @ B; c = np.diag(inter); return sym_offdiag(inter / np.maximum(c[:, None] + c[None, :] - inter, 1))
def edge_ts_fc(Z):
    """Faskowitz et al. edge time-series FC: edge co-fluctuation series z_i*z_j, then edge-by-edge cosine."""
    z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1.0); i, j = np.triu_indices(z.shape[1], 1)
    Eb = z[:, i] * z[:, j]; nrm = np.sqrt((Eb ** 2).sum(0)) + 1e-12; return (Eb.T @ Eb) / np.outer(nrm, nrm)

# ----------------------------------------------------------------------------- STEP 5: clustering (node and edge/link)
def graph_W(W):
    D = W.shape[0]; i, j = np.triu_indices(D, 1); w = W[i, j]; k = w > 0
    g = ig.Graph(n=D, edges=list(zip(i[k].tolist(), j[k].tolist()))); g.es["weight"] = w[k].tolist(); return g

def cluster(g, alg, gamma, restarts, seed=0):
    """Best-of-restarts modularity at resolution gamma; alg in {'leiden','louvain'}."""
    if g.ecount() == 0 or not np.nansum(np.asarray(g.es["weight"], float)) > 0:
        return np.arange(g.vcount())                                               # all-zero weights -> singleton partition
    best, bq = None, -1e18
    for r in range(restarts):
        if alg == "leiden":
            # tiny seeded relative jitter breaks exact weight ties (leidenalg can loop on graphs with few distinct weights)
            gj = g.copy(); w0 = np.asarray(g.es["weight"], float)
            gj.es["weight"] = (w0 * (1 + 1e-6 * np.random.default_rng(seed * 1000 + r).standard_normal(len(w0)))).tolist()
            mem = list(la.find_partition(gj, la.RBConfigurationVertexPartition, weights="weight",
                                         resolution_parameter=gamma, n_iterations=CFG["LEIDEN_ITER"], seed=seed * 1000 + r).membership)
        else:
            random.seed(seed * 1000 + r); mem = list(g.community_multilevel(weights="weight", resolution=gamma).membership)
        q = g.modularity(mem, weights="weight", resolution=gamma)
        if q > bq: best, bq = mem, q
    return np.array(best)

def pair_index(D):
    i, j = np.triu_indices(D, 1); idx = -np.ones((D, D), int); idx[i, j] = idx[j, i] = np.arange(len(i)); return i, j, idx

def link_graph(W):
    """Ahn et al. (2010): similarity of two edges sharing a node = Tanimoto of the two other endpoints' weight profiles."""
    D = W.shape[0]; A = W.copy(); np.fill_diagonal(A, W.sum(1) / (D - 1)); G = A @ A.T
    d = np.diag(G); den = d[:, None] + d[None, :] - G; S = np.where(den > 0, G / np.where(den > 0, den, 1.0), 0.0)
    i, j, idx = pair_index(D); src, dst, ww = [], [], []
    for k in range(D):
        o = np.array([x for x in range(D) if x != k]); a, b = np.triu_indices(len(o), 1)
        src.append(idx[o[a], k]); dst.append(idx[o[b], k]); ww.append(S[o[a], o[b]])
    g = ig.Graph(n=len(i), edges=list(zip(np.concatenate(src).tolist(), np.concatenate(dst).tolist())))
    g.es["weight"] = np.concatenate(ww).tolist(); return g

def efc_graph(efc):
    E = efc.shape[0]; M = np.clip(efc, 0, None); a, b = np.triu_indices(E, 1); w = M[a, b]; k = w > 0
    g = ig.Graph(n=E, edges=list(zip(a[k].tolist(), b[k].tolist()))); g.es["weight"] = w[k].tolist(); return g

def m_rolling(Z, win, seed=0, restarts=3):
    """Rolling-window correlation -> Leiden per window -> consensus co-assignment matrix (node-level baseline)."""
    win = min(win, Z.shape[0] // 2); step = max(win // 2, 1); mems = []
    for a in range(0, Z.shape[0] - win + 1, step):
        mems.append(cluster(graph_W(sym_offdiag(np.corrcoef(Z[a:a + win].T))), "leiden", 1.0, restarts, seed))
    co = np.mean([(m[:, None] == m[None, :]) for m in mems], 0).astype(float); np.fill_diagonal(co, 0.0); return co

def pair_labels(g):
    D = len(g); i, j = np.triu_indices(D, 1); lo, hi = np.minimum(g[i], g[j]), np.maximum(g[i], g[j]); return lo * (g.max() + 1) + hi

WMETHODS = ("Pearson", "Partial corr", "Co-exceedance Jaccard", "Rolling-window corr")
def similarity(method, Ztr, Btr, kind):
    return {"Pearson": lambda: m_pearson(Ztr), "Partial corr": lambda: m_partial(Ztr),
            "Co-exceedance Jaccard": lambda: m_jaccard(Btr),
            "Rolling-window corr": lambda: m_rolling(Ztr, CFG["ROLL"][kind])}[method]()

def build_candidates(Ztr, Btr, kind, W_extra=None, gammas=None, restarts=None):
    """All partitions from TRAIN data only.  Returns name -> dict(method, level, alg, gamma, labels)."""
    gammas = CFG["GAMMAS"] if gammas is None else gammas; restarts = CFG["RESTARTS"] if restarts is None else restarts
    Ws = {m: similarity(m, Ztr, Btr, kind) for m in WMETHODS}; Ws.update(W_extra or {}); C = {}
    for nm, W in Ws.items():
        g, lg = graph_W(W), link_graph(W)
        for alg in ("leiden", "louvain"):
            C[f"{nm}|NODE|{alg}"] = dict(method=nm, level="node", alg=alg, gamma=1.0, labels=cluster(g, alg, 1.0, restarts))
            for gm in gammas:
                C[f"{nm}|EDGE g={gm}|{alg}"] = dict(method=nm, level="edge", alg=alg, gamma=gm, labels=cluster(lg, alg, gm, restarts))
    eg = efc_graph(edge_ts_fc(Ztr))
    for alg in ("leiden", "louvain"):
        for gm in gammas:
            C[f"eFC|EDGE g={gm}|{alg}"] = dict(method="eFC", level="edge", alg=alg, gamma=gm,
                                               labels=cluster(eg, alg, gm, 1 if FAST else max(restarts // 2, 1)))
    return C

# ----------------------------------------------------------------------------- STEP 6: Hawkes comparator (R3)
# R3:  lambda_i(t) = mu_i + sum_{t_k<t} alpha[i,m_k] * sum_c pi[i,m_k,c] * beta_c * exp(-beta_c (t - t_k))
#   alpha = softplus(tgt @ src^T + gain)  (directed embeddings);  pi[i,j,:] = softmax(MLP([tgt_i, src_j]))  (conditional kernel)
# Events = bars with |shock| > tau; time = bar index, mark = asset; strictly-earlier events only (same-bar ties never excite).
class Emb(nn.Module):
    def __init__(self, D, dd, mu0):
        super().__init__()
        self.log_mu = nn.Parameter(torch.log(torch.tensor(mu0, dtype=torch.float32)))
        self.src = nn.Parameter(torch.randn(D, dd) * 0.1); self.tgt = nn.Parameter(torch.randn(D, dd) * 0.1)
        self.gain = nn.Parameter(torch.tensor(-3.0))                               # keeps the start sub-critical for sparse events
    def alpha(self): return F.softplus(self.tgt @ self.src.t() + self.gain)
    def mu(self): return torch.exp(self.log_mu)

class ConditionalKernelHawkes(nn.Module):
    def __init__(self, D, betas, dd, mu0, hid=16):
        super().__init__(); self.D, self.dd = D, dd; self.emb = Emb(D, dd, mu0)
        self.betas = torch.tensor(betas, dtype=torch.float32); self.M = len(betas)
        self.hyper = nn.Sequential(nn.Linear(2 * dd, hid), nn.Tanh(), nn.Linear(hid, self.M))
    def pi(self):
        t, s = self.emb.tgt, self.emb.src
        T_ = t.unsqueeze(1).expand(self.D, self.D, self.dd); S_ = s.unsqueeze(0).expand(self.D, self.D, self.dd)
        return torch.softmax(self.hyper(torch.cat([T_, S_], dim=-1)), dim=-1)       # [target i, source j, component c]
    def S(self):                                                                    # row = SOURCE, col = TARGET, zero diagonal
        return (self.emb.alpha().t() * (1 - torch.eye(self.D)))

R3_BANKS = {"fast": (0.35, 1.0), "default": (0.35, 1.0, 3.0, 8.0), "wide": (0.1, 0.35, 1.0, 3.0, 8.0, 15.0)}
R3 = dict(BANK="default", HID=16, LR=0.03, EPOCHS=400, WD=0.0, TUNED=None)

class EvData:
    """Events of one (B, rows) panel in time order with a sparse lagged-pair list (k = receiving event, j = earlier source)."""
    def __init__(self, B, bank):
        rows, cols = np.nonzero(B > 0); self.t = rows.astype(np.float64) + 0.5; self.m = cols.astype(np.int64)
        self.n = len(rows); self.T = B.shape[0]; self.betas = np.asarray(bank, float); L = float(np.ceil(14.0 / self.betas.min()))
        first = np.searchsorted(rows, rows, side="left")                            # first event of the same bar (ties excluded)
        lo = np.searchsorted(self.t, self.t - L, side="left"); cnt = np.maximum(first - lo, 0)
        self.pk = np.repeat(np.arange(self.n), cnt); off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        self.pj = np.repeat(lo, cnt) + off; self.dt = self.t[self.pk] - self.t[self.pj]
        self.E = torch.tensor(np.exp(-np.outer(self.dt, self.betas)), dtype=torch.float32)
        self.pk_t = torch.tensor(self.pk); self.mk = torch.tensor(self.m[self.pk]); self.mj = torch.tensor(self.m[self.pj])
        self.m_t = torch.tensor(self.m)
        self.ev_lo = lambda a: int(np.searchsorted(self.t, a, side="left"))
        self.pair_lo = lambda k0: int(np.searchsorted(self.pk, k0, side="left"))

def r3_ll(model, Y, a, b, alpha=None):
    """Exact log-likelihood of events in bars [a,b) given the full past (history before a conditions the intensity)."""
    k0, k1 = Y.ev_lo(a), Y.ev_lo(b); p0, p1 = Y.pair_lo(k0), Y.pair_lo(k1)
    mu = model.emb.mu(); A = model.emb.alpha() if alpha is None else alpha; pi = model.pi(); be = model.betas; M = model.M
    lam = mu[Y.m_t[k0:k1]].clone()
    if p1 > p0:
        c = A[Y.mk[p0:p1], Y.mj[p0:p1]].unsqueeze(1) * pi[Y.mk[p0:p1], Y.mj[p0:p1]] * be.unsqueeze(0)
        lam = lam.index_add(0, Y.pk_t[p0:p1] - k0, (c * Y.E[p0:p1]).sum(1))
    comp = (b - a) * mu.sum(); jj = np.arange(Y.ev_lo(b)); tj = Y.t[jj]; mj = Y.m_t[jj]
    for c_ in range(M):
        g = torch.tensor(np.exp(-Y.betas[c_] * (np.maximum(a, tj) - tj)) - np.exp(-Y.betas[c_] * (b - tj)), dtype=torch.float32)
        G = torch.zeros(model.D).index_add(0, mj, g); comp = comp + ((A * pi[:, :, c_]) * G.unsqueeze(0)).sum()
    return torch.log(lam.clamp(min=1e-12)).sum() - comp

def ll_range(m, Y, r, a, b, S=None):
    """Held-out log-likelihood of bars [a,b); S (row=source, col=target, zero diagonal) replaces the cross-asset alpha."""
    with torch.no_grad():
        A = None
        if S is not None: A = S.t() + torch.diag(torch.diagonal(m.emb.alpha()))
        return float(r3_ll(m, Y, a, b, A))

def fit_cm(B, Ttr, seed, dd, wd, lr=None, max_ep=None, every=5, patience=8):
    """B has rows [0,Tend); fit on bars < 0.8*Ttr, early stop on [0.8*Ttr, Ttr); bars >= Ttr are TEST only (never seen)."""
    lr = lr or R3["LR"]; max_ep = max_ep or R3["EPOCHS"]; wd = R3["WD"] if wd is None else wd
    torch.manual_seed(seed); Tfit = int(0.8 * Ttr); mu0 = np.clip(B[:Ttr].mean(0), 1e-4, None) * 1.0
    Y = EvData(B, R3_BANKS[R3["BANK"]]); m = ConditionalKernelHawkes(B.shape[1], R3_BANKS[R3["BANK"]], dd, mu0, R3["HID"])
    nfit = max(Y.ev_lo(Tfit), 1)
    opt = torch.optim.Adam([dict(params=[m.emb.log_mu, m.emb.gain] + list(m.hyper.parameters()), weight_decay=0.0),
                            dict(params=[m.emb.src, m.emb.tgt], weight_decay=wd)], lr=lr)
    best, bll, bad = {k: v.clone() for k, v in m.state_dict().items()}, -1e18, 0
    for ep in range(max_ep):
        opt.zero_grad(); loss = -r3_ll(m, Y, 0, Tfit) / nfit
        if not torch.isfinite(loss): break
        loss.backward(); opt.step()
        if ep % every == every - 1:
            v = ll_range(m, Y, None, Tfit, Ttr)
            if v > bll: bll, best, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= patience: break
    m.load_state_dict(best); return m, Y, None, mu0

_HW_CACHE = {}
def hawkes_W(B, Ttr, seeds=None):
    """Symmetric non-negative D x D edge matrix = mean over seeds of the learned cross-asset excitation (symmetrised)."""
    key = (B.tobytes(), B.shape, Ttr, seeds or CFG["HAWKES_SEEDS"], CFG["HAWKES_DIM"], CFG["HAWKES_WD"],
           R3["BANK"], R3["HID"], R3["LR"], R3["EPOCHS"], R3["WD"])
    if key in _HW_CACHE: return _HW_CACHE[key].copy()
    S = [fit_cm(B, Ttr, s, CFG["HAWKES_DIM"], CFG["HAWKES_WD"])[0].S().detach().numpy() for s in range(seeds or CFG["HAWKES_SEEDS"])]
    _HW_CACHE[key] = sym_offdiag(np.mean(S, 0)); return _HW_CACHE[key].copy()

def hawkes_gain(B, Ttr, seed=0):
    """Test-segment log-likelihood gain per test event over a constant-rate Poisson baseline fitted on train."""
    m, Y, r, mu0 = fit_cm(B, Ttr, seed, CFG["HAWKES_DIM"], CFG["HAWKES_WD"]); T = B.shape[0]; n_te = int(B[Ttr:].sum())
    lp = float((B[Ttr:] * np.log(mu0)[None]).sum() - (T - Ttr) * mu0.sum())
    return (ll_range(m, Y, r, Ttr, T) - lp) / max(n_te, 1), m, Y, r

# ----------------------------------------------------------------------------- STEP 7: out-of-sample edge-community test
def additive_resid(v, ii, jj, D):
    X = np.zeros((len(v), D + 1)); X[:, 0] = 1; X[np.arange(len(v)), 1 + ii] = 1; X[np.arange(len(v)), 1 + jj] = 1
    return v - X @ np.linalg.lstsq(X, v, rcond=None)[0]

def lagged_lift_vec(B, H, ii, jj):
    T, D = B.shape; p = B.mean(0); cnt = np.zeros((D, D)); ex = np.zeros((D, D))
    for h in range(1, H + 1): cnt += B[h:].T @ B[:-h]; ex += np.outer(p, p) * (T - h)
    L = cnt / np.maximum(ex, 1e-12) - 1.0; return ((L + L.T) / 2)[ii, jj]

def targets_from_block(Zte, Bte):
    """Test-block pair values with node-additive effects removed => only genuinely pair-specific structure remains."""
    D = Zte.shape[1]; ii, jj = np.triu_indices(D, 1)
    return {"corr(lag0)": additive_resid(np.nan_to_num(np.corrcoef(Zte.T)[ii, jj]), ii, jj, D),
            "lagged-lift(lag1-3)": additive_resid(lagged_lift_vec(Bte, 3, ii, jj), ii, jj, D)}

def adj_eta2_perm(v, labels, nperm, rng):
    """Adjusted eta^2 (penalises the number of classes) + label-permutation p-value (labels permuted across pairs)."""
    labels = np.asarray(labels); n = len(v); gm = v.mean(); tot = ((v - gm) ** 2).sum()
    def eta(l):
        c = np.bincount(l); sm = np.bincount(l, weights=v); nz = c > 0; k = int(nz.sum())
        if tot <= 0 or k < 2 or k >= n: return 0.0
        e = ((sm[nz] ** 2 / c[nz]).sum() - n * gm ** 2) / tot; return 1 - (1 - e) * (n - 1) / (n - k)
    obs = eta(labels); null = np.array([eta(rng.permutation(labels)) for _ in range(nperm)])
    return float(obs), float((np.sum(null >= obs) + 1) / (nperm + 1))

def onehot(l):
    u, inv = np.unique(l, return_inverse=True); X = np.zeros((len(l), len(u))); X[np.arange(len(l)), inv] = 1; return X

def base_basis(node_pair_lab):
    """Orthonormal basis of [1, one-hot(node-pair classes)] (rank-pruned)."""
    X = np.hstack([np.ones((len(node_pair_lab), 1)), onehot(node_pair_lab)]); U, s, _ = np.linalg.svd(X, full_matrices=False)
    keep = s > 1e-8 * s[0]; return U[:, keep], int(keep.sum())

def inc_adj_r2(y, Qb, rb, edge_lab):
    """Increase in ADJUSTED R^2 when edge-community dummies are added on top of the node-level (pair-class) model."""
    n = len(y); tss = ((y - y.mean()) ** 2).sum(); yb = y - Qb @ (Qb.T @ y); Xe = onehot(edge_lab)[:, 1:]
    if Xe.shape[1] == 0 or tss <= 0: return 0.0
    Xb = Xe - Qb @ (Qb.T @ Xe); coef, _, rk, _ = np.linalg.lstsq(Xb, yb, rcond=None); rss = ((yb - Xb @ coef) ** 2).sum()
    adj = lambda r2, k: 1 - (1 - r2) * (n - 1) / max(n - k, 1)
    return float(adj(1 - rss / tss, rb + rk) - adj(1 - (yb @ yb) / tss, rb))

def inc_test(y, node_pair_lab, edge_lab, nperm, rng):
    Qb, rb = base_basis(node_pair_lab); obs = inc_adj_r2(y, Qb, rb, edge_lab)
    null = np.array([inc_adj_r2(y, Qb, rb, rng.permutation(edge_lab)) for _ in range(nperm)])
    return obs, float((np.sum(null >= obs) + 1) / (nperm + 1))

def eval_fold(C, refs, targets, rng, meta):
    """One row per (target, candidate): adjusted eta^2 and permutation p; node references included as node-level rows."""
    rows = []
    for tn, v in targets.items():
        for nm, lab in refs.items():
            e, p = adj_eta2_perm(v, pair_labels(lab), CFG["NPERM"], rng)
            rows.append(dict(meta, target=tn, candidate=f"REF {nm}", method=f"REF {nm}", level="node", alg="-",
                             gamma=np.nan, k=len(np.unique(lab)), adj_eta2=e, p=p))
        for nm, c in C.items():
            lab = pair_labels(c["labels"]) if c["level"] == "node" else c["labels"]
            e, p = adj_eta2_perm(v, lab, CFG["NPERM"], rng)
            rows.append(dict(meta, target=tn, candidate=nm, method=c["method"], level=c["level"], alg=c["alg"],
                             gamma=c["gamma"], k=len(np.unique(c["labels"])), adj_eta2=e, p=p))
    return rows

# ----------------------------------------------------------------------------- STEP 8: walk-forward driver
INC_METHODS = ("eFC", "Pearson", "Partial corr", "Hawkes R3")      # edge candidates tested for information BEYOND node groups

def run_market(kind, neutral, rng, panels):
    P = panels[kind]; V = make_view(P, neutral); D, T = V["D"], V["T"]; blk = T // CFG["NB"]; rows, inc_rows, store = [], [], {}
    for k in CFG["FOLDS"]:
        t0 = time.time(); Ttr, Tend = blk * k, blk * (k + 1); assert Ttr < Tend <= T
        Ztr, Btr = V["Z"][:Ttr], V["B"][:Ttr]                                             # TRAIN rows only
        Wx = {"Hawkes R3": hawkes_W(V["B"][:Tend], Ttr)} if CFG["RUN_HAWKES"] else {}
        C = build_candidates(Ztr, Btr, kind, Wx); refs = refs_for(P, V, Ttr)
        tg = targets_from_block(V["Z"][Ttr:Tend], V["B"][Ttr:Tend]); meta = dict(market=kind, neutral=neutral, fold=k - 1)
        rows += eval_fold(C, refs, tg, rng, meta); store[k] = dict(C=C, Ttr=Ttr)
        bases = {f"REF {n}": pair_labels(l) for n, l in refs.items()}
        bases["data-driven node (Pearson-Leiden)"] = pair_labels(C["Pearson|NODE|leiden"]["labels"])
        for tn, y in tg.items():
            if not neutral or tn != "corr(lag0)": continue                              # beyond-node test: neutral returns, lag-0 target
            for bn, bl in bases.items():
                for nm, c in C.items():
                    if c["level"] == "edge" and c["alg"] == "leiden" and c["method"] in INC_METHODS:
                        o, p = inc_test(y, bl, c["labels"], max(CFG["NPERM"] // 2, 100), rng)
                        inc_rows.append(dict(meta, target=tn, base=bn, candidate=nm, method=c["method"], gamma=c["gamma"], inc_adj_r2=o, p=p))
        print(f"  [{kind}{' neutral' if neutral else ''}] fold {k-1}: train {Ttr} bars, test {blk} bars ({time.time()-t0:.0f}s)", flush=True)
    return V, pd.DataFrame(rows), pd.DataFrame(inc_rows), store

def summarise(df, key="candidate"):
    d = df.copy(); d["sig"] = d["p"] < 0.05
    return d.groupby(["market", "neutral", "target", key, "method", "level", "alg"], sort=False).agg(
        folds_sig=("sig", "sum"), n_folds=("sig", "size"), mean_adj_eta2=("adj_eta2", "mean")).reset_index()

# ----------------------------------------------------------------------------- STEP 9: PRIMARY method (fixed a priori)
# Fixed a priori to the established edge-centric method (eFC + Leiden, gamma=1). A "pick the highest OOS eta^2 edge partition"
# rule instead selects link-community partitions with K ~ 60 classes for only 231-1128 edges (many singletons); that
# fragmentation can mimic pair-specific persistence, so it is reported only as a sensitivity, not as the primary method.
PRIMARY = "eFC|EDGE g=1.0|leiden"

def run_core():
    """Load both panels, run the walk-forward on raw + market-neutral views, write the result tables. Returns (PANELS, RES)."""
    panels = {k: load_panel(k) for k in ("nifty", "crypto")}
    for k, P in panels.items():
        print(f"[{k}] bars={P['R'].shape[0]} assets={P['R'].shape[1]} groups={dict(pd.Series(P['groups']).value_counts())}")
    rng = np.random.default_rng(2026); RES = {}
    for kind in ("nifty", "crypto"):                                     # Nifty first (development), crypto second (transfer)
        for neutral in (True, False):
            print(f"=== walk-forward: {kind} | {'market-neutral' if neutral else 'raw'} ===", flush=True)
            RES[(kind, neutral)] = run_market(kind, neutral, rng, panels)
    WF = pd.concat([RES[k][1] for k in RES]); INC = pd.concat([RES[k][2] for k in RES])
    WF.to_csv(f"{OUT}/walkforward_all.csv", index=False); INC.to_csv(f"{OUT}/beyond_node_all.csv", index=False)
    SUM = summarise(WF); SUM.to_csv(f"{OUT}/walkforward_summary.csv", index=False)
    kmean = WF[WF.candidate == PRIMARY].groupby(["market", "neutral"]).k.mean()
    print("\nPRIMARY edge-community method (fixed a priori):", PRIMARY)
    print("mean edge-community count K:", ", ".join(f"{m}{'-neutral' if n else '-raw'}={v:.1f}" for (m, n), v in kmean.items()))
    prim = SUM[(SUM.candidate == PRIMARY) & (SUM.target == "corr(lag0)")]
    print("\nPRIMARY persistence (folds significant of n, mean adjusted eta^2):")
    print(prim[["market", "neutral", "folds_sig", "n_folds", "mean_adj_eta2"]].round(4).to_string(index=False))
    return panels, RES

if __name__ == "__main__":
    run_core()
