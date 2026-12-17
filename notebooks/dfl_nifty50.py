# %% [markdown]
# # Decision-Focused Learning vs Predict-then-Optimize for NIFTY 50 Portfolios
#
# This notebook runs every experiment in the paper. It works on a free Google Colab CPU runtime.
#
# * **Data:** daily adjusted closes of current NIFTY 50 constituents from Yahoo Finance (`yfinance`), 2009 to Nov 2026.
# * **Decision:** a weekly long-only mean-variance portfolio with a 10% position cap and a turnover penalty.
#   It is solved by a differentiable, unrolled projected-gradient layer written in plain PyTorch, so `cvxpylayers` is not needed.
# * **Methods:** 1/N, NIFTY 50 index, minimum variance, classical mean-variance (historical mean),
#   predict-then-optimize (PTO: linear model and MLP trained with MSE), and decision-focused learning
#   (DFL: the same linear model and MLP trained end-to-end on realised net-of-cost utility).
# * **Protocol:** expanding-window walk-forward with annual retraining, testing on 2016 to Nov 2026 (this includes the COVID-2020 crash),
#   20 bps transaction cost on every unit bought or sold, and several seeds.
# * **Extra experiments (Sections 11-13):** validation of the layer against CVXPY, sensitivity to the turnover penalty,
#   and a controlled signal-strength diagnostic that uses an *oracle* feature built from future returns (a diagnostic only,
#   not an investable strategy).

# %%
# !pip install -q yfinance   # uncomment on Colab (torch, sklearn, cvxpy, matplotlib are preinstalled)
import os, time, json, math, warnings
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
torch.set_num_threads(max(1, os.cpu_count() or 1))

CFG = dict(
    start="2009-01-01", end="2026-12-01",
    test_years=list(range(2016, 2027)),   # walk-forward test years
    cost_bps=20.0,                         # proportional cost per unit traded (charged on buys and on sells)
    gammas=[1.0, 2.5, 5.0, 10.0],          # risk-aversion levels studied (weekly units)
    gamma=5.0,                             # headline level used for the detailed tables and figures
    eta=0.5,                               # turnover (proximity) penalty inside the optimiser
    w_max=0.10,                            # max weight per stock
    pgd_iters=30,                          # unrolled projected-gradient iterations
    cov_window=252,                        # trading days used for the covariance estimate
    n_seeds=5,                             # use 3 for a quicker Colab run
    n_jobs=-1,                             # parallel workers (joblib); Colab has 2 CPU cores
    epochs_mse=300, epochs_dfl=150, lr_mse=1e-3, lr_dfl=5e-4, patience=30,
    val_weeks=104,                         # last 2 years of each training window are used for early stopping
)
FULL = True   # True reproduces the paper (main study ~1 h on 4 CPU cores; ~2 h on free Colab).
RUN_EXTRA = True   # Sections 11-13 (layer validation, eta sensitivity, signal-strength diagnostic): about 2 h more on 4 cores (about 3 h in total; longer on free Colab).
if not FULL:  # quick run (~10-15 min on Colab): headline gamma only, 3 seeds, no extra experiments
    CFG.update(gammas=[5.0], n_seeds=3); RUN_EXTRA = False
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
print(CFG)

# record exact software versions (also written to outputs/software_versions.txt)
import sys, platform, sklearn, scipy, joblib, matplotlib
_vers = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__,
         "torch": torch.__version__, "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
         "joblib": joblib.__version__, "matplotlib": matplotlib.__version__}
for _m in ["cvxpy", "clarabel", "yfinance"]:
    try: _vers[_m] = __import__(_m).__version__
    except Exception: _vers[_m] = "not installed"
open(f"{OUT}/software_versions.txt", "w").write("\n".join(f"{k}=={v}" for k, v in _vers.items()) + "\n")
print(_vers)

# %% [markdown]
# ## 1. Data
# Current NIFTY 50 members that have prices since 2009 (45 stocks). Survivorship bias is discussed in the paper.

# %%
TICKERS = ("ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL "
           "CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO "
           "HINDUNILVR ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC "
           "POWERGRID RELIANCE SBILIFE SHRIRAMFIN SBIN SUNPHARMA TCS TATACONSUM TMPV TATASTEEL TECHM TITAN TRENT "
           "ULTRACEMCO WIPRO INDIGO MAXHEALTH").split()
CACHE = "prices_raw.csv"
if os.path.exists(CACHE):
    px = pd.read_csv(CACHE, index_col=0, parse_dates=True)
else:
    import yfinance as yf
    px = yf.download([t + ".NS" for t in TICKERS] + ["^NSEI"], start=CFG["start"], end=CFG["end"],
                     auto_adjust=True, progress=False, threads=False)["Close"]
    px.to_csv(CACHE)
px = px.loc[CFG["start"]:CFG["end"]]
index_px = px["^NSEI"].ffill()
stocks = px.drop(columns=["^NSEI"])
first = stocks.apply(lambda s: s.first_valid_index())
universe = sorted(first[first < pd.Timestamp("2009-02-01")].index)
stocks = stocks[universe].ffill()
print(len(universe), "stocks:", ", ".join(u.replace(".NS", "") for u in universe))

# daily & weekly (Friday close) returns
rd = np.log(stocks).diff().iloc[1:]
last_day = stocks.index[-1]
wk_px = stocks.resample("W-FRI").last()
idx_wk = index_px.resample("W-FRI").last()
wk_px, idx_wk = wk_px[wk_px.index <= last_day], idx_wk[idx_wk.index <= last_day]   # keep complete weeks only
rw = wk_px.pct_change().iloc[1:]               # simple weekly returns
idx_rw = idx_wk.pct_change().iloc[1:]
print("weekly obs:", rw.shape, rw.index[0].date(), "->", rw.index[-1].date())

# %% [markdown]
# ## 2. Features, targets and covariance
# Ten features per stock and week, built only from information available at the Friday close:
# returns over 1, 4, 12 and 26 weeks, 12-1 momentum, 4- and 12-week volatility, 52-week beta and distance from the 52-week high
# (all cross-sectionally z-scored), plus the index's 4-week return. The target is next week's simple return.

# %%
def zs(df):
    return df.sub(df.mean(1), axis=0).div(df.std(1) + 1e-12, axis=0)

lw = np.log(wk_px)
lidx = np.log(idx_wk)
f = {
    "r1": lw.diff(1), "r4": lw.diff(4), "r12": lw.diff(12), "r26": lw.diff(26),
    "mom12_1": lw.shift(4) - lw.shift(52),
    "vol4": rd.rolling(20).std().resample("W-FRI").last() * np.sqrt(252),
    "vol12": rd.rolling(60).std().resample("W-FRI").last() * np.sqrt(252),
    "dd52": lw - lw.rolling(52).max(),
}
rwi = idx_wk.pct_change()
f["beta52"] = wk_px.pct_change().rolling(52).cov(rwi).div(rwi.rolling(52).var(), axis=0)
F = {k: zs(v) for k, v in f.items()}
mkt4 = (lidx.diff(4) / 0.05).clip(-5, 5)          # scaled index momentum (same for all stocks)
F["mkt4"] = pd.DataFrame(np.repeat(mkt4.values[:, None], len(universe), 1), index=mkt4.index, columns=universe)
FEATS = list(F)

dates = rw.index
X = np.stack([F[k].reindex(dates).values for k in FEATS], -1)      # (T, N, P)
Y = rw.shift(-1).reindex(dates).values                              # next-week return, (T, N)
valid = ~np.isnan(X).any((1, 2)) & ~np.isnan(Y).any(1)
X, Y, dates = X[valid], Y[valid], dates[valid]
X = np.clip(X, -4, 4)
R_next_idx = idx_rw.shift(-1).reindex(dates).values
print("samples:", X.shape, dates[0].date(), "->", dates[-1].date())

# Ledoit-Wolf shrunk covariance of daily returns over the last year, scaled to weekly
from sklearn.covariance import LedoitWolf
def weekly_cov(t):
    win = rd.loc[:t].iloc[-CFG["cov_window"]:].values
    return LedoitWolf().fit(win).covariance_ * 5.0
t0 = time.time()
S = np.stack([weekly_cov(t) for t in dates])                        # (T, N, N)
L = np.array([np.linalg.eigvalsh(s)[-1] for s in S])
MU_HIST = np.stack([rw.loc[:t].iloc[-52:].mean().values for t in dates])   # trailing 52w mean (classical MV)
print(f"covariances done in {time.time()-t0:.1f}s")
N = len(universe)

# %% [markdown]
# ## 3. Differentiable portfolio layer
# $w^*(\hat\mu)=\arg\max_{w\in\mathcal W}\ \hat\mu^\top w-\tfrac{\gamma}{2}w^\top\Sigma w-\tfrac{\eta}{2}\|w-w_{\text{prev}}\|^2$,
# with $\mathcal W=\{w: \mathbf 1^\top w=1,\ 0\le w\le w_{\max}\}$.
# Solved by unrolled projected gradient ascent. The projection onto the capped simplex is exact (bisection), and its
# threshold is recomputed in closed form on the active set so gradients flow through it.

# %%
def proj_capped_simplex(v, u, iters=30):
    """Euclidean projection of rows of v onto {w: sum w = 1, 0 <= w <= u}. Differentiable a.e."""
    with torch.no_grad():
        lo = (v.min(-1, keepdim=True).values - u)
        hi = v.max(-1, keepdim=True).values
        for _ in range(iters):
            mid = (lo + hi) / 2
            s = (v - mid).clamp(0, u).sum(-1, keepdim=True)
            lo = torch.where(s > 1, mid, lo); hi = torch.where(s > 1, hi, mid)
        tau = (lo + hi) / 2
        free = ((v - tau) > 0) & ((v - tau) < u)
        capped = (v - tau) >= u
    nf = free.sum(-1, keepdim=True).clamp(min=1)
    tau_d = ((v * free).sum(-1, keepdim=True) - (1 - u * capped.sum(-1, keepdim=True))) / nf
    return torch.where(free, v - tau_d, torch.where(capped, torch.full_like(v, u), torch.zeros_like(v)))

def mv_layer(mu, Sig, w_prev, Lmax, gamma=None, eta=None, u=CFG["w_max"], iters=None):
    """mu (B,N), Sig (B,N,N), w_prev (B,N), Lmax (B,) -> optimal weights (B,N)."""
    gamma = CFG["gamma"] if gamma is None else gamma
    eta = CFG["eta"] if eta is None else eta
    iters = CFG["pgd_iters"] if iters is None else iters
    step = (1.0 / (gamma * Lmax + eta)).unsqueeze(-1)
    w = w_prev.clone()
    for _ in range(iters):
        g = mu - gamma * torch.einsum("bij,bj->bi", Sig, w) - eta * (w - w_prev)
        w = proj_capped_simplex(w + step * g, u)
    return w

# sanity check against cvxpy on a few dates
import cvxpy as cp
errs = []
for t in np.random.default_rng(0).choice(len(dates), 5, replace=False):
    mu = MU_HIST[t]; wp = np.ones(N) / N
    w = cp.Variable(N)
    cp.Problem(cp.Maximize(mu @ w - CFG["gamma"] / 2 * cp.quad_form(w, cp.psd_wrap(S[t])) - CFG["eta"] / 2 * cp.sum_squares(w - wp)),
               [cp.sum(w) == 1, w >= 0, w <= CFG["w_max"]]).solve()
    wl = mv_layer(torch.tensor(mu[None]), torch.tensor(S[t][None]), torch.tensor(wp[None]), torch.tensor([L[t]]), iters=300)
    errs.append(np.abs(wl.numpy()[0] - w.value).max())
print("max |w_layer - w_cvxpy| (300 iters):", max(errs))

# %% [markdown]
# ## 4. Models and training
# * **PTO:** minimise MSE between predicted and realised next-week returns.
# * **DFL:** minimise the negative realised mean-variance utility of the optimised portfolio, net of transaction costs:
#   $\mathcal L=-\big(\bar r^{net}-\tfrac{\gamma}{2}\mathrm{Var}(r^{net})\big)$, where $r^{net}_t=w_t^{*\top} r_{t+1}-c\,\|w_t^*-\tilde w_{t-1}\|_1$.
#   The previous holdings $\tilde w_{t-1}$ are the drifted decisions from the previous epoch (detached), so all dates are solved in parallel.
#   DFL is warm-started from the PTO model, which is common practice and stabilises training.

# %%
class Linear(nn.Module):
    def __init__(s, p): super().__init__(); s.l = nn.Linear(p, 1)
    def forward(s, x): return s.l(x).squeeze(-1) * 0.01
class MLP(nn.Module):
    def __init__(s, p, h=32):
        super().__init__(); s.f = nn.Sequential(nn.Linear(p, h), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1))
    def forward(s, x): return s.f(x).squeeze(-1) * 0.01
MODELS = {"Linear": Linear, "MLP": MLP}

tt = lambda a: torch.tensor(a, dtype=torch.float32)
Xt, Yt, St, Lt = tt(X), tt(Y), tt(S), tt(L)
c = CFG["cost_bps"] / 1e4

def drift(w, r):
    """weights after one week of returns r (both (B,N))."""
    g = w * (1 + r); return g / g.sum(-1, keepdim=True)

def utility(net, gamma=None):
    gamma = CFG["gamma"] if gamma is None else gamma
    return net.mean() - gamma / 2 * net.var()

def train(model_name, method, tr, va, seed, init=None, use_cost=True, gamma=None, eta=None, iters=None, Xs=None):
    gamma = CFG["gamma"] if gamma is None else gamma
    Xt = globals()["Xt"] if Xs is None else Xs        # feature tensor (the signal experiment passes its own)
    torch.manual_seed(seed); np.random.seed(seed)
    m = MODELS[model_name](Xt.shape[-1])
    if init is not None: m.load_state_dict(init)
    if method == "PTO":
        opt = torch.optim.Adam(m.parameters(), lr=CFG["lr_mse"], weight_decay=1e-5)
        best, best_state, bad = 1e9, None, 0
        for ep in range(CFG["epochs_mse"]):
            m.train(); opt.zero_grad()
            loss = ((m(Xt[tr]) - Yt[tr]) ** 2).mean(); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad(): v = ((m(Xt[va]) - Yt[va]) ** 2).mean().item()
            if v < best - 1e-9: best, best_state, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad > CFG["patience"]: break
        m.load_state_dict(best_state); return m
    # DFL
    opt = torch.optim.Adam(m.parameters(), lr=CFG["lr_dfl"], weight_decay=1e-5)
    cc = c if use_cost else 0.0
    wprev_tr = torch.full((len(tr), N), 1.0 / N); wprev_va = torch.full((len(va), N), 1.0 / N)
    def run(idx, wprev):
        mu = m(Xt[idx]); w = mv_layer(mu, St[idx], wprev, Lt[idx], gamma=gamma, eta=eta, iters=iters)
        net = (w * Yt[idx]).sum(-1) - cc * (w - wprev).abs().sum(-1)
        return w, net
    best, best_state, bad = -1e9, None, 0
    for ep in range(CFG["epochs_dfl"]):
        m.train(); opt.zero_grad()
        w, net = run(tr, wprev_tr); loss = -utility(net, gamma) * 100; loss.backward(); opt.step()
        with torch.no_grad():
            wd = drift(w.detach(), Yt[tr]); wprev_tr = torch.cat([wprev_tr[:1], wd[:-1]])
            m.eval(); wv, nv = run(va, wprev_va)
            wdv = drift(wv, Yt[va]); wprev_va = torch.cat([wprev_va[:1], wdv[:-1]])
            v = utility(nv, gamma).item()
        if v > best + 1e-9: best, best_state, bad = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad > CFG["patience"]: break
    m.load_state_dict(best_state); return m

# %% [markdown]
# ## 5. Sequential out-of-sample backtest
# Every strategy trades at the Friday close (an optimistic execution assumption: features and trades use the same close)
# and pays `cost_bps` on every unit bought or sold, i.e. $c\,\|w_t-\tilde w_{t-1}\|_1$.
# `turn` stores $\|w_t-\tilde w_{t-1}\|_1$ (buys + sells); reported one-way turnover is half of it.

# %%
@torch.no_grad()
def backtest_mu(mu_all, test_idx, w0=None):
    """run the optimiser sequentially on the test dates with real previous holdings."""
    w_prev = torch.full((1, N), 1.0 / N) if w0 is None else w0
    W, net, gross, turn = [], [], [], []
    for t in test_idx:
        w = mv_layer(tt(mu_all[t][None]), St[t:t + 1], w_prev, Lt[t:t + 1])
        to = (w - w_prev).abs().sum().item()
        g = (w[0] * Yt[t]).sum().item()
        W.append(w[0].numpy()); gross.append(g); net.append(g - c * to); turn.append(to)
        w_prev = drift(w, Yt[t:t + 1])
    return np.array(W), np.array(net), np.array(gross), np.array(turn)

def backtest_weights(Wt, test_idx):
    """fixed-rule weights (e.g. 1/N)"""
    w_prev = np.ones(N) / N; net, gross, turn = [], [], []
    for k, t in enumerate(test_idx):
        w = Wt[k]; to = np.abs(w - w_prev).sum(); g = w @ Y[t]
        gross.append(g); net.append(g - c * to); turn.append(to)
        w_prev = w * (1 + Y[t]); w_prev /= w_prev.sum()
    return np.array(net), np.array(gross), np.array(turn)

year = np.array([d.year for d in dates])
test_idx = np.where(np.isin(year, CFG["test_years"]))[0]

def run_benchmarks():
    res = {}
    res["NIFTY 50 index"] = dict(net=R_next_idx[test_idx], gross=R_next_idx[test_idx], turn=np.zeros(len(test_idx)))
    W1n = np.ones((len(test_idx), N)) / N
    n_, g_, t_ = backtest_weights(W1n, test_idx)
    res["1/N"] = dict(net=n_, gross=g_, turn=t_, W=W1n)
    W, n_, g_, t_ = backtest_mu(np.zeros_like(MU_HIST), test_idx)
    res["Min-variance"] = dict(net=n_, gross=g_, turn=t_, W=W)
    W, n_, g_, t_ = backtest_mu(MU_HIST, test_idx)
    res["MV (hist. mean)"] = dict(net=n_, gross=g_, turn=t_, W=W)
    return res

# %% [markdown]
# ## 6. Walk-forward training: PTO vs DFL (annual retraining, several seeds, every risk-aversion level)

# %%
from joblib import Parallel, delayed
@torch.no_grad()
def eval_util(m, idx, gamma, passes=3, eta=None, iters=None, Xs=None):
    """annualised net utility of the model's decisions on weeks idx (previous holdings by fixed-point passes)."""
    Xs = Xt if Xs is None else Xs
    wprev = torch.full((len(idx), N), 1.0 / N)
    for _ in range(passes):
        w = mv_layer(m(Xs[idx]), St[idx], wprev, Lt[idx], gamma=gamma, eta=eta, iters=iters)
        net = (w * Yt[idx]).sum(-1) - c * (w - wprev).abs().sum(-1)
        wprev = torch.cat([wprev[:1], drift(w, Yt[idx])[:-1]])
    return 52 * utility(net, gamma).item()

def job(gamma, Yr, mname, seed):
    torch.set_num_threads(1)
    tr_all = np.where(year < Yr)[0][:-1]                # 1-week embargo before the test year
    tr, va = tr_all[:-CFG["val_weeks"]], tr_all[-CFG["val_weeks"]:]
    te = np.where(year == Yr)[0]
    pto = train(mname, "PTO", tr, va, seed)              # PTO does not depend on gamma in training (cheap to refit)
    dfl = train(mname, "DFL", tr, va, seed, init=pto.state_dict(), gamma=gamma)
    dfl_nc = train(mname, "DFL", tr, va, seed, init=pto.state_dict(), use_cost=False, gamma=gamma)
    out = {}
    # diagnostics: decision utility (annualised, net of costs) on the training, validation and test weeks
    for meth, mdl in [("PTO", pto), ("DFL", dfl)]:
        mdl.eval()
        out[("diag", gamma, mname, meth, seed, Yr)] = {k: eval_util(mdl, ix, gamma) for k, ix in [("train", tr), ("val", va), ("test", te)]}
    for meth, mdl in [("PTO", pto), ("DFL", dfl), ("DFL-no-cost", dfl_nc)]:
        mdl.eval()
        with torch.no_grad(): out[(gamma, mname, meth, seed, Yr)] = mdl(Xt[te]).numpy()
    return out

T0 = time.time()
jobs = [(g, Yr, mname, seed) for g in CFG["gammas"] for Yr in CFG["test_years"] for mname in MODELS for seed in range(CFG["n_seeds"])]
outs = Parallel(n_jobs=CFG["n_jobs"], verbose=2)(delayed(job)(*j) for j in jobs)
runs = {}   # (gamma, model, method, seed) -> {year: mu}
DIAG = []
for o in outs:
    for key, val in o.items():
        if key[0] == "diag":
            DIAG.append(dict(zip(["gamma", "model", "method", "seed", "year"], key[1:]), **val)); continue
        g, mname, meth, seed, Yr = key
        runs.setdefault((g, mname, meth, seed), {})[Yr] = val
DIAG = pd.DataFrame(DIAG); DIAG.to_csv(f"{OUT}/diag_utility_raw.csv")
diag = DIAG.groupby(["gamma", "model", "method"])[["train", "val", "test"]].mean().unstack("method")
print("Mean annualised net utility (%) of decisions, averaged over years and seeds\n", (100 * diag).round(2).to_string())
diag.to_csv(f"{OUT}/table_diag_utility.csv")
print(f"walk-forward training done in {(time.time()-T0)/60:.1f} min ({len(jobs)} jobs)")

# %%
MU_RUN = {}
for key, d in runs.items():
    mu_all = np.zeros_like(MU_HIST)
    for Yr, mu in d.items(): mu_all[year == Yr] = mu
    MU_RUN[key] = mu_all
np.savez_compressed(f"{OUT}/predictions_main.npz", **{"|".join(map(str, k)): v[test_idx] for k, v in MU_RUN.items()})
RES, SEED_RES = {}, {}
for g in CFG["gammas"]:
    CFG["gamma"] = g
    res = run_benchmarks()
    for (gg, mname, meth, seed), mu_all in MU_RUN.items():
        if gg != g: continue
        W, n_, g_, t_ = backtest_mu(mu_all, test_idx)
        SEED_RES[(g, mname, meth, seed)] = dict(net=n_, gross=g_, turn=t_, W=W)
    # seed-averaged forecasts (ensemble) give the headline strategy for each (model, method)
    for mname in MODELS:
        for meth in ["PTO", "DFL", "DFL-no-cost"]:
            mu_ens = np.mean([MU_RUN[(g, mname, meth, s)] for s in range(CFG["n_seeds"])], 0)
            W, n_, g_, t_ = backtest_mu(mu_ens, test_idx)
            res[f"{meth}-{mname}"] = dict(net=n_, gross=g_, turn=t_, W=W, mu=mu_ens)
    RES[g] = res
    print(f"gamma={g}: " + ", ".join(f"{k} {v['net'].mean()/v['net'].std()*np.sqrt(52):.2f}" for k, v in res.items()))

# save every weekly series so that metrics and tests can be checked without retraining.
# keys: "<group>|<gamma>|<strategy or model|method|seed>|<field>", fields: net, gross, turn (= sum |dw|, two-way), W (weights)
def save_series(path, series, extra=None):
    arrs = {"dates": np.array([str(d.date()) for d in dates[test_idx]]), "tickers": np.array(universe),
            "realised_next_week_returns": Y[test_idx], "index_next_week_returns": R_next_idx[test_idx]}
    for key, d in series.items():
        for fld in ["net", "gross", "turn", "W"]:
            if fld in d: arrs[f"{key}|{fld}"] = np.asarray(d[fld])
    if extra: arrs.update(extra)
    np.savez_compressed(path, **arrs)
_ser = {f"ens|{g}|{k}": v for g, res in RES.items() for k, v in res.items()}
_ser.update({f"seed|{g}|{mname}|{meth}|{seed}": v for (g, mname, meth, seed), v in SEED_RES.items()})
save_series(f"{OUT}/series_main.npz", _ser)

HEAD = 5.0
CFG["gamma"] = HEAD
results = RES[HEAD]
seed_res = {k[1:]: v for k, v in SEED_RES.items() if k[0] == HEAD}

# %% [markdown]
# ## 7. Metrics

# %%
def drawdowns(r):
    """drawdown path; wealth starts at 1, so a loss in the first week counts as a drawdown"""
    eq = np.concatenate([[1.0], np.cumprod(1 + r)])
    return (eq / np.maximum.accumulate(eq) - 1)[1:]

def metrics(r, turn=None):
    eq = np.cumprod(1 + r); dd = drawdowns(r)   # annualised return below is geometric (CAGR)
    ann = eq[-1] ** (52 / len(r)) - 1; vol = r.std() * np.sqrt(52)
    down = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * np.sqrt(52)   # downside deviation below a 0% target
    out = {"Ann. return (%)": 100 * ann, "Ann. vol (%)": 100 * vol, "Sharpe": r.mean() / r.std() * np.sqrt(52),
           "Sortino": r.mean() * 52 / down, "Max DD (%)": 100 * dd.min(), "Calmar": ann / -dd.min()}
    if turn is not None: out["Turnover (%/wk)"] = 100 * 0.5 * turn.mean()   # one-way turnover = half of sum |dw|
    return out

ORDER = ["NIFTY 50 index", "1/N", "Min-variance", "MV (hist. mean)", "PTO-Linear", "DFL-Linear", "PTO-MLP", "DFL-MLP",
         "DFL-no-cost-Linear", "DFL-no-cost-MLP"]
tab = pd.DataFrame({k: metrics(results[k]["net"], results[k]["turn"]) for k in ORDER}).T
tab.loc["NIFTY 50 index", "Turnover (%/wk)"] = np.nan
print(tab.round(2).to_string())
tab.to_csv(f"{OUT}/table_main.csv")

# seed dispersion (single-seed models)
rows = []
for mname in MODELS:
    for meth in ["PTO", "DFL", "DFL-no-cost"]:
        sh = [metrics(seed_res[(mname, meth, s)]["net"])["Sharpe"] for s in range(CFG["n_seeds"])]
        ar = [metrics(seed_res[(mname, meth, s)]["net"])["Ann. return (%)"] for s in range(CFG["n_seeds"])]
        rows.append({"Model": mname, "Method": meth, "Sharpe mean": np.mean(sh), "Sharpe std": np.std(sh),
                     "Ret mean": np.mean(ar), "Ret std": np.std(ar)})
seed_tab = pd.DataFrame(rows); print(seed_tab.round(3).to_string()); seed_tab.to_csv(f"{OUT}/table_seeds.csv")

# %% [markdown]
# ### All risk-aversion levels
# Net Sharpe ratio, annual return and max drawdown of every strategy for each $\gamma$, and the bootstrap test of DFL minus PTO.

# %%
grid = {}
for g in CFG["gammas"]:
    for k in ORDER:
        mt = metrics(RES[g][k]["net"], RES[g][k]["turn"])
        grid[(k, g)] = {"Sharpe": mt["Sharpe"], "Ret": mt["Ann. return (%)"], "MDD": mt["Max DD (%)"], "TO": mt["Turnover (%/wk)"]}
grid = pd.DataFrame(grid).T
grid_sh = grid["Sharpe"].unstack(); print("Net Sharpe by gamma\n", grid_sh.loc[ORDER].round(2).to_string())
grid.to_csv(f"{OUT}/table_gamma_grid.csv")

# %% [markdown]
# ### Statistical test: is DFL's Sharpe ratio higher than PTO's?
# Paired circular block bootstrap (block length 8 weeks, 5000 resamples; both strategies use the same resampled weeks)
# of the Sharpe-ratio difference on net returns. Percentile intervals (95% for the test, 90% for an equivalence check).

# %%
def sharpe_diff_boot(a, b, B=5000, block=8, seed=0):
    rng = np.random.default_rng(seed); T = len(a)
    sh = lambda x: x.mean() / x.std() * np.sqrt(52)
    d0 = sh(a) - sh(b); ds = []
    nb = int(np.ceil(T / block))
    for _ in range(B):
        st = rng.integers(0, T, nb); ix = ((st[:, None] + np.arange(block)) % T).ravel()[:T]
        ds.append(sh(a[ix]) - sh(b[ix]))
    ds = np.array(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    sharpe_diff_boot.last_ci90 = np.percentile(ds, [5, 95])    # 90% interval, used for the equivalence (TOST-style) check
    return d0, np.percentile(ds, [2.5, 97.5]), p
tests = {}
for a, b in [("DFL-MLP", "PTO-MLP"), ("DFL-Linear", "PTO-Linear"), ("DFL-MLP", "1/N"), ("DFL-MLP", "Min-variance"),
             ("PTO-MLP", "1/N"), ("DFL-MLP", "NIFTY 50 index")]:
    d0, ci, p = sharpe_diff_boot(results[a]["net"], results[b]["net"])
    tests[f"{a} vs {b}"] = dict(diff=d0, lo=ci[0], hi=ci[1], p=p)
tests = pd.DataFrame(tests).T; print(tests.round(3).to_string()); tests.to_csv(f"{OUT}/table_tests.csv")
gt = {}
for g in CFG["gammas"]:
    for mname in MODELS:
        d0, ci, p = sharpe_diff_boot(RES[g][f"DFL-{mname}"]["net"], RES[g][f"PTO-{mname}"]["net"])
        sd = lambda meth: np.std([metrics(SEED_RES[(g, mname, meth, s)]["net"])["Sharpe"] for s in range(CFG["n_seeds"])])
        sm = lambda meth: np.mean([metrics(SEED_RES[(g, mname, meth, s)]["net"])["Sharpe"] for s in range(CFG["n_seeds"])])
        c90 = sharpe_diff_boot.last_ci90
        gt[(g, mname)] = dict(PTO=sm("PTO"), PTO_sd=sd("PTO"), DFL=sm("DFL"), DFL_sd=sd("DFL"), diff_ens=d0, lo=ci[0], hi=ci[1], p=p,
                              lo90=c90[0], hi90=c90[1], equivalent=bool(c90[0] > -0.10 and c90[1] < 0.10))
gt = pd.DataFrame(gt).T; print(gt.round(3).to_string()); gt.to_csv(f"{OUT}/table_gamma_tests.csv")

# %% [markdown]
# ### Prediction quality vs decision quality
# DFL typically has *worse* MSE but better decisions. We report MSE and the cross-sectional rank IC (Spearman) on test dates.

# %%
from scipy.stats import spearmanr
pq = []
for mname in MODELS:
    for meth in ["PTO", "DFL"]:
        mu = results[f"{meth}-{mname}"]["mu"][test_idx]; y = Y[test_idx]
        ic = np.nanmean([spearmanr(mu[i], y[i]).correlation for i in range(len(y))])
        pq.append({"Model": f"{meth}-{mname}", "MSE (x1e4)": 1e4 * ((mu - y) ** 2).mean(), "Rank IC": ic,
                   "Pred. dispersion (bps)": 1e4 * mu.std(1).mean(),
                   "Sharpe": metrics(results[f"{meth}-{mname}"]["net"])["Sharpe"]})
mu0 = MU_HIST[test_idx]; y = Y[test_idx]
pq.append({"Model": "Hist. mean", "MSE (x1e4)": 1e4 * ((mu0 - y) ** 2).mean(),
           "Rank IC": np.nanmean([spearmanr(mu0[i], y[i]).correlation for i in range(len(y))]),
           "Pred. dispersion (bps)": 1e4 * mu0.std(1).mean(), "Sharpe": metrics(results["MV (hist. mean)"]["net"])["Sharpe"]})
pq = pd.DataFrame(pq).set_index("Model"); print(pq.round(4).to_string()); pq.to_csv(f"{OUT}/table_pred_quality.csv")

# %% [markdown]
# ## 8. COVID-2020 crash and sub-periods

# %%
tdates = dates[test_idx]
def window(name, a, b):
    m = (tdates >= pd.Timestamp(a)) & (tdates <= pd.Timestamp(b))
    out = {}
    for k in ORDER[:8]:
        r = results[k]["net"][m]; eq = np.cumprod(1 + r)
        out[k] = {"Return (%)": 100 * (eq[-1] - 1), "Max DD (%)": 100 * drawdowns(r).min()}
    return pd.DataFrame(out).T.add_prefix(name + " ")
# dates are formation dates; returns are earned over the following week
crash = window("Crash", "2020-01-10", "2020-03-20")         # NIFTY peak (mid-Jan) to trough (23 Mar)
recov = window("Recovery", "2020-03-27", "2020-12-25")
covid = pd.concat([crash, recov], axis=1); print(covid.round(2).to_string()); covid.to_csv(f"{OUT}/table_covid.csv")

sub = {}
for lab, (a, b) in {"2016-19": ("2016", "2019"), "2020-22": ("2020", "2022"), "2023-26": ("2023", "2026")}.items():
    m = (tdates.year >= int(a)) & (tdates.year <= int(b))
    if m.sum() < 10: continue
    sub[lab] = {k: metrics(results[k]["net"][m])["Sharpe"] for k in ORDER[:8]}
sub = pd.DataFrame(sub); print(sub.round(2).to_string()); sub.to_csv(f"{OUT}/table_subperiods.csv")

# %% [markdown]
# ## 9. Transaction-cost sensitivity
# Gross returns and turnover are fixed by the decisions; here we re-price them at other cost levels. (The DFL models were trained with 20 bps.)

# %%
cs = {}
for bps in [0, 10, 20, 35, 50]:
    cs[f"{bps} bps"] = {k: metrics(results[k]["gross"] - bps / 1e4 * results[k]["turn"])["Sharpe"] for k in ORDER[1:8]}
cs = pd.DataFrame(cs); print(cs.round(2).to_string()); cs.to_csv(f"{OUT}/table_costs.csv")

# %% [markdown]
# ## 10. Figures

# %%
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
COL = {"NIFTY 50 index": "#7f7f7f", "1/N": "#bcbd22", "Min-variance": "#17becf", "MV (hist. mean)": "#9467bd",
       "PTO-Linear": "#aec7e8", "DFL-Linear": "#ffbb78", "PTO-MLP": "#1f77b4", "DFL-MLP": "#d62728"}
SHOW = ["NIFTY 50 index", "1/N", "Min-variance", "MV (hist. mean)", "PTO-MLP", "DFL-MLP"]

fig, ax = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
x = tdates + pd.Timedelta(days=7)
for k in SHOW:
    eq = np.cumprod(1 + results[k]["net"]); dd = drawdowns(results[k]["net"])
    lw_ = 1.6 if k.startswith(("DFL", "PTO")) else 1.0
    ax[0].plot(x, eq, label=k, color=COL[k], lw=lw_); ax[1].plot(x, 100 * dd, color=COL[k], lw=lw_)
ax[0].set_yscale("log"); ax[0].set_ylabel("Growth of 1 (log, net)")
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter
ax[0].yaxis.set_major_locator(FixedLocator([1, 1.5, 2, 3, 4, 6, 8])); ax[0].yaxis.set_minor_locator(NullLocator())
ax[0].yaxis.set_major_formatter(FormatStrFormatter("%g")); ax[0].legend(ncol=3, fontsize=7, frameon=False)
ax[1].set_ylabel("Drawdown (%)")
for a in ax: a.axvspan(pd.Timestamp("2020-01-14"), pd.Timestamp("2020-03-23"), color="grey", alpha=0.2, lw=0)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_equity.pdf"); fig.savefig(f"{OUT}/fig_equity.png", dpi=200); plt.show()

# COVID zoom
fig, ax = plt.subplots(figsize=(6.2, 2.6))
m = (tdates >= pd.Timestamp("2019-12-27")) & (tdates <= pd.Timestamp("2020-12-25"))
for k in SHOW:
    eq = np.concatenate([[1], np.cumprod(1 + results[k]["net"][m])])
    ax.plot(np.concatenate([[tdates[m][0]], x[m]]), eq, label=k, color=COL[k], lw=1.6 if k.startswith(("DFL", "PTO")) else 1.0)
ax.axvspan(pd.Timestamp("2020-01-14"), pd.Timestamp("2020-03-23"), color="grey", alpha=0.2, lw=0)
ax.set_ylabel("Growth of 1 (net)"); ax.legend(ncol=3, fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_covid.pdf"); fig.savefig(f"{OUT}/fig_covid.png", dpi=200); plt.show()

# cost sensitivity
fig, ax = plt.subplots(figsize=(3.1, 2.5))
bps_grid = np.arange(0, 61, 5)
for k in ["1/N", "Min-variance", "MV (hist. mean)", "PTO-MLP", "DFL-MLP"]:
    ax.plot(bps_grid, [metrics(results[k]["gross"] - b / 1e4 * results[k]["turn"])["Sharpe"] for b in bps_grid],
            color=COL[k], label=k, lw=1.4)
ax.axvline(CFG["cost_bps"], color="k", ls=":", lw=0.8)
ax.set_xlabel("One-way cost (bps)"); ax.set_ylabel("Net Sharpe"); ax.legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_costs.pdf"); fig.savefig(f"{OUT}/fig_costs.png", dpi=200); plt.show()

# prediction vs decision quality: weight concentration
fig, ax = plt.subplots(figsize=(3.1, 2.5))
for k in ["Min-variance", "MV (hist. mean)", "PTO-MLP", "DFL-MLP"]:
    Wk = results[k]["W"]; eff = 1 / (Wk ** 2).sum(1)
    ax.plot(x, pd.Series(eff).rolling(13).mean(), color=COL[k], label=k, lw=1.2)
ax.set_ylabel("Effective no. of stocks"); ax.legend(fontsize=6, frameon=False); ax.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_effn.pdf"); fig.savefig(f"{OUT}/fig_effn.png", dpi=200); plt.show()

# %% [markdown]
# ## 11. Extra experiment 1: validation of the differentiable layer against CVXPY
# For a sample of dates and several $(\gamma,\eta)$ we compare the unrolled layer (with the number of iterations used in the
# experiments) with CVXPY/Clarabel at tight tolerances: weight error, objective gap, feasibility and runtime.
# Gradients of $\ell(\hat\mu)=r_{t+1}^\top w^\star(\hat\mu)$ from autograd are compared with central finite differences of the
# CVXPY solution map along random directions.
#
# The number of iterations is set from the linear convergence rate of projected gradient ascent on a strongly concave,
# smooth objective: the error contracts by at least $\rho=1-\eta/(\gamma\lambda_{\max}+\eta)$ per step, so
# $K=\lceil\log(10^{-7})/\log\rho\rceil$ with the largest $\lambda_{\max}$ in the sample. The main study uses $K=30$ for $\eta=0.5$.

# %%
def K_for(eta, gamma, tol=1e-7):
    if eta >= 0.5 - 1e-12: return 30          # value used in the main study (CFG["pgd_iters"] before any change)
    rho = 1 - eta / (gamma * L.max() + eta)
    return int(min(400, np.ceil(np.log(tol) / np.log(rho))))

def obj(mu, Sg, w, wp, gamma, eta):
    return mu @ w - gamma / 2 * w @ Sg @ w - eta / 2 * np.sum((w - wp) ** 2)

def solve_cvx(mu, Sg, wp, gamma, eta):
    w = cp.Variable(N)
    pr = cp.Problem(cp.Maximize(mu @ w - gamma / 2 * cp.quad_form(w, cp.psd_wrap(Sg)) - eta / 2 * cp.sum_squares(w - wp)),
                    [cp.sum(w) == 1, w >= 0, w <= CFG["w_max"]])
    pr.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    return w.value

if RUN_EXTRA:
    rng = np.random.default_rng(1)
    vdates = rng.choice(test_idx, 120, replace=False)
    mu_model = results["PTO-MLP"]["mu"]                      # realistic forecasts (seed ensemble) on test dates
    rows, grows = [], []
    for gamma in [1.0, 5.0, 10.0]:
        for eta in [0.05, 0.1, 0.5]:
            K = K_for(eta, gamma)
            for src, MU in [("hist. mean", MU_HIST), ("PTO-MLP", mu_model)]:
                wps = np.stack([proj_capped_simplex(torch.tensor(rng.dirichlet(np.ones(N))[None] * 1.0), CFG["w_max"]).numpy()[0] for _ in vdates])
                mu_b = torch.tensor(MU[vdates], dtype=torch.float64); S_b = torch.tensor(S[vdates]); wp_b = torch.tensor(wps)
                L_b = torch.tensor(L[vdates])
                t0 = time.perf_counter(); wl = mv_layer(mu_b, S_b, wp_b, L_b, gamma=gamma, eta=eta, iters=K).numpy()
                t_batch = (time.perf_counter() - t0) / len(vdates)
                t0 = time.perf_counter()
                for j in range(20): mv_layer(mu_b[j:j+1], S_b[j:j+1], wp_b[j:j+1], L_b[j:j+1], gamma=gamma, eta=eta, iters=K)
                t_single = (time.perf_counter() - t0) / 20
                mu_g = mu_b.clone().requires_grad_(True); t0 = time.perf_counter()
                (mv_layer(mu_g, S_b, wp_b, L_b, gamma=gamma, eta=eta, iters=K) * torch.tensor(Y[vdates])).sum().backward()
                t_fb = (time.perf_counter() - t0) / len(vdates)
                l1, gap, rel, tcv, feas = [], [], [], [], []
                for j, t in enumerate(vdates):
                    t0 = time.perf_counter(); wc = solve_cvx(MU[t], S[t], wps[j], gamma, eta); tcv.append(time.perf_counter() - t0)
                    l1.append(np.abs(wl[j] - wc).sum())
                    fc, fl = obj(MU[t], S[t], wc, wps[j], gamma, eta), obj(MU[t], S[t], wl[j], wps[j], gamma, eta)
                    gap.append(fc - fl); rel.append(abs(fc - fl) / max(abs(fc), 1e-12))
                    feas.append(max(abs(wl[j].sum() - 1), max(0, -wl[j].min()), max(0, wl[j].max() - CFG["w_max"])))
                rows.append(dict(gamma=gamma, eta=eta, K=K, mu=src, l1_median=np.median(l1), l1_max=np.max(l1),
                                 objgap_max=np.max(np.abs(gap)), relgap_max=np.max(rel), infeas_max=np.max(feas),
                                 ms_layer_batched=1e3 * t_batch, ms_layer_single=1e3 * t_single, ms_layer_fwd_bwd=1e3 * t_fb,
                                 ms_cvxpy=1e3 * np.median(tcv)))
            # gradient check (forecast inputs), central differences of the CVXPY solution map
            for j, t in enumerate(vdates[:30]):
                wp = np.ones(N) / N
                mu_g = torch.tensor(mu_model[t][None], dtype=torch.float64, requires_grad=True)
                ell = (mv_layer(mu_g, torch.tensor(S[t][None]), torch.tensor(wp[None]), torch.tensor([L[t]]), gamma=gamma, eta=eta, iters=K)[0]
                       * torch.tensor(Y[t])).sum()
                ell.backward(); gr = mu_g.grad.numpy()[0]
                for d_i in range(3):
                    d = rng.standard_normal(N); d /= np.linalg.norm(d); eps = 1e-5
                    fd = (Y[t] @ solve_cvx(mu_model[t] + eps * d, S[t], wp, gamma, eta) - Y[t] @ solve_cvx(mu_model[t] - eps * d, S[t], wp, gamma, eta)) / (2 * eps)
                    ad = gr @ d
                    grows.append(dict(gamma=gamma, eta=eta, K=K, ad=ad, fd=fd, abs_err=abs(ad - fd), rel_err=abs(ad - fd) / max(abs(fd), 1e-8)))
    val = pd.DataFrame(rows); print(val.round(8).to_string()); val.to_csv(f"{OUT}/table_layer_validation.csv")
    gdf = pd.DataFrame(grows)
    gsum = gdf.groupby(["gamma", "eta", "K"]).agg(n=("rel_err", "size"), rel_median=("rel_err", "median"),
                                                  rel_p95=("rel_err", lambda x: np.percentile(x, 95)),
                                                  share_below_1e3=("rel_err", lambda x: (x < 1e-3).mean()),
                                                  abs_max=("abs_err", "max"))
    print(gsum.to_string()); gsum.to_csv(f"{OUT}/table_layer_gradients.csv"); gdf.to_csv(f"{OUT}/layer_gradients_raw.csv")

# %% [markdown]
# ## 12. Extra experiment 2: sensitivity to the turnover penalty $\eta$
# $\gamma=5$; $\eta\in\{0.05, 0.1\}$ are new runs (3 seeds), compared with $\eta=0.5$ from the main study using the same
# three seeds. A smaller $\eta$ lets the forecasts move the portfolio more. Costs stay at 20 bps in training and testing.

# %%
def job_generic(tag, gamma, eta, iters, Yr, mname, seed, Xs=None, with_nc=False):
    torch.set_num_threads(1)
    Xs_ = Xt if Xs is None else Xs
    tr_all = np.where(year < Yr)[0][:-1]
    tr, va = tr_all[:-CFG["val_weeks"]], tr_all[-CFG["val_weeks"]:]
    te = np.where(year == Yr)[0]
    pto = train(mname, "PTO", tr, va, seed, Xs=Xs_)
    dfl = train(mname, "DFL", tr, va, seed, init=pto.state_dict(), gamma=gamma, eta=eta, iters=iters, Xs=Xs_)
    out = {}
    for meth, mdl in [("PTO", pto), ("DFL", dfl)]:
        mdl.eval()
        u = {k: eval_util(mdl, ix, gamma, eta=eta, iters=iters, Xs=Xs_) for k, ix in [("train", tr), ("val", va), ("test", te)]}
        with torch.no_grad(): out[(tag, mname, meth, seed, Yr)] = (mdl(Xs_[te]).numpy(), u)
    return out

def collect(outs):
    mu_runs, diag = {}, []
    for o in outs:
        for (tag, mname, meth, seed, Yr), (mu, u) in o.items():
            mu_runs.setdefault((tag, mname, meth, seed), np.zeros_like(MU_HIST))[year == Yr] = mu
            diag.append(dict(tag=tag, model=mname, method=meth, seed=seed, year=Yr, **u))
    return mu_runs, pd.DataFrame(diag)

def ens_backtest(mu_runs, tag, mname, meth, seeds):
    mu = np.mean([mu_runs[(tag, mname, meth, s)] for s in seeds], 0)
    W, n_, g_, t_ = backtest_mu(mu, test_idx)
    return dict(net=n_, gross=g_, turn=t_, W=W, mu=mu)

def rank_ic(mu):
    return np.nanmean([spearmanr(mu[i], Y[i]).correlation for i in test_idx])

ETA_SEEDS = [0, 1, 2]
if RUN_EXTRA:
    CFG["gamma"] = 5.0
    T0 = time.time()
    jobs = [(f"eta={e}", 5.0, e, K_for(e, 5.0), Yr, mname, seed) for e in [0.05, 0.1] for Yr in CFG["test_years"]
            for mname in MODELS for seed in ETA_SEEDS]
    eta_runs, eta_diag = collect(Parallel(n_jobs=CFG["n_jobs"], verbose=2)(delayed(job_generic)(*j) for j in jobs))
    print(f"eta runs done in {(time.time()-T0)/60:.1f} min")
    # eta = 0.5 from the main study (same seeds)
    for (g, mname, meth, seed), mu_all in MU_RUN.items():
        if g == 5.0 and meth in ("PTO", "DFL") and seed in ETA_SEEDS: eta_runs[("eta=0.5", mname, meth, seed)] = mu_all
    d05 = DIAG[(DIAG.gamma == 5.0) & DIAG.seed.isin(ETA_SEEDS)].assign(tag="eta=0.5")
    eta_diag = pd.concat([eta_diag, d05[["tag", "model", "method", "seed", "year", "train", "val", "test"]]])
    erows, eta_ser = [], {}
    for e in [0.05, 0.1, 0.5]:
        CFG["eta"], CFG["pgd_iters"] = e, K_for(e, 5.0)
        bm = run_benchmarks()
        eta_ser.update({f"eta|{e}|{k}": bm[k] for k in ["Min-variance", "MV (hist. mean)"]})
        row = {"eta": e, "K": CFG["pgd_iters"], "Min-var Sharpe": metrics(bm["Min-variance"]["net"])["Sharpe"],
               "Min-var TO": metrics(bm["Min-variance"]["net"], bm["Min-variance"]["turn"])["Turnover (%/wk)"],
               "MV-hist Sharpe": metrics(bm["MV (hist. mean)"]["net"])["Sharpe"]}
        for mname in MODELS:
            r = {meth: ens_backtest(eta_runs, f"eta={e}", mname, meth, ETA_SEEDS) for meth in ["PTO", "DFL"]}
            eta_ser.update({f"eta|{e}|{meth}-{mname}": r[meth] for meth in r})
            d0, ci, p = sharpe_diff_boot(r["DFL"]["net"], r["PTO"]["net"])
            dd = eta_diag[(eta_diag.tag == f"eta={e}") & (eta_diag.model == mname)].groupby("method")[["train", "test"]].mean()
            for meth in ["PTO", "DFL"]:
                mt = metrics(r[meth]["net"], r[meth]["turn"])
                row[f"{meth}-{mname} Sharpe"] = mt["Sharpe"]; row[f"{meth}-{mname} TO"] = mt["Turnover (%/wk)"]
                row[f"{meth}-{mname} gross Sharpe"] = metrics(r[meth]["gross"])["Sharpe"]
            row.update({f"{mname} diff": d0, f"{mname} lo": ci[0], f"{mname} hi": ci[1], f"{mname} p": p,
                        f"{mname} train gain": 100 * (dd.loc["DFL", "train"] - dd.loc["PTO", "train"]),
                        f"{mname} test gain": 100 * (dd.loc["DFL", "test"] - dd.loc["PTO", "test"])})
        erows.append(row)
    CFG["eta"], CFG["pgd_iters"] = 0.5, 30
    save_series(f"{OUT}/series_eta.npz", eta_ser,
                {f"forecast|{'|'.join(map(str, k))}": v[test_idx] for k, v in eta_runs.items()})
    eta_tab = pd.DataFrame(erows).set_index("eta"); print(eta_tab.T.round(3).to_string()); eta_tab.to_csv(f"{OUT}/table_eta.csv")

# %% [markdown]
# ## 13. Extra experiment 3: controlled signal-strength diagnostic (oracle feature)
# **This is a diagnostic, not an investable strategy.** We add an 11th feature
# $s_{i,t}=\rho\,z_{i,t+1}+\sqrt{1-\rho^2}\,\varepsilon_{i,t}$, where $z_{i,t+1}$ is the cross-sectionally standardised
# *realised next-week return* and $\varepsilon_{i,t}\sim N(0,1)$ is fixed noise. Its cross-sectional correlation with
# next-week returns is about $\rho$. Because it uses future returns, the resulting performance is not achievable in
# practice. It only shows how the DFL-vs-PTO comparison changes as predictability rises, holding everything else fixed
# ($\gamma=5$, $\eta=0.5$, 20 bps, 3 seeds). $\rho=0$ adds a pure-noise feature (a control).

# %%
RHOS = [0.0, 0.05, 0.1, 0.2]
if RUN_EXTRA:
    zY = (Y - Y.mean(1, keepdims=True)) / Y.std(1, keepdims=True)
    eps_noise = np.random.default_rng(2027).standard_normal(Y.shape)
    T0 = time.time(); outs = []
    for rho in RHOS:
        sig = rho * zY + np.sqrt(1 - rho ** 2) * eps_noise
        Xs = tt(np.concatenate([X, np.clip(sig, -4, 4)[..., None]], -1))
        outs += Parallel(n_jobs=CFG["n_jobs"], verbose=1)(delayed(job_generic)(f"rho={rho}", 5.0, 0.5, 30, Yr, mname, seed, Xs)
                                                          for Yr in CFG["test_years"] for mname in MODELS for seed in ETA_SEEDS)
    sig_runs, sig_diag = collect(outs)
    print(f"signal runs done in {(time.time()-T0)/60:.1f} min")
    srows, sig_ser = [], {}
    for rho in RHOS:
        sig = rho * zY + np.sqrt(1 - rho ** 2) * eps_noise
        row = {"rho": rho, "feature IC": np.nanmean([np.corrcoef(sig[i], Y[i])[0, 1] for i in test_idx])}
        for mname in MODELS:
            r = {meth: ens_backtest(sig_runs, f"rho={rho}", mname, meth, ETA_SEEDS) for meth in ["PTO", "DFL"]}
            sig_ser.update({f"oracle|{rho}|{meth}-{mname}": r[meth] for meth in r})
            d0, ci, p = sharpe_diff_boot(r["DFL"]["net"], r["PTO"]["net"])
            dd = sig_diag[(sig_diag.tag == f"rho={rho}") & (sig_diag.model == mname)].groupby("method")[["train", "test"]].mean()
            for meth in ["PTO", "DFL"]:
                mt = metrics(r[meth]["net"], r[meth]["turn"])
                row[f"{meth}-{mname} Sharpe"] = mt["Sharpe"]; row[f"{meth}-{mname} TO"] = mt["Turnover (%/wk)"]
                row[f"{meth}-{mname} IC"] = rank_ic(r[meth]["mu"])
            row.update({f"{mname} diff": d0, f"{mname} lo": ci[0], f"{mname} hi": ci[1], f"{mname} p": p,
                        f"{mname} train gain": 100 * (dd.loc["DFL", "train"] - dd.loc["PTO", "train"]),
                        f"{mname} test gain": 100 * (dd.loc["DFL", "test"] - dd.loc["PTO", "test"])})
        srows.append(row)
    save_series(f"{OUT}/series_oracle.npz", sig_ser,
                {f"forecast|{'|'.join(map(str, k))}": v[test_idx] for k, v in sig_runs.items()})
    sig_tab = pd.DataFrame(srows).set_index("rho"); print(sig_tab.T.round(3).to_string()); sig_tab.to_csv(f"{OUT}/table_signal.csv")

    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.4))
    for mname, ls in [("Linear", "--"), ("MLP", "-")]:
        ax[0].plot(RHOS, sig_tab[f"PTO-{mname} Sharpe"], ls, color=COL["PTO-MLP"], marker="o", ms=3, label=f"PTO-{mname}")
        ax[0].plot(RHOS, sig_tab[f"DFL-{mname} Sharpe"], ls, color=COL["DFL-MLP"], marker="o", ms=3, label=f"DFL-{mname}")
        ax[1].errorbar(np.array(RHOS) + (0.003 if mname == "MLP" else -0.003), sig_tab[f"{mname} diff"],
                       yerr=[sig_tab[f"{mname} diff"] - sig_tab[f"{mname} lo"], sig_tab[f"{mname} hi"] - sig_tab[f"{mname} diff"]],
                       fmt="o" + ls, ms=3, capsize=2, label=mname, color="k" if mname == "MLP" else "grey")
    ax[0].set_xlabel(r"Oracle signal strength $\rho$"); ax[0].set_ylabel("Net Sharpe (diagnostic)"); ax[0].legend(fontsize=6, frameon=False)
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel(r"Oracle signal strength $\rho$"); ax[1].set_ylabel("DFL $-$ PTO Sharpe (95% CI)")
    ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig_signal.pdf"); fig.savefig(f"{OUT}/fig_signal.png", dpi=200); plt.show()

# %%
summary = dict(cfg=CFG, n_stocks=N, universe=[u.replace(".NS", "") for u in universe],
               first_test=str(tdates[0].date()), last_test=str(tdates[-1].date()), n_test_weeks=int(len(test_idx)),
               train_start=str(dates[0].date()), layer_check_max_err=float(max(errs)))
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1); print(summary)
