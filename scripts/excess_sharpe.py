"""Sharpe ratios in excess of a constant annual risk-free rate, recomputed from the saved weekly
net returns (results/series/series_main.npz). No data download or retraining. The bootstrap is the
notebook's paired circular block bootstrap (block 8, 5000 resamples, seed 0), applied to excess returns.

Usage:  python scripts/excess_sharpe.py
"""
import pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
S = np.load(ROOT / "results/series/series_main.npz")
RATES = [0.0, 0.03, 0.05, 0.07]          # constant annual risk-free rates
GAMMAS = [1.0, 2.5, 5.0, 10.0]

def sharpe(x): return x.mean() / x.std() * np.sqrt(52)

def boot(a, b, B=5000, block=8, seed=0):
    rng = np.random.default_rng(seed); T = len(a); nb = int(np.ceil(T / block)); ds = []
    for _ in range(B):
        st = rng.integers(0, T, nb); ix = ((st[:, None] + np.arange(block)) % T).ravel()[:T]
        ds.append(sharpe(a[ix]) - sharpe(b[ix]))
    ds = np.array(ds)
    return np.percentile(ds, [2.5, 97.5]), np.percentile(ds, [5, 95]), 2 * min((ds <= 0).mean(), (ds >= 0).mean())

rows = []
for rf in RATES:
    rw = (1 + rf) ** (1 / 52) - 1
    for g in GAMMAS:
        row = {"rf": rf, "gamma": g}
        for k in ["1/N", "Min-variance", "MV (hist. mean)", "PTO-Linear", "DFL-Linear", "PTO-MLP", "DFL-MLP"]:
            row[k] = sharpe(S[f"ens|{g}|{k}|net"] - rw)
        for m in ["Linear", "MLP"]:
            a, b = S[f"ens|{g}|DFL-{m}|net"] - rw, S[f"ens|{g}|PTO-{m}|net"] - rw
            ci, c90, p = boot(a, b)
            row.update({f"{m} diff": sharpe(a) - sharpe(b), f"{m} lo": ci[0], f"{m} hi": ci[1], f"{m} p": p,
                        f"{m} lo90": c90[0], f"{m} hi90": c90[1], f"{m} equiv": bool(c90[0] > -0.1 and c90[1] < 0.1)})
        rows.append(row)
tab = pd.DataFrame(rows)
out = ROOT / "results/tables/table_excess_sharpe.csv"
tab.to_csv(out, index=False)
pd.set_option("display.width", 250)
print(tab.round(3).to_string(index=False))
