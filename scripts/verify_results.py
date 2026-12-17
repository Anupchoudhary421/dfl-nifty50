"""Recompute the paper's portfolio metrics and statistical tests from the saved weekly series.

No data download or retraining is needed. See REPRODUCIBILITY.md for the exact list of values
checked and of those that need the original market data. The metric and bootstrap functions
below are copied from the notebook unchanged.

Usage:  python scripts/verify_results.py
"""
import pathlib, sys
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
S = np.load(ROOT / "results/series/series_main.npz")
E = np.load(ROOT / "results/series/series_eta.npz")
O = np.load(ROOT / "results/series/series_oracle.npz")
DATES = pd.to_datetime(S["dates"])
T = ROOT / "results/tables"

def drawdowns(r):
    eq = np.concatenate([[1.0], np.cumprod(1 + r)])
    return (eq / np.maximum.accumulate(eq) - 1)[1:]

def metrics(r, turn=None):
    eq = np.cumprod(1 + r); dd = drawdowns(r)
    ann = eq[-1] ** (52 / len(r)) - 1; vol = r.std() * np.sqrt(52)
    down = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * np.sqrt(52)
    out = {"Ann. return (%)": 100 * ann, "Ann. vol (%)": 100 * vol, "Sharpe": r.mean() / r.std() * np.sqrt(52),
           "Sortino": r.mean() * 52 / down, "Max DD (%)": 100 * dd.min(), "Calmar": ann / -dd.min()}
    if turn is not None: out["Turnover (%/wk)"] = 100 * 0.5 * turn.mean()
    return out

def sharpe_diff_boot(a, b, B=5000, block=8, seed=0):
    rng = np.random.default_rng(seed); T_ = len(a)
    sh = lambda x: x.mean() / x.std() * np.sqrt(52)
    d0 = sh(a) - sh(b); ds = []
    nb = int(np.ceil(T_ / block))
    for _ in range(B):
        st = rng.integers(0, T_, nb); ix = ((st[:, None] + np.arange(block)) % T_).ravel()[:T_]
        ds.append(sh(a[ix]) - sh(b[ix]))
    ds = np.array(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return d0, np.percentile(ds, [2.5, 97.5]), np.percentile(ds, [5, 95]), p

worst, n_checks = 0.0, 0
def check(name, got, ref):
    global worst, n_checks
    n_checks += 1
    err = abs(got - ref); worst = max(worst, err)
    if err > 1e-9: print(f"  MISMATCH {name}: {got:.6f} vs {ref:.6f}")

print("Table 2 (gamma = 5) ...")
main = pd.read_csv(T / "table_main.csv", index_col=0)
for k in main.index:
    if k == "NIFTY 50 index": continue
    m = metrics(S[f"ens|5.0|{k}|net"], S[f"ens|5.0|{k}|turn"])
    for col, v in m.items(): check(f"{k} {col}", v, main.loc[k, col])

print("Sharpe, return, drawdown and turnover for every gamma ...")
grid = pd.read_csv(T / "table_gamma_grid.csv", index_col=[0, 1])
for (k, g), row in grid.iterrows():
    if k == "NIFTY 50 index": continue
    m = metrics(S[f"ens|{g}|{k}|net"], S[f"ens|{g}|{k}|turn"])
    check(f"{k} g={g} Sharpe", m["Sharpe"], row["Sharpe"]); check(f"{k} g={g} MDD", m["Max DD (%)"], row["MDD"])
    check(f"{k} g={g} return", m["Ann. return (%)"], row["Ret"]); check(f"{k} g={g} TO", m["Turnover (%/wk)"], row["TO"])

print("DFL vs PTO bootstrap tests (5000 resamples per test, takes a few seconds) ...")
gt = pd.read_csv(T / "table_gamma_tests.csv", index_col=[0, 1])
for (g, mname), row in gt.iterrows():
    d0, ci, c90, p = sharpe_diff_boot(S[f"ens|{g}|DFL-{mname}|net"], S[f"ens|{g}|PTO-{mname}|net"])
    for name, v, ref in [("diff", d0, row["diff_ens"]), ("lo", ci[0], row["lo"]), ("hi", ci[1], row["hi"]),
                         ("lo90", c90[0], row["lo90"]), ("hi90", c90[1], row["hi90"]), ("p", p, row["p"])]:
        check(f"g={g} {mname} {name}", v, ref)
    sh = [metrics(S[f"seed|{g}|{mname}|DFL|{s}|net"])["Sharpe"] for s in range(5)]
    check(f"g={g} {mname} DFL seed mean", np.mean(sh), row["DFL"])

print("Other DFL-vs-PTO and benchmark tests (Table 'tests'; rows involving the index are skipped) ...")
tt = pd.read_csv(T / "table_tests.csv", index_col=0)
for name, row in tt.iterrows():
    a, b = name.split(" vs ")
    if "NIFTY" in name: continue
    d0, ci, _, p = sharpe_diff_boot(S[f"ens|5.0|{a}|net"], S[f"ens|5.0|{b}|net"])
    for nm, v, ref in [("diff", d0, row["diff"]), ("lo", ci[0], row["lo"]), ("hi", ci[1], row["hi"]), ("p", p, row["p"])]:
        check(f"{name} {nm}", v, ref)

print("Seed dispersion (gamma = 5) ...")
for _, row in pd.read_csv(T / "table_seeds.csv", index_col=0).iterrows():
    sh = [metrics(S[f"seed|5.0|{row.Model}|{row.Method}|{s}|net"])["Sharpe"] for s in range(5)]
    ar = [metrics(S[f"seed|5.0|{row.Model}|{row.Method}|{s}|net"])["Ann. return (%)"] for s in range(5)]
    for nm, v, ref in [("Sharpe mean", np.mean(sh), row["Sharpe mean"]), ("Sharpe std", np.std(sh), row["Sharpe std"]),
                       ("Ret mean", np.mean(ar), row["Ret mean"]), ("Ret std", np.std(ar), row["Ret std"])]:
        check(f"{row.Model}-{row.Method} {nm}", v, ref)

print("COVID crash and recovery, sub-period Sharpe ratios, cost re-pricing (gamma = 5) ...")
def window(k, a, b):
    m = (DATES >= pd.Timestamp(a)) & (DATES <= pd.Timestamp(b)); r = S[f"ens|5.0|{k}|net"][m]
    return 100 * (np.cumprod(1 + r)[-1] - 1), 100 * drawdowns(r).min()
for k, row in pd.read_csv(T / "table_covid.csv", index_col=0).iterrows():
    if k == "NIFTY 50 index": continue
    for lab, (a, b) in {"Crash": ("2020-01-10", "2020-03-20"), "Recovery": ("2020-03-27", "2020-12-25")}.items():
        ret, mdd = window(k, a, b)
        check(f"{k} {lab} return", ret, row[f"{lab} Return (%)"]); check(f"{k} {lab} MDD", mdd, row[f"{lab} Max DD (%)"])
for k, row in pd.read_csv(T / "table_subperiods.csv", index_col=0).iterrows():
    if k == "NIFTY 50 index": continue
    for lab in row.index:
        y0, y1 = 2000 + int(lab[2:4]), 2000 + int(lab[5:7])
        m = (DATES.year >= y0) & (DATES.year <= y1)
        check(f"{k} {lab}", metrics(S[f"ens|5.0|{k}|net"][m])["Sharpe"], row[lab])
for k, row in pd.read_csv(T / "table_costs.csv", index_col=0).iterrows():
    for lab in row.index:
        bps = float(lab.split()[0])
        check(f"{k} {lab}", metrics(S[f"ens|5.0|{k}|gross"] - bps / 1e4 * S[f"ens|5.0|{k}|turn"])["Sharpe"], row[lab])

print("Turnover-penalty sensitivity (Table 5: Sharpe, turnover, gross Sharpe, DFL-PTO tests) ...")
for eta, row in pd.read_csv(T / "table_eta.csv", index_col=0).iterrows():
    mv = metrics(E[f"eta|{eta}|Min-variance|net"], E[f"eta|{eta}|Min-variance|turn"])
    check(f"eta={eta} Min-var Sharpe", mv["Sharpe"], row["Min-var Sharpe"]); check(f"eta={eta} Min-var TO", mv["Turnover (%/wk)"], row["Min-var TO"])
    check(f"eta={eta} MV-hist Sharpe", metrics(E[f"eta|{eta}|MV (hist. mean)|net"])["Sharpe"], row["MV-hist Sharpe"])
    for mname in ["Linear", "MLP"]:
        for meth in ["PTO", "DFL"]:
            key = f"eta|{eta}|{meth}-{mname}"; mt = metrics(E[key + "|net"], E[key + "|turn"])
            check(f"{key} Sharpe", mt["Sharpe"], row[f"{meth}-{mname} Sharpe"]); check(f"{key} TO", mt["Turnover (%/wk)"], row[f"{meth}-{mname} TO"])
            check(f"{key} gross", metrics(E[key + "|gross"])["Sharpe"], row[f"{meth}-{mname} gross Sharpe"])
        d0, ci, _, p = sharpe_diff_boot(E[f"eta|{eta}|DFL-{mname}|net"], E[f"eta|{eta}|PTO-{mname}|net"])
        for nm, v in [("diff", d0), ("lo", ci[0]), ("hi", ci[1]), ("p", p)]: check(f"eta={eta} {mname} {nm}", v, row[f"{mname} {nm}"])

print("Oracle signal diagnostic (Table 6: Sharpe, turnover, DFL-PTO tests; NOT investable) ...")
for rho, row in pd.read_csv(T / "table_signal.csv", index_col=0).iterrows():
    for mname in ["Linear", "MLP"]:
        for meth in ["PTO", "DFL"]:
            key = f"oracle|{rho}|{meth}-{mname}"; mt = metrics(O[key + "|net"], O[key + "|turn"])
            check(f"{key} Sharpe", mt["Sharpe"], row[f"{meth}-{mname} Sharpe"]); check(f"{key} TO", mt["Turnover (%/wk)"], row[f"{meth}-{mname} TO"])
        d0, ci, _, p = sharpe_diff_boot(O[f"oracle|{rho}|DFL-{mname}|net"], O[f"oracle|{rho}|PTO-{mname}|net"])
        for nm, v in [("diff", d0), ("lo", ci[0]), ("hi", ci[1]), ("p", p)]: check(f"rho={rho} {mname} {nm}", v, row[f"{mname} {nm}"])

print(f"{n_checks} values checked")
print(f"largest absolute difference: {worst:.2e}")
print("ALL CHECKS PASSED" if worst <= 1e-9 else "SOME CHECKS FAILED")
sys.exit(0 if worst <= 1e-9 else 1)
