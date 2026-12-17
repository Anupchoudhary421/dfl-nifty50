# Reproducibility

There are two levels of reproduction.

## 1. Verify the published numbers (no data, no training)

```bash
pip install numpy==2.5.3 pandas==3.0.5
python scripts/verify_results.py
```

The script recomputes 524 values from the saved series in `results/series/` and compares each with the CSV tables in `results/tables/`. The reported run gives a largest difference of 7e-15. The metric and bootstrap functions are copied unchanged from the notebook.

| Paper item | Verified offline | Needs the market data (or retraining) |
|---|---|---|
| Table 1, layer vs CVXPY | – | all (needs covariances from prices) |
| Table 2, main results | every strategy except the index: return, volatility, Sharpe, Sortino, MDD, Calmar, turnover | NIFTY 50 index row |
| Table 3, γ grid and tests | Sharpe of all strategies; Δ, 95% and 90% intervals, p-values; seed mean ± sd | – |
| Table 4, forecast/decision quality | Sharpe column | MSE, rank IC, dispersion (need returns); train/validation/test utilities (need retraining; tabulated in `table_diag_utility.csv`, `diag_utility_raw.csv`) |
| Table 5, η sensitivity | min-var and forecast portfolios: Sharpe, turnover, gross Sharpe; Δ, CI, p | utility gains (need retraining) |
| Table 6, oracle diagnostic | Sharpe, turnover; Δ, CI, p | feature IC and forecast IC (need returns); utility gains |
| Table 7, COVID and sub-periods | all strategies except the index | NIFTY 50 index row |
| Cost re-pricing and other tests | all values in `table_costs.csv`, `table_tests.csv` (except vs the index), `table_seeds.csv` | test vs the index |
| Risk-free-rate robustness (Sect. 5.3) | all values, with `scripts/excess_sharpe.py` | – |
| Fig. 1 | – | index line (the strategy lines can be redrawn from `net`) |

## 2. Re-run the experiments

1. **Environment.** Python 3.13 with the versions in `requirements.txt` (recorded by the notebook in `results/software_versions.txt`), plus `requirements-notebook.txt` to execute the notebook from the command line. Only a CPU is used.
2. **Data.** Run `python scripts/download_data.py`, or let the notebook download the data. See `data/README.md`.
3. **Run.** Execute `notebooks/dfl_nifty50.ipynb` from inside `notebooks/`. Outputs are written to `notebooks/outputs/`.

| Setting | Value |
|---|---|
| Seeds | 0–4 for the main study; 0–2 for the η and oracle experiments; noise seed 2027 for the oracle feature; bootstrap seed 0 |
| Walk-forward | annual retraining 2016–2026; 1-week embargo; last 104 training weeks for early stopping |
| Costs | 20 bps per unit traded; `turn` in the saved series is the sum of absolute weight changes (two-way), and one-way turnover is half of it |
| Runtime | about 50 min for the main study plus about 2 h for Sections 11–13, on 4 cores |

**Determinism.** Two consecutive full runs of this notebook (15 and 16 Dec 2026) produced byte-identical result tables. The exceptions are the layer-timing columns, which depend on machine load, and one value changed on purpose by the drawdown fix of 16 Dec (the recovery drawdown of historical-mean MV in `table_covid.csv`, which the paper does not report). On other hardware or library versions, floating-point differences in PyTorch can change results in the last digits. A fresh Yahoo download can also change them, because adjusted prices are revised; the checksum of the original file is in `data/README.md`.

## Files written by the notebook

| File | Contents |
|---|---|
| `table_main.csv` | Table 2 |
| `table_gamma_grid.csv`, `table_gamma_tests.csv` | Table 3 |
| `table_pred_quality.csv`, `table_diag_utility.csv` | Table 4 |
| `table_eta.csv` | Table 5 |
| `table_signal.csv` | Table 6 |
| `table_covid.csv`, `table_subperiods.csv` | Table 7 |
| `table_costs.csv` | Cost re-pricing |
| `table_layer_validation.csv`, `table_layer_gradients.csv` | Table 1 |
| `table_tests.csv`, `table_seeds.csv` | Further tests and seed dispersion |
| `diag_utility_raw.csv`, `layer_gradients_raw.csv` | Raw diagnostics |
