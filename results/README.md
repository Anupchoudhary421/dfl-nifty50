# Results

- **`tables/`**: CSV tables written by the notebook. See `REPRODUCIBILITY.md` for which table each file feeds.
- **`figures/`**: `fig_equity` is Fig. 1 of the paper. The others (`fig_covid`, `fig_costs`, `fig_effn`, `fig_signal`) are supplementary.
- **`series/`**: NumPy `.npz` archives, described below. Load them with `np.load(path)`.

## Series archives

| File | Keys | Contents |
|---|---|---|
| `series_main.npz` | `ens\|<gamma>\|<strategy>\|<field>` | Seed-ensemble and benchmark strategies of the main study, for γ ∈ {1, 2.5, 5, 10} |
| | `seed\|<gamma>\|<model>\|<method>\|<seed>\|<field>` | Single-seed models (`model` is Linear or MLP; `method` is PTO, DFL or DFL-no-cost; seeds 0–4) |
| `series_eta.npz` | `eta\|<eta>\|<strategy>\|<field>` | η-sensitivity experiment (γ = 5) |
| | `forecast\|eta=<eta>\|<model>\|<method>\|<seed>` | Per-seed test-week forecasts |
| `series_oracle.npz` | `oracle\|<rho>\|<strategy>\|<field>` | Oracle signal diagnostic (**not investable**) |
| | `forecast\|rho=<rho>\|<model>\|<method>\|<seed>` | Per-seed test-week forecasts |
| `predictions_main.npz` | `<gamma>\|<model>\|<method>\|<seed>` | Per-seed test-week forecasts of the main study (569 × 45) |

**Fields:**
- `net`: weekly return after costs.
- `gross`: weekly return before costs.
- `turn`: the sum of absolute weight changes, which is two-way turnover. Costs are 0.002 × `turn`.

Every archive also contains `dates`, the formation dates of the test weeks (returns are earned over the following week), and `tickers`.

**Left out, because of data licensing:**
- the weekly stock returns and the NIFTY 50 index series;
- the portfolio weight matrices. With weights for many portfolios and their returns, the individual stock returns could be solved for, which would amount to redistributing the data.

Running the notebook on downloaded data writes all of these, weights included, to `notebooks/outputs/`. That folder is excluded from version control by `.gitignore`.
