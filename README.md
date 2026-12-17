# Decision-Focused Learning vs Predict-then-Optimize on NIFTY 50

Code and results for the paper *"Decision-Focused Learning versus Predict-then-Optimize for Cost-Aware Portfolio Construction: Evidence from NIFTY 50 Stocks"*. The paper was prepared for conference submission.

The study compares two ways of building weekly long-only mean-variance portfolios of 45 NIFTY 50 stocks, with transaction costs:
- **Predict-then-optimize (PTO):** forecasts are trained for accuracy (MSE).
- **Decision-focused learning (DFL):** forecasts are trained end-to-end on the realised net-of-cost utility of the portfolios they produce.

DFL is trained through a differentiable optimisation layer written in plain PyTorch, which we validated against CVXPY. Evaluation is walk-forward from January 2016 to November 2026, covering 569 test weeks including the COVID-19 crash, with linear and MLP forecasters, four risk-aversion levels and five seeds.

**Main finding.** After costs, DFL does not significantly improve on PTO. In six of the eight main settings the two are practically equivalent. Simple minimum-variance and 1/N portfolios perform at least as well.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/dfl_nifty50.ipynb` | The notebook that produces every number, table and figure in the paper |
| `notebooks/dfl_nifty50.py` | The same code as a plain Python script ([jupytext](https://jupytext.readthedocs.io) percent format) |
| `notebooks/dfl_nifty50_executed.ipynb` | The notebook with the outputs of the reported run |
| `scripts/download_data.py` | Downloads the price data from Yahoo Finance (the data are not redistributed) |
| `scripts/excess_sharpe.py` | Recomputes Sharpe ratios and DFL–PTO tests in excess of constant risk-free rates of 0%, 3%, 5% and 7% from the saved series (writes `results/tables/table_excess_sharpe.csv`) |
| `scripts/verify_results.py` | Recomputes the main metrics and bootstrap tests from the saved series, with no data or training needed |
| `results/tables/` | All result tables (CSV) |
| `results/figures/` | All figures (PDF and PNG) |
| `results/series/` | Saved weekly portfolio returns, turnover and forecasts (see `results/README.md`) |
| `results/summary.json`, `results/software_versions.txt` | Run configuration, stock universe, and exact package versions |
| `data/README.md` | Data source, licensing note and checksum of the file used |
| `requirements.txt` | Exact versions of the packages the code needs |
| `requirements-notebook.txt` | Extra packages to execute the notebook from the command line |
| `REPRODUCIBILITY.md` | How to reproduce or verify the results |

## Quick start

```bash
pip install -r requirements.txt
python scripts/verify_results.py           # checks 524 published values against the saved series (seconds)
pip install -r requirements-notebook.txt   # only needed to execute the notebook
python scripts/download_data.py            # optional: fetch prices into notebooks/prices_raw.csv
cd notebooks && jupyter nbconvert --to notebook --execute dfl_nifty50.ipynb --output run.ipynb --ExecutePreprocessor.timeout=-1
```

The full run takes about 3 hours on 4 CPU cores and needs no GPU. Two flags at the top of the notebook control it:
- `FULL = False` gives a quick run of about 15 minutes, with only γ = 5 and 3 seeds.
- `RUN_EXTRA = False` skips the extra experiments in Sections 11–13.

## Important caveats
- **Oracle diagnostic.** Section 13 uses an *oracle* feature built from future returns. Its portfolios are not investable. They only show how the DFL–PTO comparison changes as predictability rises, and must not be read as achievable performance.
- **Universe.** It consists of current index members, which causes survivorship and look-ahead bias.
- **Benchmark.** It is the NIFTY 50 price index, not the total-return index.
- **Execution.** Trades are assumed at the Friday close.
- **Further limitations.** See the paper.

## Licence
The code and the generated results written by the authors are released under the MIT licence (`LICENSE`). The licence does not cover third-party market data, which are not included; see `data/README.md`.

## Citation
See `CITATION.cff`. Full citation details will be added after the review process.
