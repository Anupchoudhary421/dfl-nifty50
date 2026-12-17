# Data

No market data are included in this repository.

The study uses daily adjusted closing prices of current NIFTY 50 constituents and the NIFTY 50 price index (`^NSEI`), 1 Jan 2009 to 30 Nov 2026, downloaded from Yahoo Finance with `yfinance` on 9 Dec 2026. Yahoo's terms of service do not allow these data to be redistributed, and NIFTY index data are proprietary to NSE Indices Ltd. The file is therefore not published. The weekly stock and index return series, and the portfolio weight matrices (from which stock returns could be reconstructed), are also left out of the saved result files.

To obtain the data, run

    python scripts/download_data.py

This writes `notebooks/prices_raw.csv`. The notebook also downloads the data by itself if that file is missing.

| Item | Value |
|---|---|
| File used for the paper | `prices_raw.csv`, a date column plus 54 series (53 stock tickers and `^NSEI`), daily |
| SHA-256 of that file | `fa22c54ffc677876a88c2525dc5801dda6a83cb36dfe7fb7cc8ebf46008e26ce` |
| Stocks used | the 45 tickers with prices before 1 Feb 2009; they are listed in `results/summary.json` |

Yahoo revises adjusted prices after the fact, for dividends, splits and corporate actions. A new download may therefore not match this checksum, and results computed from it can differ slightly from the paper. All published numbers can still be checked without the data, using `scripts/verify_results.py` and the saved series in `results/series/`.
