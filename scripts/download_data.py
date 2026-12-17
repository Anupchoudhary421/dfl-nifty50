"""Download the daily price data used by the notebook from Yahoo Finance (via yfinance).

The raw prices are not included in this repository because Yahoo's terms of service do not
permit redistribution. This script makes the same request as Section 1 of the notebook and
writes notebooks/prices_raw.csv, which the notebook then uses instead of downloading again.

Yahoo revises adjusted prices retroactively (dividends, splits, corporate actions), so a fresh
download can differ slightly from the file used for the paper (downloaded 9 Dec 2026). The
script prints the SHA-256 of the new file; it matches the frozen file only if Yahoo's data
are unchanged. Use of the data is subject to Yahoo's terms; please check them before use.

Usage:  python scripts/download_data.py
"""
import hashlib, pathlib
import yfinance as yf

FROZEN_SHA256 = "fa22c54ffc677876a88c2525dc5801dda6a83cb36dfe7fb7cc8ebf46008e26ce"
START, END = "2009-01-01", "2026-12-01"
# Same ticker list as the notebook (current NIFTY 50 constituents); the notebook keeps the 45 that trade since Jan 2009.
TICKERS = ("ADANIENT ADANIPORTS APOLLOHOSP ASIANPAINT AXISBANK BAJAJ-AUTO BAJFINANCE BAJAJFINSV BEL BHARTIARTL "
           "CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM HCLTECH HDFCBANK HDFCLIFE HEROMOTOCO HINDALCO "
           "HINDUNILVR ICICIBANK INDUSINDBK INFY ITC JIOFIN JSWSTEEL KOTAKBANK LT M&M MARUTI NESTLEIND NTPC ONGC "
           "POWERGRID RELIANCE SBILIFE SHRIRAMFIN SBIN SUNPHARMA TCS TATACONSUM TMPV TATASTEEL TECHM TITAN TRENT "
           "ULTRACEMCO WIPRO INDIGO MAXHEALTH").split()

out = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "prices_raw.csv"
px = yf.download([t + ".NS" for t in TICKERS] + ["^NSEI"], start=START, end=END,
                 auto_adjust=True, progress=False, threads=False)["Close"]
px.to_csv(out)
sha = hashlib.sha256(out.read_bytes()).hexdigest()
print(f"wrote {out} ({px.shape[0]} days x {px.shape[1]} series)")
print("SHA-256:", sha)
print("identical to the file used for the paper" if sha == FROZEN_SHA256 else
      "differs from the file used for the paper (expected if Yahoo has revised its data); results may differ slightly")
