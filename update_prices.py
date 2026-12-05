"""
update_prices.py — nightly price refresh for the GitHub Action (no LSEG needed).
Appends the latest daily closes from Yahoo Finance to data/prices.csv, keyed by LSEG RIC.
The LSEG seed (pull_lseg.py) stays the source of history; Yahoo only fills new days.
"""
import os
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

ipos = pd.read_csv(os.path.join(DATA, "ipos.csv"))
px = pd.read_csv(os.path.join(DATA, "prices.csv"), index_col=0, parse_dates=True).sort_index()

ric_to_yf = {"QQQ.O": "QQQ", "IWM": "IWM"}
for _, r in ipos.iterrows():
    t = str(r["ticker"]) if pd.notna(r.get("ticker")) else str(r["ric"]).split(".")[0]
    ric_to_yf[r["ric"]] = t.replace(".", "-")

start = (px.index.max() - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
tickers = sorted(set(ric_to_yf.values()))
raw = yf.download(tickers, start=start, auto_adjust=False, progress=False, threads=True)
close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})

new = pd.DataFrame(index=close.index)
for ric, t in ric_to_yf.items():
    if t in close.columns:
        new[ric] = close[t]
new.index = pd.to_datetime(new.index).tz_localize(None).normalize()
new = new.dropna(how="all")

merged = new.combine_first(px)          # new Yahoo values win on overlapping days
merged = merged[~merged.index.duplicated(keep="last")].sort_index()
merged.index.name = "Date"
merged.to_csv(os.path.join(DATA, "prices.csv"), date_format="%Y-%m-%d")
print(f"prices.csv: {len(merged)} days, last {merged.index.max().date()}, {new.shape[1]} series refreshed")
