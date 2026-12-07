"""
update_prices.py — nightly price refresh for the GitHub Action (no LSEG needed).
Appends the latest daily closes from Yahoo Finance to data/prices.csv, keyed by LSEG RIC.
The LSEG seed (pull_lseg.py) stays the source of history; Yahoo only fills new days.
"""
import os
import pandas as pd
import yfinance as yf
import exchange_calendars as xcals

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
# Daily bars may include today's unfinished session. Admit closed sessions only.
now = pd.Timestamp.now(tz="UTC")
calendar = xcals.get_calendar("XNYS", start=now.date() - pd.Timedelta(days=20),
                             end=now.date() + pd.Timedelta(days=1))
closed = calendar.schedule[calendar.schedule["close"] <= now - pd.Timedelta(minutes=10)]
if closed.empty:
    raise RuntimeError("No completed exchange session available")
last_closed = closed.index[-1].tz_localize(None)
end = (last_closed + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False, threads=True)
close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]].rename(columns={"Close": tickers[0]})

if close.empty or close.dropna(how="all").empty:
    raise RuntimeError("Yahoo returned no usable closing prices")

new = pd.DataFrame(index=close.index)
for ric, t in ric_to_yf.items():
    if t in close.columns:
        new[ric] = close[t]
new.index = pd.to_datetime(new.index).tz_localize(None).normalize()
new = new.dropna(how="all")

merged = px.combine_first(new)          # Preserve stored LSEG history on overlap
merged = merged[~merged.index.duplicated(keep="last")].sort_index()
merged.index.name = "Date"
merged.to_csv(os.path.join(DATA, "prices.csv"), date_format="%Y-%m-%d")
print(f"prices.csv: {len(merged)} days, last {merged.index.max().date()}, {new.shape[1]} series refreshed")

# Volume is refreshed too; never replace existing source observations.
volume = raw["Volume"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Volume"]].rename(columns={"Volume": tickers[0]})
vnew = pd.DataFrame(index=volume.index)
for ric, ticker in ric_to_yf.items():
    if ticker in volume.columns:
        vnew[ric] = volume[ticker]
vnew.index = pd.to_datetime(vnew.index).tz_localize(None).normalize()
vpath = os.path.join(DATA, "volume.csv")
vold = pd.read_csv(vpath, index_col=0, parse_dates=True) if os.path.exists(vpath) else pd.DataFrame()
vm = vold.combine_first(vnew).sort_index().dropna(how="all")
vm.index.name = "Date"
vm.to_csv(vpath, date_format="%Y-%m-%d")
