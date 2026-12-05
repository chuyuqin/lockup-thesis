"""
pull_lseg.py — one-time / weekly seed from LSEG Workspace (must be open and signed in).

Writes:
  data/ipos.csv    US IPOs since 2025-05-01 with market cap >= $500M, plus index-membership flags
  data/prices.csv  daily closes (wide: Date x RIC) for those IPOs + QQQ + IWM
  data/volume.csv  daily share volume, same layout

Run:  cd ~/Strategies/lockup-thesis && python pull_lseg.py
Needs: pip install lseg-data pandas   (refinitiv-data also works)
"""
import os
import datetime as dt
import pandas as pd

try:
    import lseg.data as ld
except ImportError:
    import refinitiv.data as ld

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)

START = "2025-05-01"
END = dt.date.today().isoformat()
BENCH = ["QQQ.O", "IWM"]

print("Opening LSEG desktop session ...")
ld.open_session()

# ---------- 1. IPO universe ----------
screen = (
    "SCREEN(U(IN(Equity(active,public,primary))),"
    'IN(TR.ExchangeMarketIdCode,"XNAS","XNGS","XNMS","XNCM","XNYS","XASE"),'
    f"BETWEEN(TR.IPODate,{START.replace('-', '')},{END.replace('-', '')}),"
    "TR.CompanyMarketCap>=500000000, CURN=USD)"
)
fields = ["TR.TickerSymbol", "TR.CommonName", "TR.IPODate",
          "TR.CompanyMarketCap", "TR.TRBCEconomicSector"]
ipos = ld.get_data(screen, fields)
ipos.columns = ["ric", "ticker", "name", "ipo_date", "mktcap", "sector"]

# float / share data (current values) -> used for unlock-size ratios
for fld, col in [("TR.SharesOutstanding", "shares_out"), ("TR.FreeFloat", "float_shares"),
                 ("TR.FreeFloatPct", "float_pct")]:
    try:
        f = ld.get_data(list(ipos["ric"]), [fld])
        f.columns = ["ric", col]
        ipos = ipos.merge(f, on="ric", how="left")
        print(f"  {fld}: {f[col].notna().sum()} values")
    except Exception as e:
        print(f"  ({fld} not available: {str(e)[:80]})")
ipos["ipo_date"] = pd.to_datetime(ipos["ipo_date"]).dt.date
# drop SPACs, ETFs and listed funds (no lockups); spin-offs are excluded via data/overrides.csv
ipos = ipos[~ipos["name"].str.contains(
    r"Acquisition|SPAC|Capital Corp| ETF|Fund|Trust Inc|Investment Corp|Finance Corp|Pershing Square USA",
    case=False, na=False)]
ipos = ipos[~ipos["ric"].str.endswith(".P")]
print(f"IPO universe: {len(ipos)} names")

# lockup expiry: try a few LSEG field names; fall back to the 180-day rule in build_tracker.py
ipos["lockup_date"] = pd.NaT
for fld in ["TR.IPOLockupExpirationDate", "TR.LockupExpirationDate", "TR.NILockupExpirationDate"]:
    try:
        lk = ld.get_data(list(ipos["ric"]), [fld])
        lk.columns = ["ric", "lk"]
        lk["lk"] = pd.to_datetime(lk["lk"], errors="coerce")
        if lk["lk"].notna().sum() > 0:
            ipos = ipos.drop(columns="lockup_date").merge(
                lk.rename(columns={"lk": "lockup_date"}), on="ric", how="left")
            print(f"Lockup dates from {fld}: {lk['lk'].notna().sum()} found")
            break
    except Exception as e:
        print(f"  ({fld} not available: {str(e)[:80]})")


# ---------- 2. index membership (fast-entry Nasdaq-100 / S&P 500) ----------
def members(chain):
    try:
        d = ld.get_data(chain, ["TR.CommonName"])
        return set(d.iloc[:, 0])
    except Exception as e:
        print(f"  warn: could not read {chain}: {str(e)[:80]}")
        return set()


ndx, spx = members("0#.NDX"), members("0#.SPX")
ipos["in_ndx"] = ipos["ric"].isin(ndx).astype(int)
ipos["in_spx"] = ipos["ric"].isin(spx).astype(int)
ipos.to_csv(os.path.join(OUT, "ipos.csv"), index=False)
print(f"Index members among IPOs: NDX={ipos.in_ndx.sum()}  SPX={ipos.in_spx.sum()}")


# ---------- 3. daily closes ----------
def to_wide(h, chunk):
    if isinstance(h.columns, pd.MultiIndex):
        lvl = 0 if set(h.columns.get_level_values(0)) & set(chunk) else 1
        h = h.copy()
        h.columns = h.columns.get_level_values(lvl)
    elif len(chunk) == 1:
        h.columns = [chunk[0]]
    return h


rics = BENCH + list(ipos["ric"])
frames = []
for i in range(0, len(rics), 40):
    chunk = rics[i:i + 40]
    h = None
    for fld in (["TR.PriceClose"], ["TRDPRC_1"]):
        try:
            h = ld.get_history(universe=chunk, fields=fld, interval="daily", start=START, end=END)
            break
        except Exception as e:
            print(f"  retry chunk {i} with other field ({str(e)[:60]})")
    if h is not None:
        frames.append(to_wide(h, chunk))
    print(f"  prices {min(i + 40, len(rics))}/{len(rics)}")

px = pd.concat(frames, axis=1)
px = px.loc[:, ~px.columns.duplicated()]
px.index = pd.to_datetime(px.index).date
px.index.name = "Date"
px = px.apply(pd.to_numeric, errors="coerce").sort_index()
px.to_csv(os.path.join(OUT, "prices.csv"))
print(f"Saved prices: {px.shape[0]} days x {px.shape[1]} series -> data/prices.csv")

# ---------- 4. daily share volume (for unlock / average-daily-volume ratios) ----------
vframes = []
for i in range(0, len(rics), 40):
    chunk = rics[i:i + 40]
    for fld in (["TR.Volume"], ["ACVOL_UNS"]):
        try:
            h = ld.get_history(universe=chunk, fields=fld, interval="daily", start=START, end=END)
            vframes.append(to_wide(h, chunk))
            break
        except Exception as e:
            print(f"  volume retry chunk {i} ({str(e)[:60]})")
    print(f"  volume {min(i + 40, len(rics))}/{len(rics)}")
if vframes:
    vol = pd.concat(vframes, axis=1)
    vol = vol.loc[:, ~vol.columns.duplicated()]
    vol.index = pd.to_datetime(vol.index).date
    vol.index.name = "Date"
    vol.apply(pd.to_numeric, errors="coerce").sort_index().to_csv(os.path.join(OUT, "volume.csv"))
    print("Saved data/volume.csv")

ld.close_session()
print("Done.")
