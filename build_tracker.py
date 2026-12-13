"""
build_tracker.py — turns data/ipos.csv + data/prices.csv into docs/data/tracker.json

Thesis: the market over-anticipates lockup supply (prices sag in the weeks before the unlock),
then rebounds when the unlock passes ("relief rally").
Strategy rule (trade group = IPOs NOT in Nasdaq-100 / S&P 500):
  * day 0 = first trading day on/after the lockup expiry
  * BUY at the close of day -2, SELL at the close of day +2  -> earns days -1..+2
  * hedge: short beta x QQQ (beta from post-IPO daily returns before entry)
  * costs: COST_BPS per side on each leg; no IPO borrow needed (long the IPO); QQQ borrow is an assumed allowance
Comparison group = current Nasdaq-100 / S&P 500 members; no causal index-flow inference.
"""
import os
import json
import datetime as dt
import numpy as np
import pandas as pd
import exchange_calendars as xcals
from research_math import fixed_share_trade, simulate_portfolio, calendar_sharpe, drawdown

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "docs", "data")
os.makedirs(OUT, exist_ok=True)

INCEPTION = pd.Timestamp("2026-12-04")
HEDGE = "QQQ.O"
SETTINGS = json.load(open(os.path.join(HERE, "strategy_config.json")))
ENTRY, EXIT = SETTINGS["entry_session_offset"], SETTINGS["exit_session_offset"]              # entry close, exit close (relative to day 0)
SIDE = 1                         # +1 = long the IPO, short beta x QQQ
WIN = list(range(-40, 11))       # event-time window shown in the chart
SAG = (-60, -16)                 # pre-unlock "over-anticipation" window
LOCKUP_DAYS = 180
BORROW_ANNUAL = SETTINGS["qqq_borrow_annual"]              # QQQ borrow assumption; annual fee on hedge dollars
COST_BPS = SETTINGS["cost_bps_per_side"]                    # per side, per leg
BETA_DEFAULT, BETA_MIN, BETA_MAX = 1.5, 0.5, 2.5
SLOTS = SETTINGS["portfolio_slots"]
ALLOCATION = SETTINGS["stock_nav_per_entry"]
if SETTINGS["execution_reference"] != "close":
    raise ValueError("Research accounting currently supports close-to-close execution only")
if ENTRY >= 0 or EXIT <= 0 or SLOTS < 1 or not 0 < ALLOCATION <= 1 or SLOTS * ALLOCATION > 1:
    raise ValueError("Invalid timing, allocation or capacity settings")

# ---------------- load ----------------
ipos = pd.read_csv(os.path.join(DATA, "ipos.csv"))
if "lockup_date" not in ipos.columns:
    ipos["lockup_date"] = None
ipos["lockup_date"] = ipos["lockup_date"].astype(object)
ov_path = os.path.join(DATA, "overrides.csv")
if os.path.exists(ov_path):            # manual fixes: ric,lockup_date,in_index,exclude,note
    ov = pd.read_csv(ov_path)
    for _, o in ov.iterrows():
        m = ipos["ric"] == o["ric"]
        if pd.notna(o.get("lockup_date")):
            ipos.loc[m, "lockup_date"] = o["lockup_date"]
        if pd.notna(o.get("in_index")):
            ipos.loc[m, "in_ndx"] = int(o["in_index"])
        if pd.notna(o.get("exclude")) and int(o["exclude"]) == 1:
            ipos = ipos[~m]

px = pd.read_csv(os.path.join(DATA, "prices.csv"), index_col=0, parse_dates=True).sort_index()
px = px[~px.index.duplicated(keep="last")]
rets = px.pct_change(fill_method=None)
vol_path = os.path.join(DATA, "volume.csv")
vol = pd.read_csv(vol_path, index_col=0, parse_dates=True).sort_index() if os.path.exists(vol_path) else None
calendar = xcals.get_calendar("XNYS", start=px.index.min(), end=px.index.max() + pd.Timedelta(days=550))
sessions = calendar.sessions.tz_localize(None)
px = px.reindex(sessions[(sessions >= px.index.min()) & (sessions <= px.index.max())])
rets = px.pct_change(fill_method=None)
days = px.index
last_day = days[-1]
# Exchange sessions include holidays and future entry/exit offsets.
days_all = sessions[sessions >= days[0]]
q = rets[HEDGE]


def iso(d):
    return None if d is None or pd.isna(d) else pd.Timestamp(d).strftime("%Y-%m-%d")


def clean(x):
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), 6)
    return x


# ---------------- per-event work ----------------
events, upcoming, portfolio_trades = [], [], []

for _, r in ipos.iterrows():
    ric = r["ric"]
    ipo_d = pd.Timestamp(r["ipo_date"])
    lk_given = pd.notna(r.get("lockup_date")) and str(r.get("lockup_date")) not in ("", "NaT")
    lk = pd.Timestamp(r["lockup_date"]) if lk_given else ipo_d + pd.Timedelta(days=LOCKUP_DAYS)
    in_index = int(r.get("in_ndx", 0) or 0) or int(r.get("in_spx", 0) or 0)
    so, fl = r.get("shares_out"), r.get("float_shares")
    locked = (so - fl) if (pd.notna(so) and pd.notna(fl) and so > fl) else np.nan
    lock_float = locked / fl if pd.notna(locked) and fl > 0 else np.nan
    group = "control" if in_index else "trade"
    base = dict(ric=ric, ticker=r.get("ticker"), name=r.get("name"), group=group,
                ipo_date=iso(ipo_d), unlock_date=iso(lk),
                lockup_source="manual override" if lk_given else "180-day rule (verify)",
                lock_float=clean(lock_float))

    i0 = days_all.searchsorted(lk)
    if i0 + ENTRY < 1:
        continue
    adv_ratio = np.nan
    if vol is not None and ric in vol.columns and pd.notna(locked):
        vref = min(i0 + ENTRY, len(days) - 1)
        adv = vol[ric].reindex(days).iloc[max(0, vref - 19):vref + 1].mean()
        adv_ratio = locked / adv if adv and adv > 0 else np.nan
    base["lock_adv_days"] = clean(adv_ratio)
    if lk > last_day:
        upcoming.append({**base, "entry_date": iso(days_all[i0 + ENTRY]),
                         "bdays_to_unlock": int(i0 - (len(days) - 1)),
                         "position": ("open" if i0 + ENTRY < len(days) - 1 else
                                      "enter today" if i0 + ENTRY == len(days) - 1 else "waiting")})
        if i0 + ENTRY >= len(days) - 1:
            continue
    if ric not in px.columns:
        continue
    s = rets[ric]

    # beta on post-IPO data before entry (skip first 5 trading days of IPO noise)
    first_valid = s.first_valid_index()
    if first_valid is None:
        continue
    est = pd.concat([s, q], axis=1).iloc[days.get_loc(first_valid) + 5: i0 + ENTRY].dropna()
    if len(est) >= 30:
        b = np.cov(est.iloc[:, 0], est.iloc[:, 1])[0, 1] / est.iloc[:, 1].var()
        beta = float(np.clip(b, BETA_MIN, BETA_MAX))
    else:
        beta = BETA_DEFAULT
    ex = s - beta * q

    # event-time cumulative excess return, anchored at the close before the window starts
    path = {}
    cum = 0.0
    for k in WIN:
        j = i0 + k
        if j < 0 or j >= len(days):
            break
        v = ex.iloc[j]
        if pd.isna(v):
            cum = np.nan
        cum = cum + v if pd.notna(cum) else np.nan
        path[k] = cum

    def win_sum(a, b):
        if i0 + a < 0 or i0 + b >= len(days):
            return np.nan
        window = ex.iloc[i0 + a:i0 + b + 1]
        return float(window.sum()) if window.notna().all() else np.nan
    sag, pop = win_sum(*SAG), win_sum(-1, 2)

    # Fixed shares on both legs; entry and exit costs scale with traded dollars.
    eid = f"{ric}|{iso(lk)}"
    entry_idx, exit_idx = i0 + ENTRY, min(i0 + EXIT, len(days) - 1)
    completed = i0 + EXIT < len(days)
    result = fixed_share_trade(px[ric], px[HEDGE], entry_idx, exit_idx, beta,
                               COST_BPS / 1e4, BORROW_ANNUAL, completed)
    if result is None:
        continue  # Missing prices are not zero returns.
    gross, net = result
    portfolio_trades.append(dict(eid=eid, ric=ric, entry=days[entry_idx],
                                 exit=days_all[i0 + EXIT], beta=beta,
                                 group=group, confirmed=bool(lk_given)))
    events.append({**base, "day0": iso(days_all[i0]), "beta": round(beta, 2),
                   "path": {str(k): clean(v) for k, v in path.items()},
                   "car_to_day0": clean(path.get(0, np.nan)), "sag": clean(sag), "pop": clean(pop),
                   "trade_gross": clean(gross), "trade_net": clean(net),
                   "status": "closed" if completed else "open",
                   "post_inception": bool(lk_given and days_all[i0 + ENTRY] >= INCEPTION)})

ev = pd.DataFrame(events)


# ---------------- event-time averages ----------------
def avg_path(group):
    if ev.empty:
        return {}, 0
    g = ev[ev.group == group]
    rows = pd.DataFrame([e for e in g["path"]]) if len(g) else pd.DataFrame()
    if rows.empty:
        return {}, 0
    rows = rows.astype(float).reindex(columns=[str(k) for k in WIN]).dropna()
    return {k: clean(rows[k].mean()) for k in rows.columns}, int(rows["0"].notna().sum()) if "0" in rows else 0


avg_trade, n_trade = avg_path("trade")
avg_ctrl, n_ctrl = avg_path("control")

# split trade group by unlock size (locked shares / float), median split
size_med = None
avg_big, avg_small, n_big, n_small = {}, {}, 0, 0
if not ev.empty and ev["lock_float"].notna().sum() >= 4:
    tg = ev[(ev.group == "trade") & ev.lock_float.notna()]
    size_med = float(tg.lock_float.median())
    ev["size"] = np.where(ev.lock_float > size_med, "big", "small")
    ev.loc[ev.lock_float.isna() | (ev.group != "trade"), "size"] = None
    def avg_of(mask):
        g = ev[mask]
        rows = pd.DataFrame(list(g["path"])).astype(float).reindex(columns=[str(k) for k in WIN]).dropna() if len(g) else pd.DataFrame()
        if rows.empty:
            return {}, 0
        return {k: clean(rows[k].mean()) for k in rows.columns}, int(rows["0"].notna().sum()) if "0" in rows else 0
    avg_big, n_big = avg_of(ev["size"] == "big")
    avg_small, n_small = avg_of(ev["size"] == "small")

# ---------------- strategy equity curve ----------------
# Ten independent sleeves: each entry uses 10% of then-current NAV; hold shares fixed.
research = [t for t in portfolio_trades if t["group"] == "trade"]
port = simulate_portfolio(px, research, HEDGE, COST_BPS / 1e4, BORROW_ANNUAL, slots=SLOTS, allocation_fraction=ALLOCATION)
# Forward paper trading requires an explicitly supplied date and a post-freeze entry.
forward = [t for t in research if t["confirmed"] and t["entry"] >= INCEPTION]
post = simulate_portfolio(px.loc[px.index >= INCEPTION], forward, HEDGE,
                          COST_BPS / 1e4, BORROW_ANNUAL, slots=SLOTS, allocation_fraction=ALLOCATION)
eq = [{"d": iso(d), "gross": clean(r.gross), "net": clean(r.net), "n": int(r.n)}
      for d, r in port.iterrows()]
pre = port[port.index <= INCEPTION]
pre_r = pre.net.pct_change().fillna(0)
stats = {"sharpe_net_pre": calendar_sharpe(pre_r),
         "sharpe_net_post": calendar_sharpe(post.net.pct_change().fillna(0)),
         "ann_vol_net": clean(pre_r.std() * np.sqrt(252)),
         "post_return_net": clean(post.net.iloc[-1] - 1) if len(forward) and len(post) else None,
         "post_days_below_cash": 0}
dd_post = None
if forward and len(post):
    dd_post = clean(drawdown(post.net))
    stats["post_days_below_cash"] = int((post.net < 1).astype(int).iloc[::-1].cumprod().sum())
closed = ev[(ev.status == "closed") & (ev.group == "trade")] if not ev.empty else pd.DataFrame()
if len(closed):
    stats.update(
        n_closed_trades=int(len(closed)),
        avg_trade_gross=clean(closed.trade_gross.mean()),
        avg_trade_net=clean(closed.trade_net.mean()),
        hit_rate_net=clean((closed.trade_net > 0).mean()),
        trade_std=clean(closed.trade_net.std()),
    )

# large-unlock-only version of the trade (the size-conditioned rule)
if len(closed) and "size" in closed.columns:
    cb = closed[closed["size"] == "big"]
    if len(cb):
        stats.update(big_n=int(len(cb)), big_avg_gross=clean(cb.trade_gross.mean()),
                     big_avg_net=clean(cb.trade_net.mean()), big_hit_net=clean((cb.trade_net > 0).mean()))

# ---------------- wrong-if checks ----------------
w1_val = w1_n = None
if len(closed):
    last20 = closed[closed.post_inception].sort_values("day0").tail(20)
    w1_n = int(last20["pop"].notna().sum())
    w1_val = clean(last20["pop"].mean()) if w1_n >= 20 else None
w2_val = w2_n = None
if len(closed) and closed[["sag", "pop"]].dropna().shape[0] >= 10:
    sp = closed[closed.post_inception][["sag", "pop"]].dropna()
    w2_n = int(len(sp))
    w2_val = clean(sp["sag"].rank().corr(sp["pop"].rank())) if w2_n >= 20 else None
w3_dd = dd_post
w3_streak = stats.get("post_days_below_cash", 0)
wrong_if = [
    {"id": 1, "kind": "effect",
     "rule": "The relief rally disappears: average beta-adjusted return from day -1 to +2 over the last 20 unlocks is zero or negative",
     "value": w1_val, "extra": w1_n, "threshold": "<= 0",
     "status": "n/a" if w1_val is None else ("BROKEN" if w1_val <= 0 else "holding")},
    {"id": 2, "kind": "mechanism",
     "rule": "Over-anticipation stops explaining the pop: a bigger pre-unlock sag (day -60 to -16) no longer predicts a bigger pop (rank correlation >= 0)",
     "value": w2_val, "extra": w2_n, "threshold": ">= 0",
     "status": "n/a" if w2_val is None else ("BROKEN" if w2_val >= 0 else "holding")},
    {"id": 3, "kind": "risk control",
     "rule": "Net equity curve trails cash for 20 straight trading days, or falls 10% from its post-inception peak",
     "value": w3_dd, "extra": w3_streak, "threshold": "<= -10% or >= 20 days",
     "status": "n/a" if w3_dd is None else ("BROKEN" if (w3_dd <= -0.10 or w3_streak >= 20) else "holding")},
]

# sag terciles -> pop (mechanism chart data)
sag_bins = []
if len(closed) and closed[["sag", "pop"]].dropna().shape[0] >= 9:
    sp = closed[["sag", "pop"]].dropna().copy()
    sp["t"] = pd.qcut(sp["sag"], 3, labels=["Biggest sag", "Middle", "Smallest sag / rise"])
    for t, g in sp.groupby("t", observed=True):
        sag_bins.append({"label": str(t), "sag": clean(g["sag"].mean()), "pop_mean": clean(g["pop"].mean()),
                         "pop_median": clean(g["pop"].median()), "n": int(len(g))})
if len(closed):
    stats.update(avg_sag=clean(closed["sag"].mean()), avg_pop=clean(closed["pop"].mean()),
                 med_pop=clean(closed["pop"].median()), pop_pos=clean((closed["pop"] > 0).mean()))

# ---------------- write ----------------
recent = (ev.sort_values("day0", ascending=False).head(60)
          .drop(columns=["path"]).to_dict("records")) if not ev.empty else []
recent = [{k: clean(v) for k, v in e.items()} for e in recent]
upcoming = sorted(upcoming, key=lambda x: x["unlock_date"])[:40]
active_now = [e for e in recent if e.get("status") == "open" and e.get("group") == "trade"]

out = {
    "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    "last_price_date": iso(last_day),
    "inception": iso(INCEPTION),
    "params": {"portfolio_slots": SLOTS, "stock_nav_per_entry": ALLOCATION, "cash_rate": 0.0, "financing_rate": 0.0, "entry": ENTRY, "exit": EXIT, "borrow": BORROW_ANNUAL, "cost_bps": COST_BPS, "hedge": HEDGE, "side": SIDE},
    "counts": {"universe": int(len(ipos)), "events_trade": int(len(closed)), "events_control": n_ctrl, "event_chart_sample": n_trade,
               "upcoming": len(upcoming), "estimated_closed": int((closed.lockup_source == "180-day rule (verify)").sum())},
    "avg_path": {"trade": avg_trade, "control": avg_ctrl, "big": avg_big, "small": avg_small},
    "size": {"median_lock_float": clean(size_med) if size_med is not None else None, "n_big": n_big, "n_small": n_small},
    "equity": eq,
    "paper_equity": [{"d": iso(d), "net": clean(r.net), "n": int(r.n)} for d, r in post.iterrows()],
    "stats": stats,
    "wrong_if": wrong_if,
    "sag_bins": sag_bins,
    "recent": recent,
    "active": active_now,
    "upcoming": upcoming,
}
with open(os.path.join(OUT, "tracker.json"), "w") as f:
    json.dump(out, f, indent=1, default=str, allow_nan=False)
print(f"tracker.json written: {n_trade} trade events, {n_ctrl} control, {len(upcoming)} upcoming, "
      f"last price {iso(last_day)}")
