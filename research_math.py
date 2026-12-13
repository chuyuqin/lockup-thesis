"""Price-based, fixed-share accounting. Cash earns zero; financing excluded."""
import numpy as np
import pandas as pd


def fixed_share_trade(stock, hedge, entry, end, beta, fee, borrow, completed=True):
    s, q = stock.iloc[entry:end+1], hedge.iloc[entry:end+1]
    if len(s) < 1 or s.isna().any() or q.isna().any() or (s <= 0).any() or (q <= 0).any():
        return None
    sr, qr = s / s.iloc[0], q / q.iloc[0]
    gross = float(sr.iloc[-1] - 1 - beta * (qr.iloc[-1] - 1))
    costs = fee * (1 + beta) + borrow / 252 * beta * float(qr.iloc[1:].sum())
    if completed:
        costs += fee * (sr.iloc[-1] + beta * qr.iloc[-1])
    return gross, gross - costs


def calendar_sharpe(returns):
    r = returns.dropna()
    return float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 20 and r.std() > 0 else None


def drawdown(nav):
    e = pd.concat([pd.Series([1.0]), pd.Series(nav.to_numpy())], ignore_index=True)
    return float((e / e.cummax() - 1).min())


def simulate_portfolio(px, trades, hedge, fee, borrow, slots=10, allocation_fraction=None):
    """Enter at close; reserve one sleeve per trade, no within-trade rebalancing.

    Ten slots; each entry's stock notional is 1/10 current NAV. Simultaneous
    entries share the same sizing NAV. Exits free slots before same-close entries.
    A separate no-cost ledger generates the gross comparison.
    """
    if type(slots) is not int or slots < 1:
        raise ValueError("Slots must be a positive integer")
    allocation = 1 / slots if allocation_fraction is None else allocation_fraction
    if slots < 1 or not 0 < allocation <= 1 or slots * allocation > 1:
        raise ValueError("Invalid allocation or slot count")
    if px.empty:
        return pd.DataFrame(columns=["gross", "net", "n"])
    nav, gross_nav, positions, rows = 1.0, 1.0, [], []
    by_entry = {}
    for t in sorted(trades, key=lambda t: (t["entry"], t["eid"])):
        by_entry.setdefault(t["entry"], []).append(t)
    for day in px.index:
        keep = []
        for t in positions:
            sp, qp = px.at[day, t["ric"]], px.at[day, hedge]
            if not np.isfinite(sp) or not np.isfinite(qp):
                raise ValueError(f"Missing held price: {t['ric']} on {day}")
            delta = (sp - t["last_s"]) / t["start_s"] - t["beta"] * (qp - t["last_q"]) / t["start_q"]
            nav += t["capital"] * delta
            gross_nav += t["gross_capital"] * delta
            nav -= t["capital"] * t["beta"] * qp / t["start_q"] * borrow / 252
            t["last_s"], t["last_q"] = sp, qp
            if day >= t["exit"]:
                nav -= fee * t["capital"] * (sp/t["start_s"] + t["beta"] * qp/t["start_q"])
            else:
                keep.append(t)
        positions = keep
        size, gross_size = nav * allocation, gross_nav * allocation
        for trade in by_entry.get(day, []):
            if len(positions) >= slots:
                continue
            s, q = px.at[day, trade["ric"]], px.at[day, hedge]
            if not np.isfinite(s) or not np.isfinite(q) or min(s, q) <= 0:
                continue
            t = dict(trade, capital=size, gross_capital=gross_size,
                     start_s=s, start_q=q, last_s=s, last_q=q)
            nav -= fee * size * (1 + t["beta"])
            positions.append(t)
        rows.append(dict(d=day, gross=gross_nav, net=nav, n=len(positions)))
    return pd.DataFrame(rows).set_index("d")
