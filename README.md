# Buying the Bounce After IPO Lockups

[Website](https://chuyuqin.github.io/lockup-thesis/) · FINTECH 535 research tracker.

## Reproduce

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python build_tracker.py
python -m http.server 8000 --directory docs
```

Open http://localhost:8000. GitHub Pages publishes the docs artifact through Actions.
The repository stores source inputs, the accounting code, and generated tracker JSON.

## Daily updates

The GitHub Action runs at 22:37 UTC on weekdays (17:37 EST / 18:37 EDT).
It fills new/missing Yahoo closes and volumes, preserves stored source observations,
runs accounting tests, rebuilds/commits the tracker, and explicitly deploys the docs
artifact to GitHub Pages. Manual runs and pushes changing docs or the nightly workflow
also run this pipeline. Unfinished daily bars are excluded (10-minute close buffer). New IPOs require a manual LSEG
refresh with Workspace open, `pip install lseg-data`, then `python pull_lseg.py`.
Review and commit a refreshed universe deliberately: current screening/membership can
change historical sample composition. Preserve the original inputs in Git before refreshing.

## Event inputs

`data/overrides.csv`: ric, lockup_date, in_index, exclude, note.
Enter a prospectus-confirmed release date and its source URL in note before the entry
session. IPO +180 days is a research calendar estimate, not a confirmed release.
Supply estimates require release-specific share counts and historical floats; current
nonfloat holdings are only an ownership proxy. Do not use them as unlocked share counts.

## Accounting and forward rule

Entry close -2, exit close +2; NYSE exchange sessions. Each leg holds fixed shares.
The IPO receives 10% of entry-time NAV; at most ten positions, ties sorted by event ID.
The QQQ short starts at beta times IPO notional. Historical trade statistics cover all
valid research events; the portfolio skips entries when its ten slots are occupied.
Fees: 10 bps of each actual entry/exit leg notional; QQQ borrow allowance 0.30%/year,
252 sessions. Cash and financing assumed zero. Price P&L excludes explicit dividend
cash flows; provider corporate-action consistency needs checking before real trading.
Beta: pre-entry observations, skip five initial available sessions; 30 paired returns
minimum, clipped [0.5,2.5], fallback 1.5. Event study is arithmetic cumulative abnormal
return, distinct from fixed-share P&L. Event lines use balanced complete windows.
Sharpe includes every exchange session including idle cash days.

Forward inception is December 4, 2026. Only explicitly dated events whose entry is on
or after inception can enter the paper simulation. No pre-inception positions carry in.
Effect/mechanism conditions wait for 20 completed eligible forward events. Paper
history is recomputed from inputs, so date/universe revisions must be versioned and
must not be presented as an immutable execution log. The code does not place orders.

## Research limits to resolve

95/96 original completed events use estimated dates. Current market-cap screening,
active-listing selection and current membership are not point-in-time eligibility.
The nonfloat ratio is not event release size. Earnings and liquidity confounds have
not been isolated. Neither historical pattern nor a 50% sensitivity haircut establishes
expected alpha. Verify event dates, historical eligibility, corporate actions, execution
and fees, and test a distinct IPO cohort before treating this as a validated strategy.

## Strategy settings and course-server handoff

`strategy_config.json` exposes the timing, allocation, position limit and costs. Default settings preserve the existing strategy. The allocation fraction and maximum positions can be changed separately.

Run `python server_handoff.py` for a read-only compatibility report. See [integration/README.md](integration/README.md) for the instructor’s actual Sanji contract and remaining prerequisites. Website automation is complete; course-server order execution is not activated.
