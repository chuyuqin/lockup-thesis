# The Unlock Relief Rally — IPO lockup thesis tracker

Live page: `docs/index.html` (served by GitHub Pages from `/docs`).

## One-time setup
1. With LSEG Workspace open: `python pull_lseg.py` → writes `data/ipos.csv`, `data/prices.csv`
2. `python build_tracker.py` → writes `docs/data/tracker.json`
3. Create a GitHub repo, push this folder.
4. Repo → Settings → Pages → Source: *Deploy from a branch*, branch `main`, folder `/docs`.
5. Repo → Settings → Actions → General → Workflow permissions: *Read and write*.
6. Actions tab → `nightly-tracker` → *Run workflow* once to confirm it works.

## Nightly
`.github/workflows/nightly.yml` runs weekdays after the close: `update_prices.py` appends new closes
(Yahoo, keyed by LSEG RIC), then `build_tracker.py` rebuilds the JSON and commits it.
Re-run `pull_lseg.py` weekly to pick up new IPOs and index changes, then push.

## Manual fixes
`data/overrides.csv` columns: `ric,lockup_date,in_index,exclude,note`
Use it for staggered or earnings-triggered lockups, or to force a name into or out of the control group.
Strategy: buy at the close of day -2, sell at the close of day +2 around each unlock, short beta x QQQ.
