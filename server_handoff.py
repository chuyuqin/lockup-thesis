"""Offline Sanji handoff checks. Never writes orders, positions, or broker requests."""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path

ORDER_SPEC = 'https://jakevestal.github.io/server-logic-533/order.html'
SETUP_SPEC = 'https://github.com/JakeVestal/server-logic-533/blob/main/SETUP.md'


def underlying_order(*, order_id, session, action, qty, conid, execution_reference):
    """Format the documented OPEN-fill order; refuse to relabel close execution.

    Generic format helper only. The current strategy requires close execution, so
    its intents cannot be passed through this function as runnable Sanji orders.
    """
    if execution_reference != 'open':
        raise ValueError('Sanji market fills are at the open; close execution needs an agreed extension')
    if not isinstance(order_id, str) or not order_id.strip():
        raise ValueError('Unique nonempty order id required')
    if not isinstance(session, str) or dt.date.fromisoformat(session).isoformat() != session:
        raise ValueError('Explicit YYYY-MM-DD session required')
    if action not in ('BUY', 'SEL', 'SHT', 'BTC'):
        raise ValueError('Unsupported Sanji action')
    if type(qty) is not int or qty < 1 or type(conid) is not int or conid < 1:
        raise ValueError('Quantity and IB conid must be positive integers')
    return {'id': order_id, 'for': session, 'order_type': 'mkt', 'action': action,
            'qty': qty, 'underlying': conid, 'contract': 'underlying', 'ref': 'open'}


def preflight(repo: Path):
    cfg = json.loads((repo / 'strategy_config.json').read_text())
    mapping_file = repo / 'integration/instruments.json'
    mapping = json.loads(mapping_file.read_text()).get('by_ric', {}) if mapping_file.exists() else {}
    if not isinstance(mapping, dict):
        raise ValueError('by_ric must be an object of verified RIC to IB conid mappings')
    if any(type(v) is not int or v < 1 for v in mapping.values()):
        raise ValueError('Do not use placeholder or inferred IB contract IDs')
    blockers = []
    if cfg['execution_reference'] != 'open':
        blockers.append('Current close-to-close strategy cannot use the documented market-at-open fill rule.')
    if not mapping or 'QQQ.O' not in mapping:
        blockers.append('Verified IPO and QQQ IB contract IDs must be supplied; tickers and LSEG RICs are not conids.')
    book = repo / 'mkt/positions.json'
    if not book.exists():
        blockers.append('No server-owned mkt/positions.json is present; confirm the book schema and update sequence.')
    else:
        json.loads(book.read_text())  # Read only: never create or rewrite the server's book.
    history = repo / 'price_history.json'
    if not history.exists():
        blockers.append('No server price_history.json is present; register this repo and seed only verified contracts.')
    else:
        data = json.loads(history.read_text())
        if not isinstance(data, dict) or any(not k.isdigit() or int(k) < 1 for k in data):
            raise ValueError('Server price history must be keyed by numeric IB conids')
    blockers.append('Course documentation says the order resolver is not running yet; instructor confirmation is required.')
    return {'checked_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'mode': 'readiness_check_only', 'ready_for_order_execution': False,
            'orders_written': False, 'positions_modified': False,
            'execution_reference': cfg['execution_reference'],
            'stock_nav_per_entry': cfg['stock_nav_per_entry'],
            'portfolio_slots': cfg['portfolio_slots'],
            'verified_instrument_count': len(mapping), 'blockers': blockers,
            'sources': [ORDER_SPEC, SETUP_SPEC]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, help='Optional readiness report, never an operational mkt file')
    args = parser.parse_args()
    report = preflight(args.repo.resolve())
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        dest = args.output.resolve()
        if dest.name in ('positions.json', 'open_orders.json', 'price_history.json') or 'mkt' in dest.parts:
            parser.error('Refusing to overwrite server state or operational order files')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    print(text)


if __name__ == '__main__':
    main()
