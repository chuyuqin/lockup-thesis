import json
from pathlib import Path
import tempfile
import unittest
from server_handoff import preflight, underlying_order
from research_math import simulate_portfolio
import pandas as pd

class ServerHandoffTests(unittest.TestCase):
    def order(self, **overrides):
        args=dict(order_id='format-test-only', session='2026-12-14', action='BUY', qty=1,
                  conid=76792991, execution_reference='open')  # Tesla conid in instructor's example.
        args.update(overrides)
        return underlying_order(**args)
    def test_close_is_not_silently_changed_to_open(self):
        with self.assertRaises(ValueError): self.order(execution_reference='close')
    def test_documented_order_fields(self):
        self.assertEqual(set(self.order()), {'id','for','order_type','action','qty','underlying','contract','ref'})
        for action in ['BUY','SEL','SHT','BTC']:
            self.assertEqual(self.order(action=action)['action'], action)
    def test_integer_quantities_and_ids(self):
        for overrides in [{'qty':0},{'qty':1.5},{'qty':True},{'conid':'QNT'},{'conid':True},{'action':'SELL'}]:
            with self.assertRaises(ValueError): self.order(**overrides)
    def test_preflight_preserves_server_book(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'mkt').mkdir()
            raw='{"cash":1000}'
            (p/'mkt/positions.json').write_text(raw)
            (p/'strategy_config.json').write_text(json.dumps({'execution_reference':'close','stock_nav_per_entry':.1,'portfolio_slots':10}))
            report=preflight(p)
            self.assertFalse(report['ready_for_order_execution'])
            self.assertFalse(report['orders_written'])
            self.assertEqual((p/'mkt/positions.json').read_text(),raw)
            self.assertFalse((p/'mkt/open_orders.json').exists())
    def test_allocation_is_independent_of_slot_count(self):
        ds=pd.bdate_range('2026-12-01',periods=2)
        px=pd.DataFrame({'S':[100.,110.],'Q':[100.,100.]},index=ds)
        tr=[dict(eid='test',ric='S',entry=ds[0],exit=ds[1],beta=1.)]
        nav=simulate_portfolio(px,tr,'Q',0,0,slots=10,allocation_fraction=.05)
        self.assertAlmostEqual(nav.net.iloc[-1],1.005)
