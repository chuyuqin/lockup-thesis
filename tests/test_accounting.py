import unittest
import numpy as np
import pandas as pd
import exchange_calendars as xcals
from research_math import fixed_share_trade, simulate_portfolio, calendar_sharpe, drawdown

class AccountingTests(unittest.TestCase):
    def test_fixed_shares_not_daily_sum(self):
        s, q = pd.Series([100.,110.,121.]), pd.Series([100.,100.,100.])
        gross, net = fixed_share_trade(s,q,0,2,1.5,.001,0)
        self.assertAlmostEqual(gross,.21)
        self.assertAlmostEqual(net,.21-.001*(2.5+1.21+1.5))
    def test_missing_prices_reject_trade(self):
        self.assertIsNone(fixed_share_trade(pd.Series([100.,np.nan,110.]),pd.Series([100.]*3),0,2,1,.001,0))
    def test_initial_loss_is_drawdown(self):
        self.assertAlmostEqual(drawdown(pd.Series([.95,.97])),-.05)
    def test_calendar_sharpe_includes_cash_days(self):
        r=pd.Series([.01,-.005,0]*10)
        self.assertAlmostEqual(calendar_sharpe(r),r.mean()/r.std()*np.sqrt(252))
    def test_fixed_sleeve_and_two_leg_costs(self):
        ds=pd.bdate_range('2026-12-01',periods=3)
        px=pd.DataFrame({'S':[100.,110.,121.],'Q':[100.,100.,100.]},index=ds)
        tr=[dict(eid='a',ric='S',entry=ds[0],exit=ds[2],beta=1.5)]
        p=simulate_portfolio(px,tr,'Q',.001,0)
        self.assertAlmostEqual(p.net.iloc[-1],1+.1*(.21-.001*(2.5+1.21+1.5)))
        self.assertEqual(p.n.tolist(),[1,1,0])
    def test_holiday_calendar(self):
        cal=xcals.get_calendar('XNYS')
        self.assertFalse(cal.is_session('2026-12-25'))
        self.assertFalse(cal.is_session('2027-01-01'))
    def test_short_hedge_borrow_scales_with_notional(self):
        g,n=fixed_share_trade(pd.Series([100.]*3),pd.Series([100.]*3),0,2,2,0,.03)
        self.assertAlmostEqual(n,-.03/252*2*2)

if __name__=='__main__': unittest.main()
