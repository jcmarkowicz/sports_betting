import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from ufc_betting.Frontend.risk import risk_wager_tables, MONEYLINE_COLUMNS, PARLAY_COLUMNS
from ufc_betting.Frontend.wagers import select_risk_wagers
from ufc_betting.Models.logit.reporting.fractional_kelly import (
    allocate_fractional_kelly_card, simulate_fractional_kelly_with_parlays)


class UpcomingRiskTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(dict(date=pd.to_datetime(['2099-01-01']*3),
            fighter_red=['c','a','b'],fighter_blue=['x','y','z'],
            proba_red=[.6,.65,.55],pred_winner=[0,1,1],
            dec_open_red=2.,dec_open_blue=2.,open_red=100.,open_blue=100.))
        self.allocation = dict(moneyline_stakes=np.array([[.1,.2,.05]]),
            legs=np.array([[0,1]]),parlay_stakes=np.array([.1]),multiplier=np.array([1.]))
        self.enterContext(patch('ufc_betting.Frontend.risk.allocate_upcoming_bets',return_value=self.allocation))

    def test_low_medium_match_historical_stakes_without_outcome_columns(self):
        moneylines, parlays = risk_wager_tables(self.frame, None, 'open',500.,1.)
        historical = self.frame.assign(winner=[1,1,0])
        paths = simulate_fractional_kelly_with_parlays(historical,market='open',fractions=(.25,.5))
        for level,fraction in [('Low',.25),('Medium',.5)]:
            ml,pl=select_risk_wagers(moneylines,level),select_risk_wagers(parlays,level)
            self.assertAlmostEqual(ml.Wager.sum(),paths[fraction].moneyline_stake.iloc[0])
            self.assertAlmostEqual(pl.Wager.sum(),paths[fraction].parlay_stake.iloc[0])
            unit=ml['Decimal odds']-1
            self.assertAlmostEqual((ml.Wager*unit).sum()+pl.Wager.iloc[0]*(pl['Decimal odds'].iloc[0]-1),
                simulate_fractional_kelly_with_parlays(self.frame.assign(winner=1),market='open',fractions=(fraction,))[fraction].bankroll.iloc[0]-500.)

    def test_high_keeps_selected_policy_and_flat_gate_does_not_disable_independent(self):
        ml,pl=risk_wager_tables(self.frame,None,'open',500.,0.)
        self.assertTrue(select_risk_wagers(ml,'High').Wager.eq(0).all())
        self.assertTrue(select_risk_wagers(pl,'High').Wager.eq(0).all())
        self.assertGreater(select_risk_wagers(ml,'Low').Wager.sum(),0)
        self.assertGreater(select_risk_wagers(pl,'Medium').Wager.sum(),0)
        ml,pl=risk_wager_tables(self.frame,None,'open',500.,1.)
        np.testing.assert_allclose(select_risk_wagers(ml,'High').Wager,[50.,100.,25.])
        self.assertAlmostEqual(select_risk_wagers(pl,'High').Wager.iloc[0],50.)

    def test_average_unions_distinct_choices_and_averages_actual_wagers(self):
        tables=risk_wager_tables(self.frame,None,'open',500.,1.)
        for frame,columns in zip(tables,(MONEYLINE_COLUMNS,PARLAY_COLUMNS)):
            keys=[name for name in columns if name!='Wager']
            source=frame.loc[frame['Risk tolerance'].isin(['Low','Medium','High'])]
            expected=source.groupby(keys,as_index=False,dropna=False,sort=False).Wager.sum()
            expected.Wager/=3.
            actual=select_risk_wagers(frame,'Average')
            pd.testing.assert_frame_equal(actual.sort_values(keys).reset_index(drop=True),
                expected[columns].sort_values(keys).reset_index(drop=True))
        average=select_risk_wagers(tables[0],'Average')
        self.assertEqual(set(average.loc[average.Fight.eq('c vs x'),'Choice fighter']),{'c','x'})

    def test_funded_exposure_and_no_outcome_lookahead(self):
        extreme=self.frame.assign(proba_red=.99)
        for fraction in (.25,.5):
            plan=allocate_fractional_kelly_card(extreme,market='open',fraction=fraction)
            self.assertLessEqual(plan['moneyline_stakes'].sum()+plan['parlay_stake'],1.+1e-12)
            changed=allocate_fractional_kelly_card(extreme.assign(winner=0),market='open',fraction=fraction)
            np.testing.assert_array_equal(plan['moneyline_stakes'],changed['moneyline_stakes'])
        ml,pl=risk_wager_tables(extreme,None,'open',500.,1.)
        for level in ('Low','Medium','High','Average'):
            self.assertLessEqual(select_risk_wagers(ml,level).Wager.sum()+
                                 select_risk_wagers(pl,level).Wager.sum(),500.+1e-9)


if __name__=='__main__':
    unittest.main()
