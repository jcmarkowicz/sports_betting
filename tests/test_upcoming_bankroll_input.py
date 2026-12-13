"""The bankroll widget updates both saved wager tables without inference."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from ufc_betting.Frontend.wagers import rescale_wagers

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'StreamlitPages'))
from report_loader import get_renderer


class UpcomingBankrollTests(unittest.TestCase):
    def test_scaling_preserves_allocations_and_does_not_mutate_cache(self):
        saved = pd.DataFrame({'Market':['open','close1','close2'],
                              'Win probability':[.7,.6,.8], 'Wager':[350.,0.,np.nan]})
        original = saved.copy(deep=True)
        scaled = rescale_wagers(saved,2500,3500)
        self.assertEqual(scaled.Wager.iloc[0],250.)
        self.assertEqual(scaled.Wager.iloc[1],0.)
        self.assertTrue(pd.isna(scaled.Wager.iloc[2]))
        pd.testing.assert_series_equal(scaled['Win probability'],saved['Win probability'])
        pd.testing.assert_frame_equal(saved,original)

    def test_zero_bankroll_and_invalid_amounts(self):
        frame=pd.DataFrame({'Wager':[100.,0.]})
        self.assertTrue(rescale_wagers(frame,0,3500).Wager.eq(0).all())
        for bankroll,reference in [(-1,3500),(np.nan,3500),(np.inf,3500),(2500,0),(2500,np.inf)]:
            with self.subTest(bankroll=bankroll,reference=reference), self.assertRaises(ValueError):
                rescale_wagers(frame,bankroll,reference)

    def test_widget_defaults_to_2500_and_updates_both_tables(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)
            levels=['High','Low','Medium','Average']
            moneyline=pd.DataFrame({'Market':['open']*4,'Choice fighter':['A']*4,
                'Risk tolerance':levels,'Wager':[350.,70.,140.,560./3]})
            parlay=pd.DataFrame({'Market':['open']*4,'Selections':['A + B']*4,
                'Risk tolerance':levels,'Wager':[175.,35.,70.,280./3]})
            moneyline.to_csv(directory/'ml.csv',index=False)
            parlay.to_csv(directory/'parlay.csv',index=False)
            model=dict(id='sample',directory='sample',upcoming_bankroll=3500.,
                       markets={'open':dict(display={'upcoming':True})})
            items=[dict(group='2099-01-01',title='Moneyline Wagers',path='ml.csv'),
                   dict(group='2099-01-01',title='Parlay Wagers',path='parlay.csv')]
            renderer = get_renderer()
            with patch.object(renderer,'registry',return_value={'models':[model]}), \
                 patch.object(renderer,'catalog',return_value=(directory,items)), \
                 patch('ufc_betting.Frontend.build_reports.build',side_effect=AssertionError('No report rebuild')), \
                 patch('ufc_betting.Models.logit.training.lr_workflow.run_inference',side_effect=AssertionError('No inference')):
                app=AppTest.from_file(str(PROJECT/'StreamlitPages/pages/Upcoming_Picks.py')).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.number_input[0].value,2500.)
                self.assertEqual(app.selectbox[0].value,'High')
                self.assertNotIn('Risk tolerance',app.dataframe[0].value)
                self.assertEqual(app.dataframe[0].value.Wager.iloc[0],250.)
                self.assertEqual(app.dataframe[1].value.Wager.iloc[0],125.)
                app.number_input[0].set_value(5000.).run()
                self.assertFalse(app.exception)
                self.assertEqual(app.dataframe[0].value.Wager.iloc[0],500.)
                self.assertEqual(app.dataframe[1].value.Wager.iloc[0],250.)
                app.number_input[0].set_value(0.).run()
                self.assertTrue(all(table.value.Wager.eq(0).all() for table in app.dataframe))
                app.number_input[0].set_value(2500.).run()
                for level, ml, pl in [('Low',50.,25.),('Medium',100.,50.),
                                       ('High',250.,125.),('Average',400./3,200./3)]:
                    app.selectbox[0].select(level).run()
                    self.assertFalse(app.exception)
                    self.assertAlmostEqual(app.dataframe[0].value.Wager.iloc[0],ml)
                    self.assertAlmostEqual(app.dataframe[1].value.Wager.iloc[0],pl)
            self.assertEqual(pd.read_csv(directory/'ml.csv').Wager.iloc[0],350.)
            self.assertEqual(pd.read_csv(directory/'parlay.csv').Wager.iloc[0],175.)


if __name__ == '__main__':
    unittest.main()
