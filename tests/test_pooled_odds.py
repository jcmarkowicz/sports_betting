import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Notebooks/Models/training'))
from pooled_odds import stack_odds_observations


class PooledOddsTests(unittest.TestCase):
    def test_three_observations_share_one_odds_predictor(self):
        cohort = pd.DataFrame({
            'date': pd.to_datetime(['2025-01-01', '2025-01-08']),
            'fighter_red': ['A', 'C'], 'fighter_blue': ['B', 'D'],
            'winner': [1, 0], 'reach_diff': [3., -2.],
            'proba_fair_open_diff': [.1, -.2],
            'proba_fair_close1_diff': [.3, -.4],
            'proba_fair_close2_diff': [.5, -.6],
            'dec_open_red': [1.8, 2.4],
        }, index=[5, 9])
        stacked, features = stack_odds_observations(
            cohort, ['proba_fair_open_diff', 'reach_diff'])
        self.assertEqual(features, ['proba_fair_diff', 'reach_diff'])
        self.assertEqual(len(stacked), 6)
        self.assertEqual([c for c in stacked if 'proba_fair' in c], ['proba_fair_diff'])
        self.assertNotIn('dec_open_red', stacked)
        for market in ('open', 'close1', 'close2'):
            rows = stacked.loc[stacked.odds_type.eq(market)]
            np.testing.assert_array_equal(rows.proba_fair_diff, cohort[f'proba_fair_{market}_diff'])
            np.testing.assert_array_equal(rows.reach_diff, cohort.reach_diff)
            np.testing.assert_array_equal(rows.winner, cohort.winner)
        self.assertTrue(stacked.groupby(['date', 'fighter_red', 'fighter_blue']).size().eq(3).all())

    def test_rejects_multiple_market_predictors(self):
        with self.assertRaisesRegex(ValueError, 'Additional predictors'):
            stack_odds_observations(pd.DataFrame(),
                ['proba_fair_open_diff', 'proba_fair_close1_diff'])


if __name__ == '__main__':
    unittest.main()
