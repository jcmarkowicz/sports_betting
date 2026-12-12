"""Joint Kelly bankroll contributions use actual common-bankroll dollar profits."""
import unittest

import numpy as np
import pandas as pd

from ufc_betting.Models.logit.reporting.fractional_kelly import simulate_fractional_kelly_with_parlays


class FractionalKellyParlayTests(unittest.TestCase):
    def frame(self, probabilities, winners, dates=None):
        n = len(probabilities)
        return pd.DataFrame(dict(date=dates or ['2025-01-01']*n,
            fighter_red=[f'red{i}' for i in range(n)], fighter_blue=[f'blue{i}' for i in range(n)],
            proba_red=probabilities, winner=winners, dec_close1_red=2., dec_close1_blue=2.))

    def run_path(self, frame, fraction=.5):
        return simulate_fractional_kelly_with_parlays(frame, market='close1',
            fractions=[fraction], initial_bankroll=500)[fraction]

    def test_two_events_compound_once_and_attribute_actual_dollar_profits(self):
        frame = self.frame([.6, .65, .55, .7], [1, 1, 0, 0],
                           ['2025-01-01']*2 + ['2025-01-02']*2)
        path = self.run_path(frame)
        np.testing.assert_allclose(path.bankroll, [765., 504.9])
        np.testing.assert_allclose(path.moneyline_profit, [125., -191.25])
        np.testing.assert_allclose(path.parlay_profit, [140., -68.85])
        np.testing.assert_allclose(path.bankroll, 500+path.moneyline_contribution+path.parlay_contribution)
        self.assertEqual(path.parlay_bets.tolist(), [1, 1])

    def test_exposure_cap_scales_moneylines_and_parlay_together(self):
        path = self.run_path(self.frame([.95, .95], [1, 1]), fraction=1.)
        row = path.iloc[0]
        self.assertAlmostEqual(row.moneyline_stake+row.parlay_stake, 500.)
        self.assertAlmostEqual(row.exposure_fraction, 1.)
        self.assertAlmostEqual(row.moneyline_stake/row.parlay_stake, 1.8/.87)
        self.assertGreater(row.bankroll, 500.)
        loss = self.run_path(self.frame([.95, .95], [0, 0]), fraction=1.)
        self.assertGreaterEqual(loss.bankroll.iloc[0], 0.)
        self.assertAlmostEqual(loss.bankroll.iloc[0], 0.)

    def test_void_refunds_ticket_without_replacing_the_void_leg(self):
        # The two highest-EV legs include the void. A lower-EV third leg does
        # not replace it after the result is known.
        path = self.run_path(self.frame([.6, .65, .55], [2, 1, 0]))
        self.assertEqual(path.parlay_profit.iloc[0], 0.)
        self.assertEqual(path.parlay_bets.iloc[0], 1)
        self.assertAlmostEqual(path.moneyline_profit.iloc[0], 50.)
        self.assertAlmostEqual(path.bankroll.iloc[0], 550.)

    def test_parlay_requires_enough_positive_ev_legs(self):
        frame = self.frame([.6, .5], [1, 1])
        frame.loc[1, ['dec_close1_red', 'dec_close1_blue']] = 1.8
        path = self.run_path(frame)
        self.assertEqual(path.parlay_bets.iloc[0], 0)
        self.assertEqual(path.parlay_contribution.iloc[0], 0.)
        self.assertAlmostEqual(path.bankroll.iloc[0], 550.)

    def test_no_edge_keeps_bankroll_and_contributions_flat(self):
        path = self.run_path(self.frame([.5, .5], [1, 0]))
        self.assertEqual(path.bankroll.iloc[0], 500.)
        self.assertEqual(path.moneyline_contribution.iloc[0], 0.)
        self.assertEqual(path.parlay_contribution.iloc[0], 0.)

    def test_selects_positive_ev_underdog_from_model_probabilities(self):
        frame = self.frame([.4], [1])
        frame['dec_close1_red'] = 3.5
        frame['dec_close1_blue'] = 1.5
        path = self.run_path(frame)
        self.assertAlmostEqual(path.moneyline_stake.iloc[0], 40.)
        self.assertAlmostEqual(path.moneyline_profit.iloc[0], 100.)
        self.assertAlmostEqual(path.bankroll.iloc[0], 600.)


if __name__ == '__main__':
    unittest.main()
