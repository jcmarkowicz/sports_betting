import unittest

import numpy as np
import pandas as pd

from ufc_betting.Models.logit.reporting.fractional_kelly import simulate_fractional_kelly_with_parlays
from ufc_betting.Results.live_bankroll import (
    active_events, bankroll_comparison, bankroll_statistics, policy_path, profitable_rate,
    average_strategy_path)


class LiveBankrollTests(unittest.TestCase):
    def predictions(self, winners, probabilities=None):
        return pd.DataFrame(dict(date=pd.date_range('2026-01-01', periods=len(winners)),
            fighter_red='red', fighter_blue='blue', winner=winners,
            proba_red=probabilities if probabilities is not None else .75,
            dec_open_red=2., dec_open_blue=2.))

    def test_fractional_paths_compound_independently_and_use_plain_kelly(self):
        paths = simulate_fractional_kelly_with_parlays(self.predictions([1, 0]),
                    market='open', fractions=(1., .25, .5))
        # p=.75 at decimal 2 gives full Kelly .5; each event uses its own balance.
        for fraction, path in paths.items():
            self.assertAlmostEqual(path.bankroll.iloc[-1], 500 * (1 + .5 * fraction) * (1 - .5 * fraction))
            np.testing.assert_allclose(path.bankroll, 500 + path.moneyline_contribution + path.parlay_contribution)
        stats = bankroll_statistics({'Raw': paths[1.]})
        self.assertEqual(stats['Profitable events (%)'].iloc[0], 50.)
        self.assertEqual(stats['Max drawdown (%)'].iloc[0], 50.)

    def test_no_bets_and_all_void_excluded_but_settled_break_even_counts(self):
        frame = self.predictions([1, 2, 1, 0], [.5, .75, .75, .75])
        paths = simulate_fractional_kelly_with_parlays(frame, market='open', fractions=(1.,))
        path = paths[1.]
        self.assertEqual(active_events(path).tolist(), [False, False, True, True])
        self.assertEqual(profitable_rate(path), 50.)
        path.loc[path.index[-1], 'moneyline_profit'] = 0.
        self.assertEqual(active_events(path).sum(), 2)
        self.assertEqual(profitable_rate(path), 50.)

    def test_first_event_loss_counts_in_drawdown_and_volatility_uses_active_only(self):
        path = simulate_fractional_kelly_with_parlays(
            self.predictions([0, 2, 1]), market='open', fractions=(1.,))[1.]
        stats = bankroll_statistics({'Raw': path}).iloc[0]
        self.assertAlmostEqual(stats['Max drawdown (%)'], 50.)
        self.assertAlmostEqual(stats['Rolling volatility (10 active events, %)'], 100 * np.std([-.5, .5], ddof=1))

    def test_void_parlay_excluded_and_cash_exposure_is_funded(self):
        frame = pd.concat([self.predictions([2]), self.predictions([3]).assign(fighter_red='other')], ignore_index=True)
        path = simulate_fractional_kelly_with_parlays(frame, market='open', fractions=(1.,))[1.]
        self.assertGreater(path.parlay_stake.iloc[0], 0)
        self.assertFalse(active_events(path).any())
        self.assertLessEqual(path.exposure_fraction.max(), 1.)
        self.assertEqual(path.bankroll.iloc[0], 500.)

    def test_selected_policy_activity_and_exact_dollars_preserved(self):
        dates = pd.date_range('2026-01-01', periods=3)
        events = pd.DataFrame(dict(date=dates, bankroll_postevent=[500., 500., 550.],
            event_payout_money_line=[0., 0., 50.], parlay_net=0.))
        ml = pd.DataFrame(dict(date=dates, choice_fstar=[0., .2, .2], winner=[1, 2, 1],
                               net_odds=[1., 0., .5], parlay_net_odds=0.))
        pl = pd.DataFrame(dict(date=dates, fstar_parlay=0.))
        path = policy_path(events, ml, pl)
        self.assertEqual(active_events(path).tolist(), [False, False, True])
        np.testing.assert_array_equal(path.bankroll, events.bankroll_postevent)
        self.assertEqual(profitable_rate(path), 100.)

    def test_average_compounds_mean_event_returns_instead_of_averaging_balances(self):
        paths = simulate_fractional_kelly_with_parlays(self.predictions([1, 0]),
                    market='open', fractions=(.25, .5, 1.))
        result = average_strategy_path(paths.values())
        rate = np.mean([.125, .25, .5])
        self.assertAlmostEqual(result.bankroll.iloc[-1], 500 * (1 + rate) * (1 - rate))
        self.assertNotAlmostEqual(result.bankroll.iloc[-1], np.mean([p.bankroll.iloc[-1] for p in paths.values()]))
        np.testing.assert_allclose(result.bankroll, 500 + result.moneyline_contribution + result.parlay_contribution)

    def test_average_can_continue_when_a_standalone_component_has_exhausted_cash(self):
        paths = simulate_fractional_kelly_with_parlays(self.predictions([0, 1], [1., 1.]),
                    market='open', fractions=(.25, .5, 1.))
        self.assertEqual(paths[1.].bankroll.iloc[-1], 0.)
        result = average_strategy_path(paths.values())
        rate = np.mean([.25, .5, 1.])
        self.assertAlmostEqual(result.bankroll.iloc[-1], 500 * (1 - rate) * (1 + rate))

    def test_plot_has_three_dollar_panels_slate_background_and_no_milestones(self):
        paths = simulate_fractional_kelly_with_parlays(self.predictions([1, 0]), market='open', fractions=(1., .25, .5))
        figure = bankroll_comparison({str(key): value for key, value in paths.items()}, 'open')
        self.assertEqual(len(figure.data), 9)
        self.assertEqual(figure.layout.plot_bgcolor, '#1C2A3D')
        self.assertEqual(figure.layout.paper_bgcolor, '#131C2C')
        self.assertFalse(any('milestone' in item.text.lower() for item in figure.layout.annotations))
        self.assertEqual(figure.data[0].y[0], 500.)
        self.assertEqual(figure.data[1].y[0], 0.)


if __name__ == '__main__':
    unittest.main()
