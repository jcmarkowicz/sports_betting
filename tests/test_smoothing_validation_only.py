import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Notebooks/Bets'))
from brier_smoothing import opening_reports, closing_reports
from brier_smoothing.analysis import metrics


class ValidationComparisonTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def fixture(self):
        events = pd.DataFrame(dict(return_pct=[10., -5., 90., -80.], opening_keep=True,
            split=['Validation', 'Validation', 'Test', 'Test']),
            index=pd.to_datetime(['2025-01-04', '2025-01-11', '2026-03-07', '2026-03-14']))
        active = events.copy()
        for column in ('Original', 'Volatility only', 'Prior-Brier reductions', 'Combined'):
            active[column] = events.return_pct
        rows = []
        for period in ('Combined', 'Validation', 'Test'):
            part = active if period == 'Combined' else active.loc[active.split.eq(period)]
            for strategy in ('Flat filter only', 'Volatility only', 'Prior-Brier reductions', 'Combined'):
                rows.append(dict(smoothing='EWMA', window=5, cutoff=.02, period=period, strategy=strategy,
                                 **metrics(part.return_pct)))
        return events, active, pd.DataFrame(rows)

    def test_opening_bars_raw_baseline_and_wealth_paths_exclude_test(self):
        events, active, table = self.fixture()
        expected = metrics(events.loc[events.split.eq('Validation'), 'return_pct'])
        with patch.object(plt, 'show'):
            opening_reports.plot_smoothing_comparison(
                {('EWMA', 5, .02): dict(events=events, filtered=active)},
                table, events, metrics(events.return_pct))
        figures = [plt.figure(number) for number in plt.get_fignums()]
        for ax, column in zip(figures[0].axes, ('geometric_growth_pct', 'average_return_pct', 'volatility_pp', 'max_drawdown_pct')):
            np.testing.assert_allclose([bar.get_height() for bar in ax.patches], expected[column])
            np.testing.assert_allclose(ax.lines[0].get_ydata(), expected[column])
        for ax in figures[1].axes:
            self.assertEqual(len(ax.lines), 1)
            dates = pd.to_datetime(ax.lines[0].get_xdata())
            self.assertTrue((dates < pd.Timestamp('2026-02-21')).all())
            self.assertEqual(len(dates), 2)
            self.assertAlmostEqual(ax.lines[0].get_ydata()[-1], expected['final_wealth'])
        self.assertTrue(all('Validation' in fig._suptitle.get_text() for fig in figures))

    def test_closing_bars_and_raw_baselines_exclude_test_for_both_histories(self):
        events, _, opening = self.fixture()
        table = pd.concat([opening.assign(market=market, history=history).replace(
            {'strategy': {'Prior-Brier reductions': 'Prior-Brier only'}})
            for market in ('close1', 'close2') for history in ('Opening history', 'Closing history')], ignore_index=True)
        expected = metrics(events.loc[events.split.eq('Validation'), 'return_pct'])
        source = {(market, 'EWMA', 5, .02): dict(events=events) for market in ('open', 'close1', 'close2')}
        with patch.object(plt, 'show'):
            closing_reports.plot_smoothing_comparison(source, table)
        figures = [plt.figure(number) for number in plt.get_fignums()]
        self.assertEqual(len(figures), 8)
        for fig in figures:
            self.assertIn('Validation', fig._suptitle.get_text())
            for ax, column in zip(fig.axes, ('geometric_growth_pct', 'average_return_pct', 'volatility_pp', 'max_drawdown_pct')):
                np.testing.assert_allclose([bar.get_height() for bar in ax.patches], expected[column])
                np.testing.assert_allclose(ax.lines[0].get_ydata(), expected[column])


if __name__ == '__main__':
    unittest.main()
