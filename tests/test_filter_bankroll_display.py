import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Notebooks/Bets'))
from brier_smoothing.bankrolls import (
    DEFAULT_SCENARIOS, smoothing_scenarios, curve_settings, opening_curve_returns,
    closing_curve_returns, calendar_bankrolls,
    merge_curve_options, select_validation_winners,
)
from brier_smoothing import BrierAnalysis, opening_reports


class FilterBankrollDisplayTests(unittest.TestCase):
    def cases(self):
        dates = pd.date_range('2024-01-01', periods=4)
        events = pd.DataFrame({'return_pct': [10., 20., -10., 10.],
                               'split': ['Validation', 'Validation', 'Test', 'Test']}, index=dates)
        cases = []
        for keep, combined in [([True, False, True, False], [5., -5.]),
                               ([False, True, False, True], [8., 3.])]:
            e = events.assign(opening_keep=keep)
            active = e.loc[e.opening_keep].copy()
            active['Original'] = active.return_pct
            active['Combined'] = combined
            active['Volatility only'] = combined
            active['Prior-Brier reductions'] = combined
            returns = pd.DataFrame({'Raw unfiltered': e.return_pct})
            for label, column in [('Flat filter only', 'Original'), ('Combined', 'Combined'),
                                  ('Volatility only', 'Volatility only'), ('Prior-Brier only', 'Prior-Brier reductions')]:
                returns[label] = active[column].reindex(dates, fill_value=0)
            cases.append(dict(events=e, filtered=active, returns=returns, keep=e.opening_keep))
        return events, cases

    def test_new_ewma_15_bands_and_user_requested_scenarios_are_computed(self):
        for band in (.02, .03, .04):
            self.assertIn(('EWMA', 15, band), DEFAULT_SCENARIOS)
        curves = [dict(filter='Combined', method='EWMA', window=20, band=.05)]
        self.assertIn(('EWMA', 20, .05), smoothing_scenarios(curves))
        self.assertEqual(len(DEFAULT_SCENARIOS), 11)

    def test_opening_curves_use_their_own_gate_and_match_top_wealth_exactly(self):
        _, cases = self.cases()
        results = {('EWMA', 5, .02): cases[0], ('EWMA', 15, .04): cases[1]}
        options = [dict(filter='Raw'), dict(filter='Combined', method='EWMA', window=5, band=.02, label='first'),
                   dict(filter='Combined', method='EWMA', window=15, band=.04, label='second')]
        events, curves = opening_curve_returns(results, options)
        paths, summary = calendar_bankrolls(events, curves)
        self.assertEqual(len(paths), 9)
        for label, case in zip(('first', 'second'), cases):
            top = (1 + case['filtered'].Combined.reindex(events.index, fill_value=0) / 100).cumprod()
            self.assertEqual(paths['Combined', label].iloc[-1], 500 * top.iloc[-1])
        self.assertAlmostEqual(paths['Combined', 'first'].iloc[-1], 498.75)
        self.assertAlmostEqual(paths['Combined', 'second'].iloc[-1], 556.2)
        self.assertAlmostEqual(paths['Validation', 'Raw unfiltered'].iloc[-1], 660.)
        self.assertAlmostEqual(paths['Test', 'Raw unfiltered'].iloc[-1], 495.)
        self.assertTrue(summary.starting_bankroll.eq(500).all())

    def test_closing_curves_select_history_independently_without_raw_duplicates(self):
        _, cases = self.cases()
        results = {('close1', history, 'EWMA', 15, .04): case
                   for history, case in zip(('Opening history', 'Closing history'), cases)}
        options = [dict(filter='Raw'), dict(filter='Combined', method='EWMA', window=15, band=.04,
                   history='Opening history', label='open source'),
                   dict(filter='Combined', method='EWMA', window=15, band=.04,
                   history='Closing history', label='close source')]
        events, curves = closing_curve_returns(results, options, 'close1')
        paths, summary = calendar_bankrolls(events, curves, periods=('Combined',), initial_bankroll=1000)
        self.assertEqual(len(paths), 3)
        self.assertAlmostEqual(paths['Combined', 'open source'].iloc[-1], 997.5)
        self.assertAlmostEqual(paths['Combined', 'close source'].iloc[-1], 1112.4)
        self.assertEqual(summary['filter'].eq('Raw').sum(), 1)

    def test_only_requested_curves_and_periods_appear_and_bad_settings_fail(self):
        _, cases = self.cases()
        events, curves = opening_curve_returns({('EWMA', 5, .02): cases[0]}, [dict(filter='Raw')])
        paths, _ = calendar_bankrolls(events, curves, periods=('Test',))
        self.assertEqual(list(paths), [('Test', 'Raw unfiltered')])
        for options in ([], [dict(filter='typo')], [dict(filter='Combined', method='EWMA', window=0, band=.02)],
                        [dict(filter='Raw'), dict(filter='Raw')]):
            with self.assertRaises(ValueError):
                curve_settings(options)

    def test_shared_label_does_not_merge_flat_only_and_combined_curves(self):
        _, cases = self.cases()
        options = [
            {'filter': 'Raw'},
            dict(filter='Combined', method='Rolling mean', window=5, band=.02,
                 history='Opening history', label='MA 5 +/-0.02 | opening history'),
            dict(filter='Flat only', method='EWMA', window=15, band=.03,
                 history='Opening history', label='EWMA 15 +/-0.03 | opening history'),
            dict(filter='Combined', method='EWMA', window=15, band=.03,
                 history='Opening history', label='EWMA 15 +/-0.03 | opening history'),
        ]
        settings = curve_settings(options)
        self.assertEqual(len({curve['label'] for curve in settings}), 4)
        self.assertTrue(settings[2]['label'].endswith('Flat only'))
        self.assertTrue(settings[3]['label'].endswith('Combined'))
        results = {('Rolling mean', 5, .02): cases[0], ('EWMA', 15, .03): cases[1]}
        events, curves = opening_curve_returns(results, options)
        paths, _ = calendar_bankrolls(events, curves, periods=('Combined',))
        self.assertEqual(len(paths), 4)
        self.assertAlmostEqual(paths['Combined', settings[2]['label']].iloc[-1], 660.)
        self.assertAlmostEqual(paths['Combined', settings[3]['label']].iloc[-1], 556.2)
        closing = {('close1', 'Opening history', *key): value for key, value in results.items()}
        events, curves = closing_curve_returns(closing, options, 'close1')
        paths, _ = calendar_bankrolls(events, curves, periods=('Combined',))
        self.assertEqual(len(paths), 4)
        self.assertAlmostEqual(paths['Combined', settings[2]['label']].iloc[-1], 660.)

    def test_bankroll_only_extra_scenario_does_not_change_analysis_results(self):
        _, cases = self.cases()
        results = {('EWMA', 5, .02): cases[0]}
        analysis = BrierAnalysis(predictions=Path('.'), params_root=Path('.'))
        options = [dict(filter='Combined', method='EWMA', window=20, band=.05)]
        with patch.object(BrierAnalysis, 'analyze_closing', autospec=True, return_value=cases[1]) as calculate, \
             patch.object(opening_reports, 'plot_bankroll_curves'):
            paths, _ = opening_reports.report_bankrolls(results, curves=options, analysis=analysis)
        self.assertEqual(list(results), [('EWMA', 5, .02)])
        self.assertEqual(analysis.smooth_span, 5)
        self.assertEqual(calculate.call_args.args[0].smooth_span, 20)
        self.assertEqual(len(paths), 3)

    def test_auto_adds_strict_validation_winners_without_using_test_results(self):
        dates = pd.date_range('2025-01-01', periods=4)
        events = pd.DataFrame(dict(return_pct=[10., -20., 10., -20.],
                                   split=['Validation', 'Validation', 'Test', 'Test']), index=dates)
        def curve(label, window, returns, kind='Combined'):
            return dict(filter=kind, method='EWMA', window=window, band=.02, history='Opening history',
                        label=label, returns=pd.Series(returns, index=dates), keep=pd.Series(True, index=dates))
        raw = curve('Raw', 1, events.return_pct, 'Raw')
        winner = curve('validation winner', 5, [10., 0., -90., -90.])
        loser = curve('manual loser', 10, [-10., -30., 500., 500.])
        equal = curve('ties raw', 15, [10., -20., 500., 500.])
        manual = [{'filter': 'Raw'}, dict(filter='Combined', method='EWMA', window=10, band=.02)]
        selected = select_validation_winners(events, [raw, winner, loser, equal], manual)
        self.assertEqual([item['label'] for item in selected], ['Raw', 'validation winner', 'manual loser'])
        added = [item for item in selected if item['auto_added']]
        self.assertEqual(len(added), 1)
        self.assertAlmostEqual(added[0]['validation_bankroll'], 550.)
        self.assertAlmostEqual(added[0]['raw_validation_bankroll'], 440.)
        self.assertTrue(added[0]['beats_raw_validation'])
        disabled = select_validation_winners(events, [raw, winner, loser, equal], manual, add_winners=False)
        self.assertEqual([item['label'] for item in disabled], ['Raw', 'manual loser'])

    def test_auto_winner_already_in_manual_list_is_not_duplicated(self):
        manual = [dict(filter='Combined', method='EWMA', window=5, band=.02, label='my curve')]
        candidates = [dict(filter='Combined', method='EWMA', window=5, band=.02),
                      dict(filter='Flat only', method='EWMA', window=5, band=.02)]
        merged = merge_curve_options(manual, candidates)
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[0]['label'], 'my curve')
        self.assertEqual(merged[1]['filter'], 'Flat only')


if __name__ == '__main__':
    unittest.main()
