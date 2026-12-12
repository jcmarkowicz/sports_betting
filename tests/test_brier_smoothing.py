"""Regression checks for the notebook library's routing, dates, and cache."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / 'src', ROOT / 'Notebooks/Bets'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from brier_smoothing import BrierAnalysis
from brier_smoothing import closing_reports, opening_reports


class BrierSmoothingTests(unittest.TestCase):
    def make_analysis(self, root, probability='inference', family='open_models'):
        return BrierAnalysis(
            predictions=root / 'predictions',
            params_root=root / 'params' / probability,
            probability_model=probability,
            model_family=family,
        )

    def prepare_inputs(self, analysis, market, fit='train', split='val'):
        model = 'open' if analysis.model_family == 'open_models' else market
        policy_family = 'open_models' if model == 'open' else 'market_models'
        policy = analysis.params_root / policy_family / f'{market}.json'
        prediction = (analysis.predictions / fit / model /
                      analysis.probability_model / f'{split}_with_{market}.csv')
        for path in (policy, prediction):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}', encoding='utf-8')
        return model, policy, prediction

    @patch('brier_smoothing.analysis.simulate_saved_predictions')
    def test_model_and_policy_routing_for_all_notebook_families(self, simulate):
        simulate.return_value = (pd.DataFrame({'date': ['2025-01-02']}),)
        with tempfile.TemporaryDirectory() as temp:
            for probability in ('inference', 'regularized'):
                for family in ('open_models', 'market_models'):
                    analysis = self.make_analysis(Path(temp), probability, family)
                    for market in ('open', 'close1', 'close2'):
                        with self.subTest(probability=probability, family=family, market=market):
                            model, policy, prediction = self.prepare_inputs(analysis, market)
                            result = analysis.strategy_moneylines(market, 'train', 'val')
                            kwargs = simulate.call_args.kwargs
                            self.assertEqual(kwargs['model_type'], model)
                            self.assertEqual(kwargs['params_dir'], policy.parent)
                            self.assertEqual(kwargs['predictions_path'], prediction)
                            self.assertEqual(kwargs['use_decay'], market != 'open')
                            self.assertTrue(pd.api.types.is_datetime64_any_dtype(result.date))

    @patch('brier_smoothing.analysis.simulate_saved_predictions')
    def test_cache_returns_independent_normalized_dates_and_refreshes(self, simulate):
        source = pd.DataFrame({'date': ['2025-01-02 12:30:00'], 'value': [1.]})
        simulate.return_value = (source,)
        with tempfile.TemporaryDirectory() as temp:
            analysis = self.make_analysis(Path(temp))
            _, policy, prediction = self.prepare_inputs(analysis, 'open')
            first = analysis.strategy_moneylines('open', 'train', 'val')
            first.loc[0, 'value'] = 99.
            second = analysis.strategy_moneylines('open', 'train', 'val')
            self.assertEqual(second.loc[0, 'value'], 1.)
            self.assertEqual(second.loc[0, 'date'], pd.Timestamp('2025-01-02'))
            self.assertEqual(source.loc[0, 'date'], '2025-01-02 12:30:00')
            self.assertEqual(simulate.call_count, 1)
            for count, path in enumerate((policy, prediction), start=2):
                stat = path.stat()
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
                analysis.strategy_moneylines('open', 'train', 'val')
                self.assertEqual(simulate.call_count, count)
            other = self.make_analysis(Path(temp))
            self.assertIsNot(analysis._simulation_cache, other._simulation_cache)

    @patch('brier_smoothing.analysis.simulate_saved_predictions')
    def test_missing_policy_does_not_substitute_another_family(self, simulate):
        with tempfile.TemporaryDirectory() as temp:
            analysis = self.make_analysis(Path(temp), family='market_models')
            with self.assertRaisesRegex(FileNotFoundError, 'no legacy parameters'):
                analysis.strategy_moneylines('close1', 'train', 'val')
            simulate.assert_not_called()

    def test_sweeps_do_not_mutate_caller_settings(self):
        # Stop at the first calculation to inspect configuration ownership without
        # depending on the user's datasets or running an expensive simulation.
        class StopSweep(Exception):
            pass

        for reports in (closing_reports, opening_reports):
            analysis = self.make_analysis(Path('.'))
            analysis.smooth_span = 13
            analysis.flat_band = .07
            analysis.opening_flat_band = .09
            with patch.object(BrierAnalysis, 'analyze_closing', side_effect=StopSweep):
                with self.assertRaises(StopSweep):
                    reports.run_sweep(analysis)
            self.assertEqual(analysis.smooth_span, 13)
            self.assertEqual(analysis.flat_band, .07)
            self.assertEqual(analysis.opening_flat_band, .09)

    @patch('brier_smoothing.analysis.simulate_saved_predictions')
    def test_flat_saved_run_policies_do_not_add_a_family_subfolder(self, simulate):
        simulate.return_value = (pd.DataFrame({'date': ['2025-01-02']}),)
        with tempfile.TemporaryDirectory() as temp:
            for family in ('open_models', 'market_models'):
                analysis = BrierAnalysis(predictions=Path(temp)/'predictions',
                    params_root=Path(temp)/'run_policies', model_family=family,
                    params_layout='flat')
                for market in ('open', 'close1', 'close2'):
                    model = analysis.model_for_market(market)
                    policy = analysis.params_root/f'{market}.json'
                    prediction = analysis.predictions/'train'/model/'inference'/f'val_with_{market}.csv'
                    for path in (policy, prediction):
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text('{}')
                    analysis.strategy_moneylines(market, 'train', 'val')
                    self.assertEqual(simulate.call_args.kwargs['params_dir'], analysis.params_root)
                    self.assertEqual(simulate.call_args.kwargs['predictions_path'], prediction)
                    self.assertEqual(simulate.call_args.kwargs['model_type'], model)


if __name__ == '__main__':
    unittest.main()
