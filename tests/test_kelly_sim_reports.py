"""Check notebook routing across probability models, families, and splits."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / 'src'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from ufc_betting.Models.logit.bet_results.reports import KellyReport, run_results


class KellyReportTests(unittest.TestCase):
    def test_all_prediction_and_policy_routes(self):
        for probability in ('inference', 'regularized'):
            for family in ('open_models', 'market_models'):
                for split, fit in [('train', 'train'), ('val', 'train'), ('test', 'trainval')]:
                    report = KellyReport(probability, family, split, data_dir=Path('data'))
                    for market in ('open', 'close1', 'close2'):
                        with self.subTest(probability=probability, family=family, split=split, market=market):
                            model = 'open' if family == 'open_models' else market
                            policy_family = 'open_models' if market == 'open' else family
                            self.assertEqual(report.prediction_path(market),
                                Path('data/model_comparisons/lr_open_close/report_predictions') /
                                fit / model / probability / f'{split}_with_{market}.csv')
                            self.assertEqual(report.params_for_market(market),
                                Path('data/kelly_params') / probability / policy_family)
                            self.assertEqual(report.output_dir,
                                Path('data/backtest_results/model_comparisons') / probability / family)

    def test_invalid_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'train, val or test'):
            KellyReport('inference', 'open_models', 'invalid')

    def test_custom_opening_report_routes_only_requested_predictions(self):
        import types
        fake = types.ModuleType('Notebooks.Bets.plot_comparison_results')
        from unittest.mock import Mock
        fake.plot_comparison_results = Mock(return_value=('singles', 'parlays'))
        with patch.dict(sys.modules, {'Notebooks.Bets.plot_comparison_results': fake}):
            result = run_results(KellyReport('inference', 'open_models', 'train'),
                markets=('open',), predictions_root=Path('experiment/predictions'),
                params_dir=Path('saved/policy'), output_dir=Path('experiment/plots'),
                show_probability_diagnostics=True)
        self.assertEqual(result, {'open': ('singles', 'parlays')})
        fake.plot_comparison_results.assert_called_once()
        kwargs = fake.plot_comparison_results.call_args.kwargs
        self.assertEqual(kwargs['split'], 'train')
        self.assertEqual(kwargs['fit_mode'], 'train')
        self.assertEqual(kwargs['predictions_root'], Path('experiment/predictions'))
        self.assertEqual(kwargs['params_dir'], Path('saved/policy'))
        self.assertEqual(kwargs['output_dir'], Path('experiment/plots'))
        self.assertTrue(kwargs['show_probability_diagnostics'])

    def test_notebooks_match_directory_and_evaluation_period(self):
        notebooks = list((ROOT / 'Notebooks/Bets/kelly_sim').rglob('*.ipynb'))
        self.assertEqual(len(notebooks), 8)
        for path in notebooks:
            book = json.loads(path.read_text(encoding='utf-8'))
            setup = ''.join(book['cells'][2]['source'])
            namespace = {}
            exec(setup, namespace)
            report = namespace['report']
            self.assertEqual(report.probability_model, path.parent.parent.name)
            self.assertEqual(report.model_family, path.parent.name)
            self.assertEqual(report.split, 'val' if path.stem == 'validation_results' else 'test')
            for cell in book['cells']:
                if cell['cell_type'] == 'code':
                    compile(''.join(cell['source']), str(path), 'exec')


if __name__ == '__main__':
    unittest.main()
