import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import test_run_search_paths as fixtures
from ufc_betting.BettingStrategy.inputs.prediction_alignment import load_model_predictions, validate_event_alignment
from ufc_betting.BettingStrategy.workflows.configured_kelly_search import run_configured_search, validate_search_source
from ufc_betting.BettingStrategy.paths.ordered_sampling import generate_ordered_paths
from ufc_betting.BettingStrategy.workflows.generate_paths import generate_path_run


class ConfiguredKellySearchTests(unittest.TestCase):
    def test_skip_preflight_matches_string_prediction_dates_to_parquet_dates(self):
        frame = fixtures.SearchPathLoadingTests().frame()
        with tempfile.TemporaryDirectory() as tmp:
            saved = generate_ordered_paths(frame, n_paths=2, odds_type=None,
                output_path=Path(tmp)/'paths', storage='compact', progress_every=0)
            saved.close()
            prediction = load_model_predictions(frame)
            self.assertTrue(pd.api.types.is_datetime64_any_dtype(prediction.date))
            # Direct callers may also supply unnormalized CSV strings.
            prediction['date'] = prediction.date.dt.strftime('%Y-%m-%d')
            validate_search_source(Path(tmp)/'paths', prediction, 'open',
                                   frame.date.min(), '2025-04-01', skip_missing_predictions=True)

    def test_original_event_alignment_errors(self):
        predictions = pd.DataFrame({'date': ['2024-05-11', '2024-05-18'],
                                    'event_name': ['Card A', 'Card B']})
        path = pd.DataFrame({'date': ['2030-01-01'], 'source_date': ['2024-05-11'],
                             'source_event_name': ['Card A']})
        validate_event_alignment(path, predictions)
        with self.assertRaisesRegex(ValueError, 'Event alignment error'):
            validate_event_alignment(path, predictions, require_all_events=True)
        with self.assertRaisesRegex(ValueError, 'Event alignment error'):
            validate_event_alignment(path.assign(source_date='2024-05-12'), predictions)
        with self.assertRaisesRegex(ValueError, 'event names'):
            validate_event_alignment(path.assign(source_event_name='Wrong card'), predictions)

    def test_generated_paths_record_requested_window(self):
        frame = fixtures.SearchPathLoadingTests().frame()
        start = str(pd.to_datetime(frame.date).min().date())
        stop = str((pd.to_datetime(frame.date).max() + pd.Timedelta(days=1)).date())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frame.to_csv(root/'source.csv', index=False)
            paths = generate_path_run(root/'source.csv', root/'paths', n_paths=1,
                start_date=start, stop_date=stop, strict_numbered_months=False)
            try:
                self.assertEqual(paths.metadata['split_window']['stop_date'], stop)
                self.assertTrue(paths.metadata['split_window']['stop_date_exclusive'])
            finally:
                paths.close()

    def test_model_column_mapping_and_date_bounds(self):
        frame = pd.DataFrame({'event_date': ['2024-05-11'], 'probability': [.6]})
        result = load_model_predictions(frame, column_map={
            'event_date': 'date', 'probability': 'proba_red'}, standard_error=0.,
            start_date='2024-05-11', stop_date='2024-05-12')
        self.assertEqual(result.proba_red.iloc[0], .6)
        self.assertEqual(result.prediction_se.iloc[0], 0.)
        with self.assertRaisesRegex(ValueError, 'Predictions dates'):
            load_model_predictions(result, start_date='2024-05-10', stop_date='2024-05-11')

    def test_configured_search_and_missing_donor_preflight(self):
        frame = fixtures.SearchPathLoadingTests().frame()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            saved = generate_ordered_paths(frame, n_paths=2, odds_type=None,
                output_path=root/'paths', storage='compact', progress_every=0)
            self.assertIn('source_date_start', saved.metadata)
            saved.close()
            prediction = root/'predictions.csv'
            frame.to_csv(prediction, index=False)
            config = dict(split='val', start_date=str(pd.to_datetime(frame.date).min().date()),
                stop_date=str((pd.to_datetime(frame.date).max()+pd.Timedelta(days=1)).date()),
                paths_path=root/'paths', n_trials=1, n_paths=1, seed=42, initial_bankroll=500,
                searches=[dict(name='any_model', market='open', predictions_path=prediction,
                               params_dir=root/'params')])
            def fake_search(**kwargs):
                (kwargs['params_dir']/'search_results').mkdir(parents=True)
                return {'path_selection': {}}
            with patch('ufc_betting.BettingStrategy.workflows.run_kelly_search.run_search',
                       side_effect=fake_search) as search:
                result = run_configured_search(config)
                self.assertEqual(search.call_count, 1)
                self.assertEqual(result['any_model']['path_selection']['model_name'], 'any_model')
            frame.iloc[1:].to_csv(prediction, index=False)
            with patch('ufc_betting.BettingStrategy.workflows.run_kelly_search.run_search') as search:
                with self.assertRaisesRegex(ValueError, 'Missing predictions'):
                    run_configured_search(config)
                search.assert_not_called()


if __name__ == '__main__':
    unittest.main()
