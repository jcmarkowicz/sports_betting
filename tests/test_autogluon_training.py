import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ufc_betting.Models.AutoGluon.train import run_stage
from ufc_betting.Models.AutoGluon.train import load_run_data
from ufc_betting.Models.AutoGluon.train import remove_previous_run


class RecordingPredictor:
    instances = []

    def __init__(self, **kwargs):
        self.model_best = 'GBM'
        self.instances.append(self)

    def fit(self, **kwargs):
        self.fit_args = kwargs
        return self

    def refit_full(self, **kwargs):
        raise AssertionError('The original ensemble must not be refitted')

    def leaderboard(self, **kwargs):
        return pd.DataFrame({'model': ['GBM']})

    def info(self):
        return {'model_info': {'GBM': {'features': ['x']}}}

    def predict_proba(self, data, model):
        assert model == 'GBM'
        assert list(data.columns) == ['x']
        return pd.DataFrame({0: .4, 1: .6}, index=data.index)

    def feature_importance(self, **kwargs):
        self.importance_args = kwargs
        return pd.DataFrame({'importance': [.1]}, index=['x'])


class AutoGluonTrainingTests(unittest.TestCase):
    def test_overwrite_removes_only_matching_run(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            run = base / 'open' / 'extreme_quality' / 'train_val'
            sibling = run.with_name('trainval_test')
            run.mkdir(parents=True)
            sibling.mkdir()
            (run / 'old_model.pkl').write_text('old')
            remove_previous_run(run, base)
            self.assertFalse(run.exists())
            self.assertTrue(sibling.exists())
            with self.assertRaises(ValueError):
                remove_previous_run(base, base)
            with self.assertRaises(ValueError):
                remove_previous_run(base.parent, base)

    def setUp(self):
        self.frame = pd.DataFrame({
            'date': pd.date_range('2020-01-01', periods=10).repeat(2),
            'winner': [0, 1] * 10, 'x': range(20),
        })

    def test_selected_training_and_evaluation_sets(self):
        splits = {'train': self.frame.iloc[:12], 'val': self.frame.iloc[12:16],
                  'test': self.frame.iloc[16:]}
        with patch('ufc_betting.Models.AutoGluon.train.read_split',
                   side_effect=lambda path, features: splits[path.stem]) as reader:
            history, evaluation = load_run_data('train', 'test', ['x'])
            self.assertEqual(len(history), 12)
            self.assertEqual(len(evaluation), 4)
            self.assertEqual([call.args[0].stem for call in reader.call_args_list], ['train', 'test'])
            history, evaluation = load_run_data('train+val', 'test', ['x'])
            self.assertEqual(len(history), 16)
            self.assertEqual(len(evaluation), 4)

    def test_cannot_evaluate_on_training_validation_rows(self):
        with self.assertRaisesRegex(ValueError, 'included in training'):
            load_run_data('train+val', 'val', ['x'])

    def test_original_model_preserved_and_evaluation_labels_excluded(self):
        history, evaluation = self.frame.iloc[:16], self.frame.iloc[16:].copy()
        with tempfile.TemporaryDirectory() as directory:
            for name in ('a', 'b'):
                run_stage(history, evaluation, ['x'], Path(directory) / name,
                          predictor_class=RecordingPredictor)
                evaluation['winner'] = 1 - evaluation['winner']
            a, b = RecordingPredictor.instances[-2:]
            pd.testing.assert_frame_equal(a.fit_args['train_data'], b.fit_args['train_data'])
            pd.testing.assert_frame_equal(a.fit_args['train_data'], history[['x', 'winner']])
            self.assertNotIn('tuning_data', a.fit_args)
            self.assertEqual(a.fit_args['feature_prune_kwargs'], {})
            self.assertFalse(a.fit_args['refit_full'])
            self.assertFalse(a.fit_args['set_best_to_refit_full'])
            self.assertTrue(a.fit_args['save_bag_folds'])
            self.assertEqual(a.importance_args['model'], 'GBM')
            selection = json.loads((Path(directory) / 'a' / 'model_selection.json').read_text())
            self.assertEqual(selection['evaluation_model'], 'GBM')
            self.assertFalse(selection['refit_full'])
            self.assertEqual(a.fit_args['presets'], 'extreme_quality')
            self.assertTrue(a.fit_args['auto_stack'])
            self.assertTrue(a.fit_args['dynamic_stacking'])
            self.assertIsNone(a.fit_args['num_stack_levels'])
            self.assertEqual(a.fit_args['num_gpus'], 1)
            self.assertNotIn('use_bag_holdout', a.fit_args)
            self.assertNotIn('hyperparameters', a.fit_args)
            self.assertTrue((Path(directory) / 'a' / 'completion.json').exists())
            metrics = json.loads((Path(directory) / 'a' / 'metrics.json').read_text())
            self.assertGreater(metrics['log_loss'], 0)

    def test_overlapping_dates_fail_before_training(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'chronological'):
                run_stage(self.frame, self.frame, ['x'], Path(directory) / 'run',
                          predictor_class=RecordingPredictor)


if __name__ == '__main__':
    unittest.main()
