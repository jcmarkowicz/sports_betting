import json
from functools import partial
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ufc_betting.Models.AutoGluon.train import run_stage
from ufc_betting.Models.AutoGluon.train import load_run_data
from ufc_betting.Models.AutoGluon.train import remove_previous_run
from ufc_betting.Models.AutoGluon.train import main
from ufc_betting.Models.AutoGluon.train import read_split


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
    def test_configured_run_exports_predictions_and_lasso_provenance(self):
        class ConfigPredictor(RecordingPredictor):
            def predict_proba(self, data, model):
                self.prediction_columns = list(data.columns)
                return pd.DataFrame({0: .4, 1: .6}, index=data.index)

        module = 'ufc_betting.Models.AutoGluon.train'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / 'input' / 'splits'
            splits.mkdir(parents=True)
            ranking = root / 'ranked_features.csv'
            pd.DataFrame({'feature': ['x', 'zero'], 'vanish_index': [5, 0]}).to_csv(ranking, index=False)
            for name, dates in [('train', ['2020-01-01', '2020-01-02']),
                                ('val', ['2021-01-01', '2021-01-02'])]:
                pd.DataFrame(dict(date=dates, winner=[0, 1], x=[1, 2],
                                  proba_fair_open_diff=[.1, -.1])).to_csv(splits / f'{name}.csv', index=False)
            with patch(module + '.run_stage', new=partial(run_stage, predictor_class=ConfigPredictor)), \
                 patch('ufc_betting.Models.AutoGluon.check_gpu.check_gpu', return_value={'checked': True}):
                result = main(dict(input_dir=str(root / 'input'), odds='open',
                                   ranked_features_path=str(ranking),
                                   output_dir=str(root / 'models'),
                                   prediction_output_dir=str(root / 'predictions'), skip_importance=True))
            model_dir = Path(result['model_output'])
            prediction_dir = Path(result['prediction_output'])
            self.assertTrue((model_dir / 'completion.json').is_file())
            self.assertTrue((prediction_dir / 'predictions.csv').is_file())
            audit = json.loads((prediction_dir / 'training_metadata.json').read_text())
            self.assertEqual(audit['features'], ['x', 'proba_fair_open_diff'])
            self.assertEqual(audit['lasso_source']['filter'], 'vanish_index > 0')
            self.assertEqual(audit['settings']['ranked_features_path'], str(ranking.resolve()))
            self.assertEqual(audit['train_end'], '2020-01-02 00:00:00')
            self.assertEqual(len(pd.read_csv(prediction_dir / 'predictions.csv')), 2)

    def test_voids_predicted_but_not_fitted_or_scored(self):
        history = self.frame.iloc[:16].copy()
        history.loc[history.index[0], 'winner'] = 2
        evaluation = self.frame.iloc[16:].copy()
        evaluation.loc[evaluation.index[-1], 'winner'] = 3
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            run_stage(history, evaluation, ['x'], output, predictor_class=RecordingPredictor)
            predictor = RecordingPredictor.instances[-1]
            self.assertTrue(predictor.fit_args['train_data'].winner.isin([0, 1]).all())
            self.assertTrue(predictor.importance_args['data'].winner.isin([0, 1]).all())
            exported = pd.read_csv(output / 'predictions.csv')
            self.assertEqual(len(exported), len(evaluation))
            self.assertEqual(exported.winner.tolist(), evaluation.winner.tolist())
            self.assertTrue(exported.proba_red.notna().all())
            cfg = json.loads((output / 'run_config.json').read_text())
            self.assertEqual(cfg['evaluation_scored_rows'], 3)

    def test_regenerated_split_derives_binary_columns_without_old_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'train.csv'
            self.frame.assign(elo_pred=1).to_csv(path, index=False)
            with patch('ufc_betting.Models.AutoGluon.train.add_ranked_feature_columns') as old_source:
                result = read_split(path, ['x', 'elo_pred_1'], strict_features=True)
                self.assertTrue(result.elo_pred_1.eq(1).all())
                with self.assertRaises(ValueError):
                    read_split(path, ['missing_stat'], strict_features=True)
                old_source.assert_not_called()

    def test_dictionary_settings_reach_training_and_keep_opening_feature(self):
        module = 'ufc_betting.Models.AutoGluon.train'
        with patch(module + '.load_stat_features', return_value=['x', 'proba_fair_close1_diff']), \
             patch(module + '.load_run_data', return_value=(self.frame, self.frame)) as data, \
             patch(module + '.run_stage') as stage, \
             patch(module + '.remove_previous_run') as remove, \
             patch(module + '.write_json'), \
             patch('ufc_betting.Models.AutoGluon.check_gpu.check_gpu', return_value={}):
            main(dict(odds='close2', train_set='train+val', eval_set='test',
                      skip_importance=True, time_limit=123, auto_stack=False,
                      dynamic_stacking=False, num_stack_levels=0))
        features = ['x', 'proba_fair_open_diff', 'proba_fair_close2_diff']
        data.assert_called_once_with('train+val', 'test', features, odds='close2')
        self.assertEqual(stage.call_args.args[2], features)
        self.assertEqual(stage.call_args.kwargs['time_limit'], 123)
        self.assertFalse(stage.call_args.kwargs['compute_importance'])
        self.assertFalse(stage.call_args.kwargs['dynamic_stacking'])
        self.assertEqual(stage.call_args.kwargs['num_stack_levels'], 0)
        self.assertEqual(remove.call_args.args[0].parts[-3:],
                         ('close2', 'extreme_quality', 'trainval_test'))

    def test_invalid_dictionary_fails_before_loading_or_overwriting(self):
        with patch('ufc_betting.Models.AutoGluon.train.load_stat_features') as load:
            for config in ({'odd': 'close1'}, {'odds': 'closing'}, {'skip_importance': 'False'}):
                with self.assertRaises(ValueError):
                    main(config)
            load.assert_not_called()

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
                   side_effect=lambda path, features, **kwargs: splits[path.stem]) as reader:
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

    def test_closing_runs_read_their_market_splits(self):
        for market in ('close1', 'close2'):
            with patch('ufc_betting.Models.AutoGluon.train.read_split',
                       side_effect=[self.frame.iloc[:12], self.frame.iloc[12:]]) as reader:
                load_run_data('train', 'val', ['x'], odds=market)
                self.assertEqual([call.args[0].name for call in reader.call_args_list],
                                 [f'train_{market}.csv', f'val_{market}.csv'])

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
