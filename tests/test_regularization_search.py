import unittest
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ufc_betting.Models.logit.search import regularization_search as search


class RegularizationSearchTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.dates = pd.Series(np.repeat(pd.date_range('2020-01-01', periods=24, freq='7D'), 4))
        self.X = pd.DataFrame({'x': rng.normal(size=96)})
        self.y = pd.Series(np.tile([0, 1, 1, 0], 24))

    def test_completed_search_launches_training_with_saved_alphas(self):
        order = []
        results = {'train': {}, 'trainval': {}}
        with patch.object(search, 'run_split_market_searches',
                          side_effect=lambda *a, **kw: (order.append('search'), results)[1]) as tune, \
             patch.object(search.subprocess, 'run',
                          side_effect=lambda *a, **kw: order.append('train')) as train:
            actual = search.run_search_and_train(
                'train.csv', 'val.csv', 'custom_search', metric='ece', fold_half_life_days=730)
        self.assertIs(actual, results)
        self.assertEqual(order, ['search', 'train'])
        tune.assert_called_once_with('train.csv', 'val.csv', 'custom_search',
                                     metric='ece', fold_half_life_days=730)
        command = train.call_args.args[0]
        self.assertEqual(command[0], search.sys.executable)
        self.assertEqual(Path(command[1]).name, 'train_lr_models.py')
        self.assertTrue(Path(command[1]).is_file())
        self.assertEqual(Path(command[1]).parent.name, 'LogisticRegression')
        self.assertEqual(command[2:], ['--regularization-dir', str(Path('custom_search').resolve())])
        self.assertTrue(train.call_args.kwargs['check'])
        self.assertNotIn('--reports-only', command)

    def test_failed_search_never_starts_training(self):
        with patch.object(search, 'run_split_market_searches', side_effect=ValueError('failed search')), \
             patch.object(search.subprocess, 'run') as train:
            with self.assertRaisesRegex(ValueError, 'failed search'):
                search.run_search_and_train('train.csv', 'val.csv', 'output')
            train.assert_not_called()

    def test_training_failure_is_reported(self):
        with patch.object(search, 'run_split_market_searches', return_value={}), \
             patch.object(search.subprocess, 'run',
                          side_effect=search.subprocess.CalledProcessError(1, ['training'])):
            with self.assertRaises(search.subprocess.CalledProcessError):
                search.run_search_and_train('train.csv', 'val.csv', 'output')

    def test_event_folds_are_chronological_even_with_shuffled_rows(self):
        dates = self.dates.sample(frac=1, random_state=3).reset_index(drop=True)
        for train, valid in search.chronological_folds(dates, n_splits=3, gap=1):
            self.assertLess(dates.iloc[train].max(), dates.iloc[valid].min())
            self.assertFalse(set(dates.iloc[train]) & set(dates.iloc[valid]))
            self.assertEqual(len(train) % 4, 0)
            self.assertEqual(len(valid) % 4, 0)
            self.assertGreater((dates.iloc[valid].min() - dates.iloc[train].max()).days, 7)

    def test_csv_runner_exports_both_models(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.X.assign(winner=self.y, date=self.dates).to_csv(root / 'input.csv', index=False)
            result = search.run_from_csv(
                input_path=root / 'input.csv', output_dir=root / 'results',
                features=['x'], n_trials=1, n_splits=2, model_types=('logit', 'glm'),
                logit_alpha_bounds=(.5, .5), glm_alpha_bounds=(.1, .1),
                fold_half_life_days=28, metric='ece',
            )
            self.assertEqual(set(result['summary'].model_type), {'glm', 'logit'})
            config = json.loads((root / 'results/run_config.json').read_text())
            self.assertEqual(config['fold_half_life_days'], 28)
            self.assertEqual(config['objective'], 'time_weighted_fold_ece')
            self.assertEqual(config['metric'], 'ece')
            self.assertEqual(config['direction'], 'minimize')
            self.assertEqual(config['ece_n_bins'], 10)
            self.assertEqual(
                {p.name for p in (root / 'results').iterdir()},
                {'logit_best_params.json', 'glm_best_params.json',
                 'logit_folds.csv', 'glm_folds.csv', 'logit_trials.csv',
                 'glm_trials.csv', 'summary.csv', 'run_config.json'},
            )
            for name, bundle in result['bundles'].items():
                saved = json.loads((root / f'results/{name}_best_params.json').read_text())
                self.assertEqual(saved, bundle['study'].best_params)
                self.assertEqual(saved, result['best_params'][name])
                self.assertEqual(len(bundle['model'].model.endog), len(self.X))
                self.assertEqual(len(bundle['folds']), 2)
                audit = pd.read_csv(root / f'results/{name}_folds.csv')
                self.assertLess(audit.weight.iloc[0], audit.weight.iloc[-1])
                self.assertAlmostEqual(audit.normalized_weight.sum(), 1.)
                self.assertAlmostEqual(
                    np.average(audit.best_trial_objective, weights=audit.weight),
                    bundle['study'].best_value)
                row = result['summary'].set_index('model_type').loc[name]
                self.assertAlmostEqual(row.cv_brier, np.average(audit.best_trial_brier, weights=audit.weight))
                self.assertAlmostEqual(row.cv_objective,
                                       row.weighted_cv_ece)
                self.assertAlmostEqual(row.weighted_cv_ece,
                                       np.average(audit.best_trial_ece, weights=audit.weight))

    def test_ece_weights_bin_gaps_by_fight_count(self):
        y = np.r_[np.zeros(900), np.ones(100)]
        p = np.r_[np.full(900, .02), np.full(100, .8)]
        self.assertAlmostEqual(search.expected_calibration_error(y, p), .038)
        # Endpoint probabilities count, and empty bins contribute nothing.
        self.assertEqual(search.expected_calibration_error([0, 1], [0., 1.]), 0.)
        self.assertEqual(search.expected_calibration_error([1, 0], [0., 1.]), 1.)
        # Exactly 0.1 belongs in the first bin, matching the reporting convention.
        self.assertAlmostEqual(search.expected_calibration_error([0, 1], [0., .1]), .45)

    def test_ece_rejects_invalid_inputs(self):
        for y, p in [([], []), ([0], [np.nan]), ([0], [1.1]), ([2], [.5]), ([0, 1], [.5])]:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                search.expected_calibration_error(y, p)

    def test_calendar_half_life_and_equal_weight_default(self):
        dates = pd.to_datetime(['2020-01-01', '2020-01-11', '2020-01-21'])
        np.testing.assert_allclose(search.fold_time_weights(dates, 10), [.25, .5, 1.])
        np.testing.assert_array_equal(search.fold_time_weights(dates), [1., 1., 1.])
        # The relative calendar spacing matters, not date order or absolute dates.
        np.testing.assert_allclose(search.fold_time_weights(dates[::-1], 10), [1., .5, .25])
        np.testing.assert_allclose(search.fold_time_weights(dates + pd.Timedelta(days=100), 10), [.25, .5, 1.])
        for value in [0, -1, np.nan, np.inf, True]:
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'fold_half_life_days'):
                search.fold_time_weights(dates, value)

    def test_recency_weighting_changes_trial_ranking(self):
        # Alpha 1 excels early; alpha 2 excels late. Equal weights choose 1,
        # while a short half-life selects 2, using exactly the same folds.
        for half_life, expected in [(None, 1.), (14., 2.)]:
            study = search.optuna.create_study(direction='minimize')
            study.enqueue_trial({'alpha': 1.})
            study.enqueue_trial({'alpha': 2.})
            fold_scores = iter([.01, .01, .4, .3, .3, .01])
            with patch.object(search.optuna, 'create_study', return_value=study), \
                 patch.object(search, 'fit_regularized_probability', return_value=object()), \
                 patch.object(search, 'predict_regularized_probability', return_value=np.full(24, .5)), \
                 patch.object(search, 'brier_score_loss', side_effect=lambda *args: next(fold_scores)):
                result = search.search_regularization(
                    self.X, self.y, self.dates, n_trials=2, n_splits=3,
                    alpha_bounds=(1., 2.), fold_half_life_days=half_life)
            self.assertEqual(study.best_params['alpha'], expected)
            weights = result['folds'].weight
            for trial in study.trials:
                scores = trial.user_attrs['fold_brier']
                self.assertAlmostEqual(trial.value, np.average(scores, weights=weights))
                self.assertAlmostEqual(trial.user_attrs['unweighted_cv_brier'], np.mean(scores))
            self.assertEqual(study.user_attrs['fold_half_life_days'], half_life)

    def test_metric_selection_changes_winner_and_optimization_direction(self):
        # Model 1 has better Brier but misses one in four winners; model 2
        # correctly classifies all fights with less confident probabilities.
        predictions = {1.: [.1, .9, .49, .1], 2.: [.4, .6, .6, .4]}
        for half_life in (None, 14):
            for metric, expected in [('brier', 1.), ('accuracy', 2.), ('ece', 1.)]:
                study = search.optuna.create_study(
                    direction='maximize' if metric == 'accuracy' else 'minimize')
                for alpha in (1., 2.):
                    study.enqueue_trial({'alpha': alpha})
                with patch.object(search.optuna, 'create_study', return_value=study), \
                     patch.object(search, 'fit_regularized_probability',
                                  side_effect=lambda *a, **kw: kw['alpha']), \
                     patch.object(search, 'predict_regularized_probability',
                                  side_effect=lambda model, X: np.tile(predictions[model], len(X)//4)):
                    result = search.search_regularization(
                        self.X, self.y, self.dates, n_trials=2, n_splits=3,
                        alpha_bounds=(1., 2.), fold_half_life_days=half_life,
                        metric=metric)
                self.assertEqual(study.best_params['alpha'], expected)
                self.assertEqual(study.trials[0].user_attrs['fold_accuracy'], [.75]*3)
                self.assertEqual(study.trials[1].user_attrs['fold_accuracy'], [1.]*3)
                for trial in study.trials:
                    attrs = trial.user_attrs
                    self.assertAlmostEqual(trial.value, attrs[f'weighted_cv_{metric}'])
                self.assertEqual(study.user_attrs['metric'], metric)
                self.assertEqual(study.direction.name, 'MAXIMIZE' if metric == 'accuracy' else 'MINIMIZE')

    def test_invalid_metrics_fail_before_fitting(self):
        for metric in ('combined', 'auc', '', None):
            with self.subTest(metric=metric), patch.object(search, '_preprocessor') as preprocess:
                with self.assertRaisesRegex(ValueError, 'metric must be'):
                    search.search_regularization(self.X, self.y, self.dates, metric=metric)
                preprocess.assert_not_called()

    def test_both_models_minimize_fold_brier_and_preprocess_training_only(self):
        for model_type in ('logit', 'glm'):
            with self.subTest(model_type=model_type), patch.object(
                search, '_preprocessor', wraps=search._preprocessor
            ) as preprocess:
                result = search.search_regularization(
                    self.X, self.y, self.dates, model_type=model_type,
                    n_trials=2, n_splits=3, alpha_bounds=(0.1, 0.2))
                study = result['study']
                self.assertEqual(study.direction.name, 'MINIMIZE')
                self.assertEqual(set(study.best_params),
                                 {'alpha'} if model_type == 'logit' else {'alpha', 'L1_wt'})
                self.assertAlmostEqual(study.best_value,
                                       np.mean(study.best_trial.user_attrs['fold_brier']))
                self.assertEqual([len(c.args[0]) for c in preprocess.call_args_list], [24, 48, 72, 96])

    def test_monthly_holdouts_do_not_enter_their_own_search(self):
        frame = self.X.assign(winner=self.y, date=self.dates)
        builder = SimpleNamespace(all_processed_df=frame, selected_feats=['x'],
                                  target_col='winner', date_col='date', start_date=pd.Timestamp('2020-05-01'))
        with patch.object(search, 'search_regularization', wraps=search.search_regularization) as tune:
            result = search.walk_forward_regularization(
                builder, n_trials=1, n_splits=2,
                logit_alpha_bounds=(0.5, 0.5), glm_alpha_bounds=(0.1, 0.1),
                fold_half_life_days=30, metric='accuracy')
        for call, row in zip(tune.call_args_list, result['monthly_results'].itertuples()):
            self.assertTrue((call.args[2] < row.training_cutoff).all())
            self.assertEqual(call.kwargs['fold_half_life_days'], 30)
            self.assertEqual(call.kwargs['metric'], 'accuracy')
        counts = result['predictions'].groupby(['model_type', 'source_index']).size()
        self.assertTrue((counts == 1).all())
        self.assertEqual(len(result['predictions']), 2 * (self.dates >= builder.start_date).sum())
        self.assertTrue(result['summary'].holdout_brier.between(0, 1).all())


if __name__ == '__main__':
    unittest.main()
