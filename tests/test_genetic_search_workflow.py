import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pandas as pd
from ufc_betting.Models.FeatureSelection.GeneticSearch import workflow as w


class GeneticWorkflowTests(unittest.TestCase):
    def inputs(self, **overrides):
        from ufc_betting.Models.FeatureSelection.GeneticSearch import search_config
        values = {name: value for name, value in vars(search_config).items() if name.isupper()}
        values.update(overrides)
        return SimpleNamespace(**values)

    def setUp(self):
        rng = np.random.default_rng(2)
        dates = np.repeat(pd.date_range('2020-01-01', '2021-05-31', freq='7D'), 4)
        self.data = pd.DataFrame(dict(date=dates, market=rng.uniform(.3, .7, len(dates)),
                                      x=rng.normal(size=len(dates)),
                                      winner=np.tile([0, 1, 0, 1], len(dates) // 4),
                                      dr=2., db=2.))
        self.cfg = w.SearchConfig(population_size=3, elite_count=1, max_generations=2,
                                  inner_validation_start_date='2020-05-01',
                                  patience=1, inner_months=2,
                                  min_train_events=5, penalty_min=.01, penalty_max=.02)

    def test_folds_keep_events_together_and_past_only(self):
        history = self.data.loc[self.data.date < '2021-01-01'].sample(frac=1)
        folds = w.build_inner_folds(history, pd.Timestamp('2021-01-01'), self.cfg)
        seen = set()
        for train, valid in folds:
            self.assertLess(train.date.max(), valid.date.min())
            self.assertFalse(set(valid.index) & seen)
            seen.update(valid.index)
            self.assertTrue((valid.groupby('date').size() == 4).all())

    def test_pooled_loss_is_fight_weighted(self):
        a = self.data.iloc[:4].copy()
        b = self.data.iloc[:12].copy()
        with patch.object(w, 'fit_bundle', return_value={}), patch.object(
                w, 'predict_bundle', side_effect=[np.full(4, .5), np.full(12, .8)]):
            result = w.score_candidate(w.Candidate((), .01), [(a, a), (a, b)], ['market'])
        expected = (4 * w.binary_log_loss(a.winner, np.full(4, .5)) +
                    12 * w.binary_log_loss(b.winner, np.full(12, .8))) / 16
        self.assertAlmostEqual(result['fitness'], -expected)

    def test_outer_labels_do_not_change_search_or_predictions_and_bundle_reloads(self):
        periods = w.calendar_periods('2021-01-01', '2021-03-01', 2)
        changed = self.data.copy()
        changed.loc[changed.date >= '2021-01-01', 'winner'] = 1 - changed.winner
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / 'a', Path(tmp) / 'b'
            p1 = w.run_workflow(self.data, ['x'], ['market'], periods, a, self.cfg,
                                market_probability_col='market', offered_odds_cols=['dr', 'db'])
            p2 = w.run_workflow(changed, ['x'], ['market'], periods, b, self.cfg)
            np.testing.assert_array_equal(p1.proba_red, p2.proba_red)
            self.assertEqual((a / '000_2021-01-01/winner.json').read_text(),
                             (b / '000_2021-01-01/winner.json').read_text())
            import pickle
            with (a / '000_2021-01-01/model.pkl').open('rb') as f:
                bundle = pickle.load(f)
            np.testing.assert_array_equal(w.predict_bundle(bundle, p1), p1.proba_red)
            events = pd.read_csv(a / 'fixed_policy_events.csv')
            self.assertTrue((events.exposure <= .05 + 1e-12).all())
            self.assertTrue((a / 'completion.json').exists())

    def test_patience_and_cache_with_finite_candidate_space(self):
        cfg = w.SearchConfig(population_size=4, elite_count=1, max_generations=10,
                             inner_validation_start_date='2020-05-01',
                             patience=2, inner_months=2,
                             min_train_events=5, penalty_min=.01, penalty_max=.01)
        with patch.object(w, 'score_candidate', return_value=dict(
                fitness=-.5, fold_losses=[.5, .5], error=None)) as score:
            result = w.genetic_search(self.data[self.data.date < '2021-01-01'],
                                     '2021-01-01', ['x'], ['market'], cfg)
        self.assertEqual(result['stop_reason'], 'patience')
        self.assertEqual(len(result['generations']), 3)
        self.assertEqual(score.call_count, 2)

    def test_future_history_and_overlap_rejected(self):
        with self.assertRaisesRegex(ValueError, 'strictly precede'):
            w.genetic_search(self.data, '2021-01-01', ['x'], ['market'], self.cfg)
        with self.assertRaisesRegex(ValueError, 'non-overlapping'):
            w.run_workflow(self.data, ['x'], ['market'],
                           [('2021-01-01', '2021-04-01'), ('2021-03-01', '2021-06-01')],
                           'unused', self.cfg)

    def test_alpha_scales_with_fold_rows(self):
        with patch.object(w, 'fit_regularized_probability', return_value=object()) as fit:
            w.fit_bundle(self.data.iloc[:20], w.Candidate(('x',), .01), ['market'], 'winner')
        self.assertAlmostEqual(fit.call_args.kwargs['alpha'], .2)

    def test_inner_window_shifts_and_covers_exactly_its_eligible_fights(self):
        for cutoff in ['2021-01-01', '2021-03-01']:
            history = self.data.loc[self.data.date < cutoff]
            start = w.shifted_inner_start('2020-05-01', '2021-01-01', cutoff)
            folds = w.build_inner_folds(history, pd.Timestamp(cutoff), self.cfg,
                                        validation_start=start)
            indices = [idx for _, valid in folds for idx in valid.index]
            expected = set(history.loc[history.date >= start].index)
            self.assertEqual(set(indices), expected)
            self.assertEqual(len(indices), len(set(indices)))
            self.assertEqual(len(folds), 4)
        self.assertEqual(start, pd.Timestamp('2020-07-01'))

    def test_configured_start_is_not_silently_moved_when_history_is_short(self):
        with self.assertRaisesRegex(ValueError, 'Insufficient training'):
            w.build_inner_folds(self.data[self.data.date < '2021-01-01'],
                                pd.Timestamp('2021-01-01'), self.cfg,
                                validation_start='2020-01-02')

    def test_calendar_shift_and_invalid_start(self):
        self.assertEqual(w.shifted_inner_start('2022-05-11', '2024-05-11', '2024-08-11'),
                         pd.Timestamp('2022-08-11'))
        with self.assertRaises(ValueError):
            w.shifted_inner_start('2024-05-11', '2024-05-11', '2024-08-11')

    def test_completed_outer_data_enters_next_search_and_final_fit(self):
        periods = w.calendar_periods('2021-01-01', '2021-05-01', 2)
        original = w.genetic_search
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                w, 'genetic_search', wraps=original) as search:
            w.run_workflow(self.data, ['x'], ['market'], periods, Path(tmp)/'run', self.cfg)
            first_history = search.call_args_list[0].args[0]
            second_history = search.call_args_list[1].args[0]
            self.assertTrue((first_history.date < periods[0][0]).all())
            self.assertTrue((second_history.date < periods[1][0]).all())
            completed = self.data.loc[(self.data.date >= periods[0][0]) &
                                      (self.data.date < periods[0][1])]
            self.assertEqual(len(second_history) - len(first_history), len(completed))
            saved = json.loads((Path(tmp)/'run/001_2021-03-01/winner.json').read_text())
            self.assertEqual(saved['train_rows'], len(second_history))
            self.assertEqual(pd.Timestamp(saved['inner_validation_start']),
                             pd.Timestamp('2020-07-01'))
            self.assertEqual(pd.Timestamp(saved['inner_validation_end_exclusive']),
                             pd.Timestamp('2021-03-01'))

    def test_main_loads_only_train_and_validation_and_rejects_test_dates(self):
        from ufc_betting.Models.FeatureSelection.GeneticSearch import configured_search as main
        cfg = self.inputs()
        train = pd.DataFrame({'date': ['2015-05-04'], 'fighter_red': ['a'], 'fighter_blue': ['b']})
        val = pd.DataFrame({'date': ['2024-05-11', '2026-02-07'],
                            'fighter_red': ['c', 'd'], 'fighter_blue': ['e', 'f']})
        with patch.object(main.pd, 'read_csv', side_effect=[train, val]) as read:
            data = main.load_development_data(cfg)
            self.assertEqual(len(data), 3)
            self.assertEqual([c.args[0] for c in read.call_args_list],
                             [cfg.TRAIN_INPUT_PATH, cfg.VALIDATION_INPUT_PATH])
        bad = pd.DataFrame({'date': [main.TEST_START_DATE]})
        with patch.object(main.pd, 'read_csv', side_effect=[train, bad]):
            with self.assertRaisesRegex(ValueError, 'outside configured boundaries'):
                main.load_development_data(cfg)

    def test_main_omits_empty_trailing_validation_block(self):
        from ufc_betting.Models.FeatureSelection.GeneticSearch import configured_search as main
        data = pd.DataFrame({'date': pd.to_datetime(['2026-02-07']), 'winner': [1],
                             'proba_fair_open_diff': [.1], 'proba_fair_close1_diff': [.2],
                             'reach_diff': [1], 'age_red': [30], 'age_blue': [31],
                             'dec_open_red': [2.], 'dec_open_blue': [2.],
                             'dec_close1_red': [2.], 'dec_close1_blue': [2.]})
        cfg = self.inputs(WALK_FORWARD_START_DATE='2026-01-11', WALK_FORWARD_END_DATE='2026-02-21',
                          WALK_FORWARD_MONTHS=1)
        periods = main.evaluation_periods(data, ['reach_diff', 'age_red', 'age_blue'], cfg)
        self.assertEqual(len(periods), 1)
        self.assertEqual(periods[0][1], pd.Timestamp('2026-02-11'))

    def test_ranked_features_take_first_rows_before_exclusion(self):
        from ufc_betting.Models.FeatureSelection.GeneticSearch import configured_search as main
        ranked = pd.DataFrame({'feature': ['proba_fair_open_diff', 'x', 'y', 'z'],
                               'vanish_index': [1, 1, 1, 1]})
        cfg = self.inputs(RANKED_FEATURE_LIMIT=3)
        with patch.object(main.pd, 'read_csv', side_effect=[ranked, pd.DataFrame(columns=['x', 'y', 'z'])]):
            self.assertEqual(main.load_optional_features(cfg), ['x', 'y'])

    def test_ranked_feature_join_preserves_cohort_and_existing_values(self):
        from ufc_betting.Models.FeatureSelection.GeneticSearch import configured_search as main
        data = pd.DataFrame({'date': pd.to_datetime(['2024-01-01']),
                             'fighter_red': ['a'], 'fighter_blue': ['b'], 'market': [.6],
                             'dec_open_red': [2.], 'dec_open_blue': [2.]})
        source = data.assign(x=3., elo_pred=1, market=.1)
        cfg = self.inputs(MANDATORY_FEATURES=['market'], EVALUATION_MARKET='open',
                          SEARCH_CONFIG=replace(self.cfg, evaluation_market='open'),
                          FULL_FEATURES_PATH=Path('full_features.csv'))
        with patch.object(main.pd, 'read_csv', return_value=source):
            actual = main.add_ranked_feature_columns(data, ['x', 'elo_pred_1'], cfg)
        self.assertEqual(len(actual), 1)
        self.assertEqual(actual.market.iloc[0], .6)
        self.assertEqual(actual.elo_pred_1.iloc[0], 1)
        self.assertEqual(actual.x.iloc[0], 3.)


if __name__ == '__main__':
    unittest.main()
