"""Opening-model training and closing-market genetic fitness contracts."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from ufc_betting.Models.FeatureSelection.GeneticSearch import workflow as w


class GeneticEvaluationMarketTests(unittest.TestCase):
    def config(self, **kwargs):
        return w.SearchConfig(population_size=3, elite_count=1, max_generations=1,
            patience=1, min_train_events=2, min_bets_per_fold=1, island_count=1,
            max_optional_features=1, penalty_min=.02, penalty_max=.02, **kwargs)

    def test_closing_prediction_substitutes_before_using_opening_transform(self):
        train = pd.DataFrame({'proba_fair_open_diff': [-.3, -.1, .1, .3],
                              'strength': [1., 2., 3., 4.], 'winner': [0, 1, 0, 1]})
        candidate = w.Candidate(('strength',), .02)
        with patch.object(w, 'fit_regularized_probability', return_value=object()) as fit:
            bundle = w.fit_bundle(train, candidate, ['proba_fair_open_diff'], 'winner',
                                  evaluation_market='close1')
        self.assertEqual(list(fit.call_args.args[0]), ['proba_fair_open_diff', 'strength'])
        valid = train.assign(proba_fair_close1_diff=[.2, .4, -.2, -.4])
        original = valid.copy(deep=True)
        with patch.object(w, 'predict_regularized_probability', return_value=np.full(4, .6)) as predict:
            w.predict_bundle(bundle, valid)
        substituted = valid.assign(proba_fair_open_diff=valid.proba_fair_close1_diff)
        expected = bundle['preprocessing'].transform(substituted[bundle['features']])
        pd.testing.assert_frame_equal(predict.call_args.args[1], expected)
        pd.testing.assert_frame_equal(valid, original)

    def test_fitness_compounds_combined_moneyline_and_parlay_profit_once_per_event(self):
        valid = pd.DataFrame(dict(date=pd.to_datetime(['2025-01-01']*2 + ['2025-01-02']*2),
            winner=[1, 0, 0, 1], probability=[.6, .65, .55, .7],
            dec_close1_red=2., dec_close1_blue=2.))
        cfg = self.config(evaluation_market='close1', drawdown_penalty=0, instability_penalty=0)
        with patch.object(w, 'fit_bundle', return_value={}) as fit, \
             patch.object(w, 'predict_bundle', side_effect=lambda bundle, rows: rows.probability.to_numpy()):
            result = w.score_candidate(w.Candidate((), .02), [(valid, valid)], ['market'], cfg=cfg)
            shuffled = valid.iloc[[3, 0, 2, 1]]
            reordered = w.score_candidate(w.Candidate((), .02), [(valid, shuffled)], ['market'], cfg=cfg)
        self.assertIsNone(result['error'])
        self.assertEqual(fit.call_args.kwargs['evaluation_market'], 'close1')
        # Event 1: .15 - .225 - .14 parlay. Event 2: -.075 + .30 - .135 parlay.
        expected = np.log1p([-.215, .09]).mean()
        self.assertAlmostEqual(result['fitness'], expected)
        self.assertAlmostEqual(result['fold_drawdowns'][0], .215)
        self.assertAlmostEqual(reordered['fitness'], result['fitness'])

    def test_invalid_market_and_mixed_prices_fail_early(self):
        with self.assertRaisesRegex(ValueError, 'evaluation_market'):
            self.config(evaluation_market='wrong')
        with self.assertRaisesRegex(ValueError, 'must match'):
            w.evaluation_odds_columns(self.config(evaluation_market='close2'),
                                      ('dec_open_red', 'dec_open_blue'))

    def test_real_fitted_coefficients_and_scaler_stay_on_opening_inputs(self):
        rng = np.random.default_rng(35)
        n = 100
        opening = rng.uniform(-.5, .5, n)
        train = pd.DataFrame(dict(proba_fair_open_diff=opening,
            proba_fair_close1_diff=-opening, proba_fair_close2_diff=opening/2,
            strength=rng.normal(size=n),
            winner=rng.binomial(1, 1/(1+np.exp(-3*opening)))))
        candidate = w.Candidate(('strength',), .02)
        bundles = [w.fit_bundle(train, candidate, ['proba_fair_open_diff'], 'winner',
                               evaluation_market=market) for market in ('close1', 'close2')]
        np.testing.assert_array_equal(bundles[0]['model'].params, bundles[1]['model'].params)
        np.testing.assert_array_equal(bundles[0]['preprocessing'].scaler.mean_,
                                      bundles[1]['preprocessing'].scaler.mean_)
        for bundle in bundles:
            self.assertEqual(bundle['model_market'], 'open')
            self.assertEqual(list(bundle['preprocessing'].scaler.feature_names_in_),
                             ['proba_fair_open_diff', 'strength'])
            before = bundle['model'].params.copy()
            with patch.object(w, 'fit_regularized_probability', side_effect=AssertionError('refit')), \
                 patch.object(bundle['preprocessing'], 'fit_transform', side_effect=AssertionError('refit scaler')):
                actual = w.predict_bundle(bundle, train)
            np.testing.assert_array_equal(before, bundle['model'].params)
            raw = train.assign(proba_fair_open_diff=train[f"proba_fair_{bundle['evaluation_market']}_diff"])
            expected = w.predict_regularized_probability(bundle['model'],
                bundle['preprocessing'].transform(raw[bundle['features']]))
            np.testing.assert_array_equal(actual, expected)
        self.assertFalse(np.allclose(w.predict_bundle(bundles[0], train),
                                     w.predict_bundle(bundles[1], train)))

    def test_missing_closing_inputs_only_filter_evaluation_not_training(self):
        rng = np.random.default_rng(8)
        n = 48
        frame = pd.DataFrame(dict(date=np.repeat(pd.date_range('2025-01-01', periods=12, freq='7D'), 4),
            winner=np.tile([0, 1, 0, 1], 12), x=rng.normal(size=n),
            proba_fair_open_diff=rng.uniform(-.3, .3, n),
            proba_fair_close1_diff=rng.uniform(-.2, .4, n)))
        for market in ('open', 'close1'):
            for side in ('red', 'blue'):
                frame[f'dec_{market}_{side}'] = 2.4
        frame.loc[:11, ['proba_fair_close1_diff', 'dec_close1_red']] = np.nan
        frame.loc[24, 'dec_close1_red'] = np.nan
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.object(w, 'fit_bundle', wraps=w.fit_bundle) as fit:
            predictions = w.run_workflow(frame, ['x'], ['proba_fair_open_diff'],
                [('2025-02-05', '2025-03-01')], Path(tmp)/'run',
                cfg=self.config(evaluation_market='close1'))
            for call in fit.call_args_list:
                history = call.args[0]
                self.assertEqual(len(history), 20)
                self.assertEqual(history.proba_fair_close1_diff.isna().sum(), 12)
            self.assertEqual(len(predictions), 15)
            self.assertFalse(predictions.dec_close1_red.isna().any())
            winner = json.loads((Path(tmp)/'run/000_2025-02-05/winner.json').read_text())
            self.assertEqual(winner['train_rows'], 20)

    def test_closing_features_cannot_be_used_to_fit_an_opening_candidate(self):
        with self.assertRaisesRegex(ValueError, 'opening-model training features'):
            w.fit_bundle(pd.DataFrame(), w.Candidate(('proba_fair_close1_diff',), .02),
                         ['proba_fair_open_diff'], 'winner', evaluation_market='close1')

    def test_small_walk_forward_run_saves_matching_market_bundle_predictions_and_reports(self):
        rng = np.random.default_rng(8)
        n = 48
        frame = pd.DataFrame(dict(date=np.repeat(pd.date_range('2025-01-01', periods=12, freq='7D'), 4),
            winner=np.tile([0, 1, 0, 1], 12), x=rng.normal(size=n),
            proba_fair_open_diff=rng.uniform(-.3, .3, n),
            proba_fair_close1_diff=rng.uniform(-.2, .4, n),
            proba_fair_close2_diff=rng.uniform(-.4, .2, n)))
        for market in ('open', 'close1', 'close2'):
            for side in ('red', 'blue'):
                frame[f'dec_{market}_{side}'] = 2.4
        for market in ('open', 'close1', 'close2'):
            with self.subTest(market=market), tempfile.TemporaryDirectory() as tmp, \
                 redirect_stdout(io.StringIO()):
                root = Path(tmp)/'run'
                predictions = w.run_workflow(frame, ['x'], ['proba_fair_open_diff'],
                    [('2025-02-05', '2025-03-01')], root,
                    cfg=self.config(evaluation_market=market))
                metadata = json.loads((root/'run_config.json').read_text())
                self.assertEqual(metadata['evaluation_market'], market)
                self.assertEqual(metadata['fitness_version'], 'event_compounded_v2')
                self.assertEqual(metadata['offered_odds_cols'], [f'dec_{market}_red', f'dec_{market}_blue'])
                self.assertTrue(predictions.evaluation_market.eq(market).all())
                import pickle
                with (root/'000_2025-02-05/model.pkl').open('rb') as stream:
                    bundle = pickle.load(stream)
                self.assertIn('proba_fair_open_diff', bundle['features'])
                self.assertNotIn(f'proba_fair_{market}_diff', bundle['features'][1:])
                np.testing.assert_allclose(w.predict_bundle(bundle, predictions), predictions.proba_red)
                bets = pd.read_csv(root/'fixed_policy_bets.csv')
                selected = np.where(bets.chosen_red, bets[f'dec_{market}_red'], bets[f'dec_{market}_blue'])
                np.testing.assert_allclose(bets.chosen_odds, selected)


if __name__ == '__main__':
    unittest.main()
