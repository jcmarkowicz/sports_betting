import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from ufc_betting.Models.AutoGluon.parlay_workflow import (
    GROUP, LABEL, build_parlay_rows, parlay_feature_names, predict_parlays,
    select_validation_bets, run_parlay_training, load_parlay_report, unfiltered_selection_accuracy,
    attach_fair_open_odds,
)


def card(date='2020-01-01', void=False):
    return pd.DataFrame(dict(date=[date] * 2, event_name=['UFC example'] * 2,
        fighter_red=['a', 'c'], fighter_blue=['b', 'd'], winner=[1, 2 if void else 1],
        dec_open_red=[2., 2.], dec_open_blue=[3., 3.],
        dec_fair_open_red=[2., 2.], dec_fair_open_blue=[3., 3.], x=[1., 2.]))


class ParlayPredictor:
    instances = []

    def __init__(self, **kwargs):
        self.init_args = kwargs
        self.model_best = 'test_model'
        self.instances.append(self)

    def fit(self, **kwargs):
        self.fit_args = kwargs
        return self

    def predict_proba(self, data, model=None):
        # BB, BR, RB, RR; normalized probabilities favor RR, EV favors BB.
        index = data.leg1_choice_red * 2 + data.leg2_choice_red
        p = np.array([.2, .15, .25, .4])[index]
        return pd.DataFrame({0: 1 - p, 1: p}, index=data.index)

    def leaderboard(self, **kwargs):
        return pd.DataFrame({'model': [self.model_best]})


class ParlayTests(unittest.TestCase):
    def predictions(self, fights=None):
        rows = build_parlay_rows(card() if fights is None else fights, ['x'])
        return predict_parlays(ParlayPredictor(), rows, parlay_feature_names(['x']))

    def test_four_choices_per_pair_with_correct_targets_prices_and_features(self):
        rows = build_parlay_rows(card(), ['x'])
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[LABEL].tolist(), [0, 0, 0, 1])
        self.assertEqual(rows.parlay_decimal_odds.tolist(), [9., 6., 6., 4.])
        self.assertEqual(rows.leg1_fighter.tolist(), ['b', 'b', 'a', 'a'])
        self.assertTrue(rows.leg1__x.eq(1).all())
        self.assertTrue(rows.leg2__x.eq(2).all())
        self.assertEqual(rows.ticket_id.nunique(), 4)
        self.assertEqual(len(parlay_feature_names(['x'])), 7)

    def test_never_combines_fights_from_different_cards_and_order_is_stable(self):
        fights = pd.concat([card(), card('2020-01-02')], ignore_index=True)
        a = build_parlay_rows(fights, ['x'])
        b = build_parlay_rows(fights.sample(frac=1, random_state=2), ['x'])
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(len(a), 8)
        self.assertTrue(a.groupby('event_key').size().eq(4).all())

    def test_voids_excluded_from_binary_target_but_settled_with_reduced_odds(self):
        rows = build_parlay_rows(card(void=True), ['x'])
        self.assertTrue(rows[LABEL].isna().all())
        self.assertEqual(rows.settled_decimal_return.tolist(), [0., 0., 2., 2.])
        fights = card()
        fights['winner'] = [2, 3]
        rows = build_parlay_rows(fights, ['x'])
        self.assertTrue(rows.settled_decimal_return.eq(1).all())

    def test_predictions_and_selection_do_not_use_outcomes(self):
        a = self.predictions()
        flipped = card()
        flipped['winner'] = 1 - flipped.winner
        b = self.predictions(flipped)
        np.testing.assert_array_equal(a.parlay_probability, b.parlay_probability)
        _, chosen_a, _ = select_validation_bets(a)
        _, chosen_b, _ = select_validation_bets(b)
        for strategy in chosen_a:
            self.assertEqual(chosen_a[strategy].ticket_id.tolist(), chosen_b[strategy].ticket_id.tolist())

    def test_highest_ev_and_highest_probability_are_distinct_and_dollar_correct(self):
        summary, bets, paths = select_validation_bets(self.predictions(), initial_bankroll=500, stake=10)
        self.assertEqual(bets['highest_ev'].iloc[0].leg1_fighter, 'b')
        self.assertEqual(bets['highest_probability'].iloc[0].leg1_fighter, 'a')
        self.assertEqual(summary.loc['highest_ev', 'final_bankroll'], 490)
        self.assertEqual(summary.loc['highest_probability', 'final_bankroll'], 530)
        for strategy, path in paths.items():
            np.testing.assert_allclose(path.bankroll, 500 + path.profit.cumsum())

    def test_no_qualifying_bets_retains_all_cards_and_original_bankroll(self):
        summary, bets, paths = select_validation_bets(self.predictions(), min_ev=100)
        self.assertTrue(summary.final_bankroll.eq(500).all())
        self.assertTrue(all(frame.empty for frame in bets.values()))
        self.assertTrue(all(len(path) == 1 for path in paths.values()))

    def test_unfiltered_accuracy_includes_top_probability_ticket_with_negative_ev(self):
        predictions = self.predictions()
        predictions['parlay_probability'] = [.19, .18, .17, .2]
        predictions['expected_profit_per_dollar'] = predictions.parlay_probability * predictions.parlay_decimal_odds - 1
        accuracy, selected = unfiltered_selection_accuracy(predictions)
        self.assertEqual(accuracy.loc['highest_probability', 'wins'], 1)
        self.assertEqual(accuracy.loc['highest_probability', 'accuracy'], 1.)
        self.assertEqual(accuracy.loc['highest_ev', 'losses'], 1)
        self.assertEqual(accuracy.loc['highest_ev', 'accuracy'], 0.)
        self.assertEqual(selected['highest_probability'].iloc[0].ticket_id, predictions.iloc[-1].ticket_id)
        _, bets, _ = select_validation_bets(predictions)
        self.assertNotEqual(bets['highest_probability'].iloc[0].ticket_id,
                            selected['highest_probability'].iloc[0].ticket_id)

    def test_unfiltered_accuracy_reports_void_selections_without_replacing_them(self):
        predictions = self.predictions(pd.concat([card(), card('2020-01-02', void=True)], ignore_index=True))
        accuracy, selected = unfiltered_selection_accuracy(predictions)
        self.assertTrue(accuracy.cards.eq(2).all())
        self.assertTrue(accuracy.scored_parlays.eq(1).all())
        self.assertTrue(accuracy.void_parlays.eq(1).all())
        self.assertEqual(accuracy.loc['highest_probability', 'accuracy'], 1.)
        self.assertTrue(all(len(frame) == 2 for frame in selected.values()))

    def test_half_kelly_compounds_each_strategys_own_bankroll(self):
        predictions = self.predictions(pd.concat([card(), card('2020-01-02')], ignore_index=True))
        summary, bets, paths = select_validation_bets(predictions, initial_bankroll=500, kelly_fraction=.5)
        # Highest EV: p=.2, odds=9 -> full Kelly=.1, half Kelly=.05; both tickets lose.
        np.testing.assert_allclose(bets['highest_ev'].stake, [25., 23.75])
        np.testing.assert_allclose(paths['highest_ev'].bankroll, [475., 451.25])
        # Highest probability: p=.4, odds=4 -> full Kelly=.2; both tickets win.
        np.testing.assert_allclose(bets['highest_probability'].stake, [50., 65.])
        np.testing.assert_allclose(paths['highest_probability'].bankroll, [650., 845.])
        self.assertAlmostEqual(summary.loc['highest_probability', 'final_bankroll'], 845.)
        for name, path in paths.items():
            np.testing.assert_allclose(path.bankroll, 500 + path.profit.cumsum())
            np.testing.assert_allclose(path.stake, path.bankroll_before * .5 * path.full_kelly_fraction)

    def test_accuracy_second_and_third_ranks_are_distinct_predictions_per_card(self):
        predictions = self.predictions(pd.concat([card(), card('2020-01-02', void=True)], ignore_index=True))
        accuracy, choices = unfiltered_selection_accuracy(predictions, ranks=(1, 2, 3))
        self.assertEqual(len(accuracy), 6)
        self.assertTrue(accuracy.cards.eq(2).all())
        self.assertTrue(accuracy.void_parlays.eq(1).all())
        self.assertEqual(accuracy.loc[('highest_probability', 1), 'wins'], 1)
        self.assertEqual(accuracy.loc[('highest_probability', 2), 'wins'], 0)
        self.assertEqual(accuracy.loc[('highest_ev', 2), 'wins'], 1)
        for strategy in ('highest_ev', 'highest_probability'):
            rows = pd.concat([choices[strategy], choices[f'{strategy}_rank_2'], choices[f'{strategy}_rank_3']])
            self.assertFalse(rows.ticket_id.duplicated().any())

    def test_kelly_uses_fair_price_but_winning_profit_uses_market_price(self):
        fights = card()
        fights['dec_fair_open_red'] = 2.5
        fights['dec_fair_open_blue'] = 3.5
        predictions = self.predictions(fights)
        summary, bets, _ = select_validation_bets(predictions, initial_bankroll=500, kelly_fraction=.5)
        chosen = bets['highest_probability'].iloc[0]
        self.assertAlmostEqual(chosen.parlay_fair_decimal_odds, 6.25)
        self.assertAlmostEqual(chosen.parlay_decimal_odds, 4.)
        full = (.4 * 6.25 - 1) / (6.25 - 1)
        self.assertAlmostEqual(chosen.full_kelly_fraction, full)
        self.assertAlmostEqual(chosen.stake, 500 * .5 * full)
        self.assertAlmostEqual(chosen.profit, chosen.stake * (4. - 1))
        self.assertAlmostEqual(summary.loc['highest_probability', 'final_bankroll'], 500 + chosen.profit)
        self.assertAlmostEqual(chosen.expected_profit_per_dollar, .4 * 4. - 1)

    def test_fair_prices_can_be_joined_to_old_predictions_without_changing_scores(self):
        fights = card()
        fights['dec_fair_open_red'] = 2.5
        fights['dec_fair_open_blue'] = 3.5
        original = self.predictions(fights)
        fair_columns = ['leg1_fair_decimal_odds', 'leg2_fair_decimal_odds', 'parlay_fair_decimal_odds']
        restored = attach_fair_open_odds(original.drop(columns=fair_columns), fights)
        pd.testing.assert_frame_equal(original, restored[original.columns])
        fights['dec_open_red'] = 1.8
        with self.assertRaisesRegex(ValueError, 'market prices'):
            attach_fair_open_odds(original.drop(columns=fair_columns), fights)

    def test_kelly_requires_fair_prices_and_never_substitutes_market_prices(self):
        predictions = self.predictions().drop(columns='parlay_fair_decimal_odds')
        with self.assertRaisesRegex(ValueError, 'fair parlay odds'):
            select_validation_bets(predictions, kelly_fraction=.5)

    def test_highest_probability_scans_down_to_first_positive_market_ev_ticket(self):
        predictions = self.predictions()
        predictions['parlay_probability'] = [.19, .18, .17, .2]
        predictions['expected_profit_per_dollar'] = predictions.parlay_probability * predictions.parlay_decimal_odds - 1
        # Give the top-probability negative-market-EV ticket a positive fair Kelly:
        # it must still be skipped because selection checks executable market EV.
        predictions['parlay_fair_decimal_odds'] = predictions.parlay_decimal_odds * 2
        summary, bets, paths = select_validation_bets(predictions, kelly_fraction=.25)
        self.assertEqual(bets['highest_probability'].iloc[0].ticket_id, predictions.iloc[0].ticket_id)
        self.assertEqual(summary.loc['highest_probability', 'zero_kelly_cards'], 0)
        self.assertGreater(bets['highest_probability'].iloc[0].expected_profit_per_dollar, 0)
        self.assertEqual(paths['highest_probability'].iloc[0].selected_ticket_id, predictions.iloc[0].ticket_id)
        self.assertGreater(bets['highest_ev'].iloc[0].stake, 0)

    def test_probability_scan_skips_zero_ev_and_retains_card_when_no_positive_ev_exists(self):
        predictions = self.predictions()
        predictions['parlay_probability'] = [.05, .1, .1, .25]
        predictions['expected_profit_per_dollar'] = predictions.parlay_probability * predictions.parlay_decimal_odds - 1
        predictions['parlay_fair_decimal_odds'] = predictions.parlay_decimal_odds * 2
        summary, bets, paths = select_validation_bets(predictions, kelly_fraction=.5)
        self.assertTrue(bets['highest_probability'].empty)
        self.assertEqual(summary.loc['highest_probability', 'selected_cards'], 0)
        self.assertEqual(summary.loc['highest_probability', 'final_bankroll'], 500)
        self.assertEqual(len(paths['highest_probability']), 1)

    def test_kelly_void_ticket_stake_uses_original_price_and_settles_reduced_price(self):
        _, bets, paths = select_validation_bets(self.predictions(card(void=True)), kelly_fraction=.5)
        self.assertAlmostEqual(bets['highest_probability'].iloc[0].stake, 50.)
        self.assertAlmostEqual(paths['highest_probability'].iloc[0].bankroll, 550.)

    def test_invalid_kelly_fractions_and_conflicting_staking_rules_are_rejected(self):
        for fraction in (0., -1., 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                select_validation_bets(self.predictions(), kelly_fraction=fraction)
        with self.assertRaises(ValueError):
            select_validation_bets(self.predictions(), kelly_fraction=.5, stake=10.)

    def test_probability_normalization_and_zero_probability_fallback(self):
        class ConstantPredictor:
            def __init__(self, p):
                self.p = p

            def predict_proba(self, data, model=None):
                return pd.DataFrame({1: [self.p] * len(data)})

        rows = build_parlay_rows(card(), ['x'])
        for p in (0., .8):
            result = predict_parlays(ConstantPredictor(p), rows, parlay_feature_names(['x']))
            np.testing.assert_allclose(result.parlay_probability, .25)
            self.assertAlmostEqual(result.parlay_probability.sum(), 1.)

    def test_upcoming_tickets_can_be_predicted_without_outcomes(self):
        fights = card().drop(columns='winner')
        result = self.predictions(fights)
        self.assertTrue(result[LABEL].isna().all())
        self.assertTrue(result.settled_decimal_return.isna().all())
        self.assertTrue(result.parlay_probability.notna().all())
        with self.assertRaisesRegex(ValueError, 'settled'):
            select_validation_bets(result)

    def test_training_respects_dates_grouped_cards_and_exports_usable_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = root / 'input' / 'splits'
            splits.mkdir(parents=True)
            pd.concat([card('2020-01-01'), card('2020-02-01')]).to_csv(splits / 'train.csv', index=False)
            card('2021-01-01').to_csv(splits / 'val.csv', index=False)
            ranking = root / 'ranked_features.csv'
            pd.DataFrame(dict(feature=['x', 'zero'], vanish_index=[2, 0])).to_csv(ranking, index=False)
            cfg = SimpleNamespace(TRAIN_START='2010-01-01', VAL_START_DATE='2021-01-01',
                TEST_START_DATE='2022-01-01', INPUT_DIR=root / 'input', LASSO_RESULTS_DIR=root,
                RANKED_FEATURES_PATH=None, RUN_NAME='test', MODEL_OUTPUT_DIR=root / 'models',
                PREDICTION_OUTPUT_DIR=root / 'predictions', NUM_BAG_FOLDS=2, TIME_LIMIT=1,
                NUM_GPUS=0, EXPECTED_GPU=None, QUALITY='medium_quality', HYPERPARAMETERS=None,
                NORMALIZE_PAIR_PROBABILITIES=True)
            metadata = run_parlay_training(cfg, predictor_class=ParlayPredictor)
            fitted = ParlayPredictor.instances[-1]
            self.assertEqual(fitted.init_args['groups'], GROUP)
            args = fitted.fit_args
            self.assertEqual(args['num_bag_folds'], 2)
            self.assertFalse(args['dynamic_stacking'])
            self.assertNotIn('tuning_data', args)
            self.assertEqual(set(args['train_data']), set(parlay_feature_names(['x']) + [LABEL, GROUP]))
            self.assertEqual(args['train_data'][GROUP].value_counts().to_dict(), {0: 4, 1: 4})
            self.assertEqual(metadata['base_features'], ['x'])
            self.assertEqual(metadata['evaluation_tickets'], 4)
            self.assertEqual(metadata['train_end'], '2020-02-01 00:00:00')
            result, _ = load_parlay_report(metadata['prediction_output'],
                val_start='2021-01-01', test_start='2022-01-01')
            self.assertEqual(len(result), 4)
            with self.assertRaisesRegex(ValueError, 'differ'):
                load_parlay_report(metadata['prediction_output'], val_start='2021-01-01', test_start='2023-01-01')
            path = Path(metadata['prediction_output']) / 'training_metadata.json'
            saved = json.loads(path.read_text())
            saved['train_end'] = '2021-01-01'
            path.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, 'includes validation'):
                load_parlay_report(metadata['prediction_output'], val_start='2021-01-01', test_start='2022-01-01')


if __name__ == '__main__':
    unittest.main()
