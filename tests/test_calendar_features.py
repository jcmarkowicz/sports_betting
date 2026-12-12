import unittest
import numpy as np
import pandas as pd

from test_adjusted_performance_rates import fight_history
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.calendar_features import (
    calendar_weights, RateSpec, posterior, observations, rate_specs)
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.rate_config import RateConfig
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.rolling_stats import apply_rolling_stats
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.round_stats import add_detailed_stats
from ufc_betting.DataPipeline.webscrapers.round_stats import parse_first_round
from ufc_betting.DataPipeline.dataset_workers.backfill_first_round import enrich_rounds, MAPPING
from ufc_betting.DataPipeline.dataset_workers.rebuild_calendar_features import refresh_cohort
from ufc_betting.DataPipeline.dataframes.stats import StatsRepository, StatsIntegrityError


class CalendarFeatureTests(unittest.TestCase):
    def test_opponent_reach_skips_missing_values_instead_of_imputing(self):
        frame = fight_history()
        frame['winner'] = 1
        frame.loc[0, 'reach_red'] = np.nan
        frame.loc[1, 'reach_red'] = 72.
        result = apply_rolling_stats(frame)
        self.assertTrue(pd.isna(result.loc[1, 'opp_reach_blue']))
        self.assertEqual(result.loc[2, 'opp_reach_blue'], 72.)

    def test_calendar_weights_use_elapsed_days_not_fight_index(self):
        now = pd.Timestamp('2025-01-01')
        dates = [now - pd.Timedelta(days=730.5), now - pd.Timedelta(days=365.25)]
        np.testing.assert_allclose(calendar_weights(dates, now, 2), [.5, np.sqrt(.5)])
        with self.assertRaises(ValueError):
            calendar_weights([now], now, 2)

    def test_posterior_uses_decayed_counts_and_exposure(self):
        now = pd.Timestamp('2025-01-01')
        spec = [RateSpec('x', 'count', 'minutes', 10)]
        history = [(now - pd.Timedelta(days=730.5), np.array([20.]), np.array([2.]))]
        rate, exposure = posterior(history, np.array([2.]), now, spec, RateConfig())
        self.assertAlmostEqual(rate[0], (20 * .5 + 2 * 10) / (2 * .5 + 10))
        self.assertEqual(exposure[0], 1.)
        # Same observed rate with more exposure receives less shrinkage.
        more = [(history[0][0], np.array([200.]), np.array([20.]))]
        self.assertGreater(posterior(more, np.array([2.]), now, spec, RateConfig())[0][0], rate[0])

    def test_all_generated_features_are_past_date_only(self):
        frame = fight_history()
        frame.loc[2, 'date'] = frame.loc[1, 'date']
        expected = apply_rolling_stats(frame)
        altered = frame.copy()
        for c in altered.select_dtypes('number'):
            if c not in ('title_fight',) and not c.startswith(('age_', 'height_', 'reach_')):
                altered.loc[1:, c] *= 3
        actual = apply_rolling_stats(altered)
        columns = [c for c in expected if c.startswith(('adjusted_', 'ratio_', 'history_', 'rd1_')) or '_pm_' in c or '_pct_' in c]
        np.testing.assert_allclose(actual.loc[:2, columns], expected.loc[:2, columns], equal_nan=True)
        pd.testing.assert_frame_equal(apply_rolling_stats(frame.iloc[:3]), expected.iloc[:3])

    def test_unknown_upcoming_fights_do_not_pollute_history(self):
        frame = fight_history()
        upcoming = frame.iloc[[2]].copy()
        upcoming['date'] += pd.Timedelta(days=1)
        upcoming['winner'] = np.nan
        # Even accidental populated counts must not enter histories without a result.
        actual = apply_rolling_stats(pd.concat([frame, upcoming], ignore_index=True))
        expected = apply_rolling_stats(frame)
        actual = actual[actual.winner != 3].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected)

    def test_new_families_and_differences_are_present(self):
        frame = fight_history()
        for c in ('red', 'blue'):
            frame[f'ground_str_{c}'] = 10.
            frame[f'distance_str_{c}'] = 10.
            frame[f'distance_attempted_{c}'] = 20.
            frame[f'sig_str_landed_rd1_{c}'] = 5.
            frame[f'sig_str_attempted_rd1_{c}'] = 10.
            frame[f'kd_rd1_{c}'] = 0.
        frame['fight_minutes_rd1'] = 5.
        output = apply_rolling_stats(frame)
        for feature in ('adjusted_distance_accuracy_pct', 'adjusted_td_defense_pct',
                        'adjusted_sig_str_absorbed_pm', 'ground_str_per_control',
                        'sub_att_per_control', 'distance_share', 'ground_share',
                        'sig_str_landed_rd1_pm', 'sig_str_pressure'):
            self.assertIn(feature + '_diff', output)
            self.assertTrue(output[feature + '_red'].iloc[3:].notna().all(), feature)
        for feature in ('distance_share', 'ground_share', 'sig_str_pressure', 'sig_str_rd1_accuracy_pct'):
            self.assertTrue(output[feature + '_red'].dropna().between(0, 1).all())
        self.assertFalse(output.columns.duplicated().any())

    def test_missing_round_data_is_not_zero_evidence(self):
        output = apply_rolling_stats(fight_history())
        self.assertTrue(output.sig_str_landed_rd1_pm_red.isna().all())
        self.assertTrue(output.rd1_history_exposure_minutes_red.eq(0).all())

    def test_round_fallback_only_for_bouts_ending_in_round_one(self):
        frame = pd.DataFrame(dict(round=[1, 3], fight_minutes=[2., 15.],
             winner=['A', 'A'], fighter_red=['A', 'A'], fighter_blue=['B', 'B'],
             method=['KO/TKO', 'U-DEC'], sig_str_red=['10 of 20', '90 of 150'],
             sig_str_blue=['4 of 10', '50 of 100']))
        output = add_detailed_stats(frame)
        self.assertEqual(output.sig_str_landed_rd1_red.iloc[0], 10)
        self.assertTrue(pd.isna(output.sig_str_landed_rd1_red.iloc[1]))
        self.assertEqual(output.fight_minutes_rd1.tolist(), [2., 5.])
        self.assertEqual(output.ko_rd1_red.tolist(), [1., 0.])

    def test_parser_selects_round_one_and_preserves_corners(self):
        def body(values):
            cells = ''.join(f'<td><p>{a}</p><p>{b}</p></td>' for a, b in values)
            return f'<table><thead class="b-fight-details__table-head_rnd"></thead><tbody><tr>{cells}</tr></tbody></table>'
        totals = [('A', 'B'), ('1', '0'), ('12 of 20', '8 of 18'), ('60%', '44%'),
                  ('15 of 25', '10 of 22'), ('1 of 2', '0 of 1'), ('50%', '0%'),
                  ('2', '0'), ('0', '1'), ('1:30', '0:20')]
        significant = [('A', 'B'), ('12 of 20', '8 of 18'), ('60%', '44%')] + [('2 of 4', '1 of 3')] * 6
        parsed = parse_first_round(body(totals) + body(significant))
        self.assertEqual(parsed['sig_str_rd1_red'], '12 of 20')
        self.assertEqual(parsed['ctrl_rd1_blue'], '0:20')
        self.assertEqual(parsed['ground_rd1_red'], '2 of 4')
        self.assertIsNone(parse_first_round('<html/>')['kd_rd1_red'])

    def test_backfill_requires_date_and_both_fighters_and_handles_swapped_corners(self):
        source = dict(event_date='2020-01-01', player1='B', player2='A')
        for field in MAPPING:
            source[f'p1_rd1_{field}'] = '1'
            source[f'p2_rd1_{field}'] = '2'
        raw = pd.DataFrame(dict(event_date=['2020-01-01', '2020-01-02'],
                                fighter_red=['A', 'A'], fighter_blue=['B', 'B']))
        output, matched = enrich_rounds(raw, pd.DataFrame([source]))
        self.assertEqual(matched, 1)
        self.assertEqual(output.kd_rd1_red.iloc[0], '2')
        self.assertTrue(pd.isna(output.kd_rd1_red.iloc[1]))

    def test_regeneration_preserves_cohort_order_prices_and_outcomes(self):
        fresh = apply_rolling_stats(fight_history())
        old = fresh.iloc[[4, 2]].copy().reset_index(drop=True)
        old['open_red'] = [125, -120]
        old['existing_rating'] = [1500., 1600.]
        old['sig_str_landed_pm_red'] = -99.
        rebuilt = refresh_cohort(old, fresh)
        pd.testing.assert_frame_equal(rebuilt[['date', 'winner', 'open_red', 'existing_rating']],
                                      old[['date', 'winner', 'open_red', 'existing_rating']])
        np.testing.assert_allclose(rebuilt.sig_str_landed_pm_red, fresh.sig_str_landed_pm_red.iloc[[4, 2]])

    def test_same_day_rematch_uses_outcome_to_disambiguate(self):
        fresh = apply_rolling_stats(fight_history().iloc[:2].assign(date=pd.Timestamp('2020-01-01')))
        fresh.loc[0, 'winner'] = 2.
        old = fresh.iloc[[1]].copy()
        rebuilt = refresh_cohort(old, fresh)
        self.assertEqual(rebuilt.winner.tolist(), [1.])

    def test_corner_swap_reverses_feature_differences(self):
        frame = fight_history()
        renamed = {c: c[:-4] + '_blue' if c.endswith('_red') else c[:-5] + '_red'
                   for c in frame if c.endswith(('_red', '_blue'))}
        swapped = apply_rolling_stats(frame.rename(columns=renamed))
        original = apply_rolling_stats(frame)
        columns = [c for c in original if c.endswith('_diff')]
        np.testing.assert_allclose(swapped[columns], -original[columns], equal_nan=True)

    def test_optional_round_columns_merge_with_old_raw_schema(self):
        original = pd.DataFrame({'fighter_red': ['A']})
        StatsRepository._validate_compatible_schemas(original, original.assign(kd_rd1_red=0))
        with self.assertRaises(StatsIntegrityError):
            StatsRepository._validate_compatible_schemas(original, original.assign(unexpected=0))

    def test_backfill_rejects_different_duration_on_same_day(self):
        source = dict(event_date='2020-01-01', player1='A', player2='B', round=1, time='1:51')
        for field in MAPPING:
            for fighter in ('p1', 'p2'):
                source[f'{fighter}_rd1_{field}'] = '1'
        raw = pd.DataFrame(dict(event_date=['2020-01-01'], fighter_red=['A'],
                                fighter_blue=['B'], round=[1], fight_time=['3:45']))
        result, matched = enrich_rounds(raw, pd.DataFrame([source]))
        self.assertEqual(matched, 0)
        self.assertTrue(pd.isna(result.kd_rd1_red.iloc[0]))


if __name__ == '__main__':
    unittest.main()
