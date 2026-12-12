import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.feature_functions import title_fights_stats_columns
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.RatingAlgos.glicko2 import glicko2_run
from ufc_betting.DataPipeline.dataframes.stats import StatsRepository


def fights():
    return pd.DataFrame([
        ('2020-01-01', 'A', 'B', 1, 1),
        ('2020-01-01', 'C', 'D', 1, 0),
        ('2020-02-01', 'B', 'A', 0, 0),
        ('2020-03-01', 'A', 'B', 1, 2),
        ('2020-04-01', 'A', 'B', 1, 3),
        ('2020-05-01', 'A', 'B', 0, 1),
    ], columns=['date', 'fighter_red', 'fighter_blue', 'title_fight', 'winner'])


class TitleGlickoIntegrityTests(unittest.TestCase):
    def test_loader_preserves_distinct_same_day_rematches(self):
        frame = pd.DataFrame([
            dict(event_date='1997-12-21', event_name='Example', fighter_red='A',
                 fighter_blue='B', fight_url='fight/1', winner='NC'),
            dict(event_date='1997-12-21', event_name='Example', fighter_red='A',
                 fighter_blue='B', fight_url='fight/2', winner='A'),
        ])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'history.csv'
            pd.concat([frame, frame.iloc[[1]]]).to_csv(path, index=False)
            loaded = StatsRepository(path, Path(directory) / 'missing.csv').load_history()
        self.assertEqual(loaded.fight_url.tolist(), ['fight/1', 'fight/2'])

    def test_title_history_crosses_corners_and_ignores_non_title_wins(self):
        actual = title_fights_stats_columns(fights())
        np.testing.assert_array_equal(actual[2], [1, 1, 0, 1, 1, 0, 0, 1])
        np.testing.assert_array_equal(actual[3], [1, 1, 1, 0, 0, 1, 1, 0])

    def test_same_date_outcomes_do_not_leak(self):
        frame = fights()
        before = title_fights_stats_columns(frame)
        frame.loc[0, 'winner'] = 0
        after = title_fights_stats_columns(frame)
        np.testing.assert_array_equal(before[:2], after[:2])
        np.testing.assert_array_equal(before[:2], np.zeros((2, 8)))

    def test_void_and_unknown_are_not_losses(self):
        actual = title_fights_stats_columns(fights())
        np.testing.assert_array_equal(actual[4], [2, 2, 1, 0, 0, 1, .5, 0])
        np.testing.assert_array_equal(actual[5], actual[4])

    def test_title_input_order_and_future_independence(self):
        frame = fights()
        expected = title_fights_stats_columns(frame)
        shuffled = frame.sample(frac=1, random_state=7)
        np.testing.assert_array_equal(title_fights_stats_columns(shuffled), expected[shuffled.index])
        np.testing.assert_array_equal(title_fights_stats_columns(frame.iloc[:3]), expected[:3])

    def test_glicko_preserves_fight_identity_and_input_order(self):
        frame = fights().sample(frac=1, random_state=4)
        actual, _ = glicko2_run(frame)
        self.assertEqual(actual.fighter_red.tolist(), frame.fighter_red.tolist())
        self.assertEqual(actual.fighter_blue.tolist(), frame.fighter_blue.tolist())
        self.assertEqual(pd.to_datetime(actual.date).tolist(), pd.to_datetime(frame.date).tolist())

    def test_glicko_void_unknown_do_not_change_rating(self):
        for outcome in (2, 3, np.nan):
            frame = fights().iloc[[0, 3]].copy()
            frame['winner'] = outcome
            actual, _ = glicko2_run(frame)
            np.testing.assert_allclose(actual.rating_red_post, 1500)
            np.testing.assert_allclose(actual.rating_blue_post, 1500)


if __name__ == '__main__':
    unittest.main()
