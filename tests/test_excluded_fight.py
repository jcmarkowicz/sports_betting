import unittest

import pandas as pd

from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder


class ExcludedFightTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({
            'date': ['2024-01-01', '2025-04-26', '2025-04-26',
                     '2025-04-27', '2025-04-26', '2025-04-26', '2026-03-01'],
            'fighter_red': ['A', 'damon blackshear', 'Heili Alateng',
                            'damon blackshear', 'damon blackshear', 'Other', 'A'],
            'fighter_blue': ['B', 'alatengheili', "Da'Mon Blackshear",
                             'alatengheili', 'Other', 'alatengheili', 'B'],
            'winner': [0, 1, 1, 0, 1, 0, 1], 'x': range(7),
        })

    def test_exact_fight_excluded_before_all_splits(self):
        original = self.frame()
        snapshot = original.copy(deep=True)
        builder = TrainTestBuilder(original, ['x'], 'winner', 'date', 'open',
                                   2010, 2, 26, required_features_only=True,
                                   retain_void_evaluation=True)
        packet = builder.prepare_train_test(val_start_date='2024-05-11',
                                            test_start_date='2026-02-21', scale=False)
        self.assertEqual(builder.all_processed_df.x.tolist(), [0, 4, 5, 3, 6])
        self.assertEqual(sorted(packet['val_df'].x.tolist()), [3, 4, 5])
        self.assertEqual(packet['train_df'].x.tolist(), [0])
        self.assertEqual(packet['test_df'].x.tolist(), [6])
        pd.testing.assert_frame_equal(original, snapshot)

    def test_exclusion_is_idempotent(self):
        first = TrainTestBuilder.exclude_known_bad_fights(self.frame())
        second = TrainTestBuilder.exclude_known_bad_fights(first)
        pd.testing.assert_frame_equal(first, second)


if __name__ == '__main__':
    unittest.main()
