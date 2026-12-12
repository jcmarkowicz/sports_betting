"""Selection rates count candidates; period rates count saved winning subsets."""
import json
from pathlib import Path
import tempfile
import unittest

from ufc_betting.Models.FeatureSelection.GeneticSearch.selection_tables import load_selection_tables


class SelectionTableTests(unittest.TestCase):
    def make_run(self, root):
        (root/'run_config.json').write_text(json.dumps(dict(
            optional_features=['a', 'b', 'c', 'unused'], mandatory_features=['proba_fair_open_diff'],
            offered_odds_cols=['dec_open_red', 'dec_open_blue'])))
        examples = [
            ([dict(features=['a'], fitness=4), dict(features=['a', 'b'], fitness=3),
              dict(features=['b'], fitness=2), dict(features=['c'], fitness=1),
              dict(features=['a'], fitness=None), dict(features=['a'], fitness=float('inf'))], ['a']),
            ([dict(features=['b'], fitness=2), dict(features=['c'], fitness=1)], ['b']),
        ]
        for i, (candidates, winner) in enumerate(examples):
            period = root/f'{i:03d}_period'
            period.mkdir()
            (period/'candidates.json').write_text(json.dumps(candidates))
            (period/'winner.json').write_text(json.dumps(dict(features=['proba_fair_open_diff', *winner])))

    def test_four_tables_use_candidate_and_period_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root)
            tables = load_selection_tables(root, top_rate=.5, expected_market='open')
        self.assertEqual(set(tables), {'selection_rate', 'top_candidate_rate',
                                     'periods_selected', 'period_selection_rate'})
        self.assertAlmostEqual(tables['selection_rate'].loc['a', 'selection_rate'], 2/6)
        self.assertAlmostEqual(tables['selection_rate'].loc['b', 'selection_rate'], 3/6)
        self.assertAlmostEqual(tables['top_candidate_rate'].loc['a', 'top_candidate_rate'], 2/3)
        self.assertAlmostEqual(tables['top_candidate_rate'].loc['b', 'top_candidate_rate'], 2/3)
        self.assertEqual(tables['periods_selected'].loc['a', 'periods_selected'], 1)
        self.assertEqual(tables['period_selection_rate'].loc['a', 'period_selection_rate'], .5)
        for table in tables.values():
            self.assertNotIn('proba_fair_open_diff', table.index)
            self.assertEqual(table.loc['unused'].iloc[0], 0)
            self.assertEqual(table.attrs['valid_candidates'], 6)

    def test_incomplete_periods_do_not_reduce_winner_selection_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root)
            pending = root/'002_pending'
            pending.mkdir()
            (pending/'candidates.json').write_text('[]')
            tables = load_selection_tables(root)
            self.assertEqual(tables['periods_selected'].attrs['completed_periods'], 2)
            self.assertEqual(tables['period_selection_rate'].loc['b', 'period_selection_rate'], .5)

    def test_wrong_market_is_not_silently_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root)
            with self.assertRaisesRegex(ValueError, 'Expected close1'):
                load_selection_tables(root, expected_market='close1')


if __name__ == '__main__':
    unittest.main()
