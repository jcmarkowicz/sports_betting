from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from ufc_betting.Frontend.report_storage import (
    asset_bytes, assets_exist, pack_section, read_table, remove_old_generations,
)
from ufc_betting.Frontend.metrics import comparison_frames, live_accuracy_table


class ReportStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_archive_is_deterministic_readable_and_detects_missing_members(self):
        source = self.root / 'table.csv'
        frame = pd.DataFrame({'date': ['2026-12-12'], 'value': [.1234567890123456]})
        frame.to_csv(source, index=False)
        original = [dict(path=str(source), kind='csv', title='Accuracy', market='open')]
        items = pack_section(self.root, 'live', original)
        path = self.root / items[0]['path']
        first = path.read_bytes()
        pack_section(self.root, 'live', original)
        self.assertEqual(path.read_bytes(), first)
        pd.testing.assert_frame_equal(read_table(path, items[0]['member']), pd.read_csv(source))
        self.assertTrue(assets_exist(self.root, items))
        self.assertFalse(assets_exist(self.root, [{**items[0], 'member': 'missing.csv'}]))

    def test_bad_replacement_keeps_previous_archive(self):
        source = self.root / 'plot.json'
        source.write_text('{"data": []}')
        item = dict(path=str(source), kind='plotly', title='Plot')
        packed = pack_section(self.root, 'live', [item])
        path = self.root / packed[0]['path']
        original = path.read_bytes()
        with self.assertRaises(FileNotFoundError):
            pack_section(self.root, 'live', [{**item, 'path': str(self.root / 'absent.json')}])
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(asset_bytes(path, packed[0]['member']), source.read_bytes())

    def test_cleanup_removes_old_generated_copies_only(self):
        old = self.root / 'reports/live/0123456789abcdef'
        old.mkdir(parents=True)
        (old / '000.csv').write_text('x\n1\n')
        notes = old.parent / 'notes.txt'
        notes.write_text('keep')
        removed = remove_old_generations(self.root, 'live')
        self.assertEqual(removed, ['reports/live/0123456789abcdef/000.csv'])
        self.assertFalse(old.exists())
        self.assertEqual(notes.read_text(), 'keep')
        with self.assertRaises(ValueError):
            remove_old_generations(self.root, '../other')


class AccuracySummaryTests(unittest.TestCase):
    def test_favorite_dog_and_parlay_rates_count_wagers_and_exclude_voids(self):
        predictions = pd.DataFrame(dict(
            date=pd.to_datetime(['2026-01-01'] * 2 + ['2026-01-02'] * 2),
            fighter_red=list('ABCD'), fighter_blue=list('EFGH'),
            winner=[1, 0, 0, 2], pred_winner=[1, 1, 1, 1], proba_red=[.8, .7, .6, .8],
            dec_open_red=[1.5, 3., 1.5, 3.], dec_open_blue=[3., 1.5, 3., 1.5],
            dec_fair_open_red=[1.6, 2.5, 1.6, 2.5], dec_fair_open_blue=[2.6, 1.7, 2.6, 1.7]))
        ml = predictions.copy()
        ml['choice_fstar'] = [.1, .1, 0., .1]
        ml['parlay_net_odds'] = [2., 2., 0., 0.]
        tickets = pd.DataFrame(dict(date=pd.to_datetime(['2026-01-01'] * 2 + ['2026-01-02'] * 2),
                                    fstar_parlay=[.1] * 4))
        summary = live_accuracy_table(predictions, ml, tickets, 'open').iloc[0]
        self.assertAlmostEqual(summary['Model accuracy (%)'], 100 / 3)
        self.assertEqual(summary['Favorite wager accuracy (%)'], 100.)
        self.assertEqual(summary['Underdog wager accuracy (%)'], 0.)
        self.assertEqual(summary['Wager accuracy (%)'], 50.)
        self.assertEqual(summary['Parlay accuracy (%)'], 100.)
        model, vegas = comparison_frames(predictions, 'open')
        self.assertEqual(len(model), len(vegas))
        self.assertEqual(model.index.tolist(), [0, 1, 2])
        np.testing.assert_allclose(vegas.proba_red, (1 / vegas.dec_fair_open_red) /
                                   (1 / vegas.dec_fair_open_red + 1 / vegas.dec_fair_open_blue))


if __name__ == '__main__':
    unittest.main()
