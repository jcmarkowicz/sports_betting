"""Compact exports retain the exact frozen inputs required by report consumers."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from ufc_betting.Frontend.prediction_exports import copy_predictions, SCHEMA_VERSION
from ufc_betting.Frontend.registry import digest


class PredictionExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'full.csv'
        self.target = self.root / 'compact.csv'
        self.columns = ['date', 'fighter_red', 'fighter_blue', 'winner', 'proba_red',
            'proba_se', 'probability_model', 'bout_position', 'dec_open_red', 'dec_open_blue',
            'dec_fair_open_red', 'dec_fair_open_blue', 'height_red', 'proba_fair_open_diff']
        self.rows = [
            ['2026-01-01', 'Second, Fighter', 'Blue A', '1', '0.12345678901234567',
             '0.00000000000012345', 'inference', '2', '2.50', '1.5000', '2.25', '1.8', '185', '.123'],
            ['2026-01-01', 'First Fighter', 'Blue B', '2', '0.90000000000000002',
             '', 'inference', '1', '1.4', '3.0', '1.5', '3.5', '178', '.456'],
        ]
        with self.source.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(self.columns)
            writer.writerows(self.rows)

    def test_projection_preserves_exact_values_order_and_missing_cells(self):
        original = self.source.read_bytes()
        records = []
        copy_predictions(self.source, self.target, records)
        with self.target.open(newline='', encoding='utf-8') as handle:
            result = list(csv.reader(handle))
        self.assertEqual(result[0], self.columns[:-2])
        self.assertEqual(result[1:], [row[:-2] for row in self.rows])
        self.assertEqual(self.source.read_bytes(), original)
        self.assertEqual(records[0]['source_sha256'], digest(self.source))
        self.assertEqual(records[0]['sha256'], digest(self.target))
        self.assertEqual(records[0]['format'], SCHEMA_VERSION)
        self.assertEqual(records[0]['rows'], 2)
        self.assertNotEqual(records[0]['sha256'], records[0]['source_sha256'])

    def test_unchanged_projection_preserves_output_timestamp(self):
        copy_predictions(self.source, self.target, [])
        modified = self.target.stat().st_mtime_ns
        copy_predictions(self.source, self.target, [])
        self.assertEqual(self.target.stat().st_mtime_ns, modified)

    def test_invalid_input_does_not_replace_existing_export(self):
        copy_predictions(self.source, self.target, [])
        expected = self.target.read_bytes()
        self.source.write_text('date,fighter_red\n2026-01-01,A\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Missing required prediction columns'):
            copy_predictions(self.source, self.target, [])
        self.assertEqual(self.target.read_bytes(), expected)
        self.assertFalse(self.target.with_suffix('.csv.tmp').exists())

    def test_uncertainty_is_required(self):
        with self.source.open('w', newline='', encoding='utf-8') as handle:
            csv.writer(handle).writerow(['date','fighter_red','fighter_blue','winner','proba_red'])
        with self.assertRaisesRegex(ValueError, 'saved uncertainty'):
            copy_predictions(self.source, self.target, [])

    def test_frontend_model_and_report_paths_are_not_ignored(self):
        project = Path(__file__).resolve().parents[1]
        for path in ['frontend_models/genetic_search_001/models/train/open/model_se.pkl',
                     'frontend_models/genetic_search_001/reports/index.json']:
            result = subprocess.run(['git','check-ignore','--no-index',path],cwd=project,capture_output=True)
            self.assertEqual(result.returncode,1,path)
        result = subprocess.run(['git','check-ignore','--no-index','Data/feature_regeneration/calendar_v1/features.csv'],
                                cwd=project,capture_output=True)
        self.assertEqual(result.returncode,0)

    def test_git_preserves_bundle_bytes_across_platforms(self):
        project = Path(__file__).resolve().parents[1]
        paths = ['frontend_models/genetic_search_001/predictions/train/open/inference/val_with_open.csv',
                 'frontend_models/genetic_search_001/filters.json']
        result = subprocess.run(['git','check-attr','text','--',*paths],cwd=project,
                                capture_output=True,text=True,check=True)
        self.assertEqual(len(result.stdout.splitlines()),2)
        self.assertTrue(all(line.endswith(': text: unset') for line in result.stdout.splitlines()))

    def test_lasso_notebook_uses_canonical_splits_and_existing_feature_list(self):
        project = Path(__file__).resolve().parents[1]
        notebook = json.loads((project/'src/ufc_betting/Models/FeatureSelection/Lasso/lasso.ipynb').read_text(encoding='utf-8'))
        source = '\n'.join(''.join(c.get('source',[])) for c in notebook['cells'] if c['cell_type']=='code')
        self.assertNotIn('calendar_v1',source)
        self.assertNotIn('feature_regeneration',source)
        self.assertIn('settings.split_feats_dir',source)
        self.assertTrue((project/'src/ufc_betting/Models/FeatureSelection/nbs/feats_to_test.json').is_file())


if __name__ == '__main__':
    unittest.main()
