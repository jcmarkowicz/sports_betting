import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from ufc_betting.Models.AutoGluon import train_config
from ufc_betting.Models.AutoGluon.train import latest_lasso_ranking, load_stat_features, main


class AutoGluonConfigTests(unittest.TestCase):
    def ranking(self, path, **columns):
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns or dict(feature=['x', 'zero'], vanish_index=[2, 0])).to_csv(path, index=False)
        return path

    def test_latest_lasso_run_uses_modification_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy = self.ranking(root / 'ranked_features.csv')
            old = self.ranking(root / 'lasso' / 'run_999' / 'ranked_features.csv')
            newest = self.ranking(root / 'lasso' / 'run_001' / 'ranked_features.csv')
            self.ranking(root / 'search_results' / 'ranked_features.csv')
            for timestamp, path in enumerate([legacy, old, newest], start=1):
                os.utime(path, (timestamp, timestamp))
            self.assertEqual(latest_lasso_ranking(root), newest.resolve())
            os.utime(legacy, (10, 10))
            self.assertEqual(latest_lasso_ranking(root), legacy.resolve())

    def test_all_positive_vanish_features_kept_without_old_580_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            features = ['zero'] + [f'x{i}' for i in range(682)]
            path = self.ranking(Path(tmp) / 'ranked_features.csv',
                                feature=features, vanish_index=[0] + [1] * 682)
            self.assertEqual(load_stat_features(path), features[1:])

    def test_invalid_rankings_fail_instead_of_silently_changing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'ranked_features.csv'
            for columns in [dict(feature=['x']), dict(feature=['x'], vanish_index=['bad']),
                            dict(feature=['x'], vanish_index=[0]),
                            dict(feature=['x'], vanish_index=[float('inf')])]:
                self.ranking(path, **columns)
                with self.assertRaises(ValueError):
                    load_stat_features(path)

    def test_check_reads_latest_lasso_not_feature_json_and_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ranking = self.ranking(root / 'lasso' / 'run' / 'ranked_features.csv')
            inputs = root / 'input'
            splits = inputs / 'splits'
            splits.mkdir(parents=True)
            (inputs / 'features_open.json').write_text(json.dumps(['stale_feature']))
            for split, year in [('train', 2020), ('val', 2021)]:
                pd.DataFrame(dict(date=[f'{year}-01-01', f'{year}-01-02'], winner=[0, 1],
                                  x=[.2, .8], proba_fair_open_diff=[.1, -.1])).to_csv(
                                      splits / f'{split}.csv', index=False)
            with patch('ufc_betting.Models.AutoGluon.train.run_stage') as fit, \
                 patch('ufc_betting.Models.AutoGluon.train.remove_previous_run') as remove, \
                 patch('ufc_betting.Models.AutoGluon.check_gpu.check_gpu') as gpu:
                result = main(dict(input_dir=str(inputs), ranked_features_dir=str(root),
                                   odds='open', output_dir=str(root / 'models'),
                                   prediction_output_dir=str(root / 'predictions')), check_only=True)
            self.assertEqual(result['features'], ['x', 'proba_fair_open_diff'])
            self.assertEqual(result['lasso_source']['path'], str(ranking.resolve()))
            self.assertEqual(len(result['lasso_source']['sha256']), 64)
            fit.assert_not_called()
            remove.assert_not_called()
            gpu.assert_not_called()
            self.assertFalse((root / 'models').exists())
            self.assertFalse((root / 'predictions').exists())

    def test_config_entrypoint_dispatches_settings_and_check_flag(self):
        with patch.object(train_config, 'train_model') as train:
            train_config.main(['--check'])
            self.assertTrue(train.call_args.kwargs['check_only'])
            cfg = train.call_args.args[0]
            self.assertEqual(cfg['prediction_output_dir'], str(train_config.PREDICTION_OUTPUT_DIR))
            self.assertIsNone(cfg['ranked_features_path'])
            train_config.main([])
            self.assertFalse(train.call_args.kwargs['check_only'])


if __name__ == '__main__':
    unittest.main()
