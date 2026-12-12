import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ufc_betting.Models.FeatureSelection.GeneticSearch.workflow import Candidate, fit_bundle
from ufc_betting.Models.FeatureSelection.GeneticSearch.inference_reports import prepare_inference_reports


class InferenceReportTests(unittest.TestCase):
    def test_fixed_winner_specification_and_no_test_outcome_leakage(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            period = root / 'winner'
            period.mkdir()
            splits = {}
            for name, start, size in [('train', '2020-01-01', 150),
                                      ('val', '2025-01-01', 50),
                                      ('test', '2026-03-01', 50)]:
                x = rng.normal(size=size)
                frame = pd.DataFrame(dict(date=pd.date_range(start, periods=size),
                    fighter_red=[f'r{i}' for i in range(size)], fighter_blue='b', x=x,
                    winner=rng.binomial(1, 1 / (1 + np.exp(-x)))))
                frame.to_csv(root / f'{name}.csv', index=False)
                splits[name] = frame
            bundle = fit_bundle(splits['train'], Candidate((), .01), ['x'], 'winner')
            with (period / 'model.pkl').open('wb') as stream:
                pickle.dump(bundle, stream)
            (root / 'completion.json').write_text('{}')
            (root / 'run_config.json').write_text(json.dumps(dict(
                mandatory_features=['x'], optional_features=[], market_probability_col=None,
                offered_odds_cols=None, categorical_cols=[], date_col='date', target_col='winner')))
            winner = dict(features=['x'], alpha=bundle['alpha'], train_rows=150,
                          cutoff='2024-05-11')
            (period / 'winner.json').write_text(json.dumps(winner))
            args = dict(splits_dir=root, full_features_path=root / 'unused.csv')
            first = prepare_inference_reports(root, 'winner', output_dir=root / 'first', **args)
            self.assertEqual(first['fits'].alpha.tolist(), [1.5, 1.5])
            self.assertEqual(first['fits'].training_rows.tolist(), [150, 200])
            self.assertTrue((first['predictions_root'] / 'trainval/open/inference/test_with_open.csv').is_file())
            splits['test']['winner'] = 1 - splits['test']['winner']
            splits['test'].to_csv(root / 'test.csv', index=False)
            second = prepare_inference_reports(root, 'winner', output_dir=root / 'second', **args)
            for split in ('val', 'test'):
                np.testing.assert_allclose(first['predictions'][split].proba_red,
                                           second['predictions'][split].proba_red)
                np.testing.assert_allclose(first['predictions'][split].prediction_se,
                                           second['predictions'][split].prediction_se)
            winner['cutoff'] = '2025-01-01'
            (period / 'winner.json').write_text(json.dumps(winner))
            with self.assertRaisesRegex(ValueError, 'validation start'):
                prepare_inference_reports(root, 'winner', output_dir=root / 'third', **args)


if __name__ == '__main__':
    unittest.main()
