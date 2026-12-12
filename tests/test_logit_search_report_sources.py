import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from ufc_betting.Models.logit import kelly_search_config as cfg, train_config
from ufc_betting.Models.logit.bet_results.search_inputs import verify_search_inputs


class SearchReportSourceTests(unittest.TestCase):
    def test_config_uses_training_output_without_legacy_open_model_folder(self):
        self.assertEqual(cfg.predictions_root, train_config.OUTPUT_DIR)
        for search in cfg.run_config['searches']:
            self.assertEqual(search['predictions_path'], train_config.OUTPUT_DIR / 'train' / 'open' /
                             cfg.probability_model / f"val_with_{search['market']}.csv")
        with patch.object(cfg, 'MODEL_FAMILY', 'market_models'):
            self.assertEqual(cfg.prediction_path('close1').parts[-3], 'close1')

    def test_stale_probabilities_or_model_source_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prediction = root / 'predictions/train/open/inference/val_with_open.csv'
            params = root / 'params'
            snapshot = params / 'search_inputs/val_with_open.csv'
            result = params / 'search_results/open_search_results.pkl'
            for path in (prediction, snapshot, result):
                path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(dict(date=['2024-05-11'], fighter_red=['a'], fighter_blue=['b'],
                winner=[1], proba_red=[.6], prediction_se=[.03], dec_open_red=[1.8], dec_open_blue=[2.1],
                dec_fair_open_red=[1.9], dec_fair_open_blue=[2.2]))
            frame.to_csv(prediction, index=False)
            frame.to_csv(snapshot, index=False)
            (params / 'open.json').write_text('{}')
            pd.to_pickle({'path_selection': {'source_predictions': str(prediction.resolve())}}, result)
            args = dict(predictions_root=root / 'predictions', params_dir=params, markets=('open',))
            audit = verify_search_inputs(**args)
            self.assertEqual(audit.validation_predictions.tolist(), [1])
            frame.assign(proba_red=.7).to_csv(prediction, index=False)
            with self.assertRaisesRegex(ValueError, 'inputs differ'):
                verify_search_inputs(**args)
            frame.to_csv(prediction, index=False)
            pd.to_pickle({'path_selection': {'source_predictions': str(root / 'legacy.csv')}}, result)
            with self.assertRaisesRegex(ValueError, 'another prediction source'):
                verify_search_inputs(**args)


if __name__ == '__main__':
    unittest.main()
