"""Lasso test notebooks use the live main config and preserve closing input mapping."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from ufc_betting.config import config
from ufc_betting.Models.logit.reporting.configured_feature_reports import configured_feature_ranking


ROOT = Path(__file__).resolve().parents[1]


class ConfiguredLassoFeaturesTests(unittest.TestCase):
    def test_rank_table_keeps_unranked_configured_features_and_matches_binary_alias(self):
        features = ['proba_fair_open_diff', 'strength', 'elo_pred']
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, 'open_feats', features):
            path = Path(tmp)/'ranked.csv'
            pd.DataFrame(dict(feature=['proba_fair_open_diff', 'elo_pred_1', 'unused'],
                              vanish_index=[8, 4, 2], rank=[1, 2, 3])).to_csv(path, index=False)
            ranked = configured_feature_ranking(path, evaluation_market='close1').set_index('feature')
            self.assertEqual(set(ranked.index), set(features))
            self.assertEqual(ranked.loc['proba_fair_open_diff', 'inference_feature'], 'proba_fair_close1_diff')
            self.assertEqual(ranked.loc['elo_pred', 'lasso_feature'], 'elo_pred_1')
            self.assertTrue(pd.isna(ranked.loc['strength', 'rank']))
            self.assertEqual(config.open_feats, features)

    def test_each_model_notebook_copies_current_config_instead_of_genetic_features(self):
        folder = ROOT/'src/ufc_betting/Models/logit/test_feats/lasso'
        features = ['proba_fair_open_diff', 'reach_diff']
        for relative, market in [('open/test_model.ipynb', 'open'),
                                 ('close/test_model_close1.ipynb', 'close1'),
                                 ('close/test_model_close2.ipynb', 'close2')]:
            with self.subTest(market=market), patch.object(config, 'open_feats', features):
                notebook = json.loads((folder/relative).read_text(encoding='utf-8'))
                scope = {}
                for index in (1, 3):
                    exec(compile(''.join(notebook['cells'][index]['source']), relative, 'exec'), scope)
                self.assertEqual(scope['features'], features)
                self.assertEqual(scope['model_market'], 'open')
                if market != 'open':
                    self.assertEqual(scope['evaluation_markets'], (market,))
                scope['features'].append('local_edit')
                self.assertEqual(config.open_feats, features)


if __name__ == '__main__':
    unittest.main()
