"""Comparison cohorts, probability sources, and metric regressions."""
import sys
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from ufc_betting.Models.logit.training import lr_workflow as workflow

class TestNotebookCohort(unittest.TestCase):
    def test_disabling_open_model_closing_exports_preserves_own_market_results(self):
        frame = pd.DataFrame(dict(
            date=pd.date_range('2025-01-01', periods=12, freq='MS'),
            winner=np.arange(12) % 2, feature=np.arange(12, dtype=float),
            fighter_red=[f'red{i}' for i in range(12)], fighter_blue='blue'))
        markets = ('open', 'close1', 'close2')
        for market in markets:
            for side in ('red', 'blue'):
                frame[f'dec_{market}_{side}'] = 2.1
                frame[f'dec_fair_{market}_{side}'] = 2.0

        def infer(rows, **kwargs):
            result = rows.assign(proba_red=.6, probability_model=kwargs['probability_model'])
            path = Path(kwargs['pred_save_path'])
            path.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(path, index=False)
            return result

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(workflow, 'workflow') as fit, \
             patch.object(workflow, 'run_inference', side_effect=infer), \
             patch.object(workflow, 'parlay_accuracy_metrics', return_value={}):
            metrics = workflow.run_comparison(
                frame, frame, directory, model_output_dir=Path(directory)/'models',
                feature_sets={market: ['feature'] for market in markets},
                val_start_date='2025-05-01', test_start_date='2025-09-01',
                probability_models=('inference',), save_open_model_closing_odds=False)
            self.assertEqual(fit.call_count, 6)
            self.assertEqual(len(metrics), 18)
            self.assertTrue(metrics.model.eq(metrics.odds).all())
            self.assertEqual(set(metrics.model), set(markets))
            for mode in ('train', 'trainval'):
                for split in ('train', 'val', 'test'):
                    for market in markets:
                        path = Path(directory)/mode/market/'inference'/f'{split}_with_{market}.csv'
                        self.assertTrue(path.is_file())
                    for market in ('close1', 'close2'):
                        path = Path(directory)/mode/'open/inference'/f'{split}_with_{market}.csv'
                        self.assertFalse(path.exists())
            metadata = json.loads((Path(directory)/'metadata.json').read_text())
            self.assertFalse(metadata['save_open_model_closing_odds'])

    def test_log_loss_auc_use_settled_fights_and_handle_one_class(self):
        frame = pd.DataFrame(dict(winner=[0, 1, 2], proba_red=[.2, .8, .99]))
        score = workflow.score_predictions(frame)
        self.assertAlmostEqual(score['log_loss'], -np.log(.8))
        self.assertEqual(score['roc_auc'], 1.)
        single_class = workflow.score_predictions(frame.iloc[[0]])
        self.assertTrue(np.isnan(single_class['roc_auc']))
        self.assertAlmostEqual(single_class['log_loss'], -np.log(.8))

    def test_metrics_include_probability_one_and_exclude_voids(self):
        frame = pd.DataFrame(dict(winner=[0, 1, 0, 2], proba_red=[0., 1., 1., .4]))
        score = workflow.score_predictions(frame)
        self.assertAlmostEqual(score['ece'], 1/3)
        self.assertAlmostEqual(score['brier'], 1/3)
        self.assertAlmostEqual(score['mean_calibration_error'], .25)
        self.assertAlmostEqual(score['maximum_calibration_error'], .5)
        self.assertEqual(score['n_scored'], 3)
        self.assertEqual(score['n_void_or_missing'], 1)

    def test_comparison_uses_new_test_and_preserves_all_probability_sources(self):
        dates = pd.date_range('2025-01-01', periods=12, freq='MS')
        frame = pd.DataFrame(dict(date=dates, winner=np.arange(12)%2,
            fighter_red=[f'red{i}' for i in range(12)], fighter_blue='blue',
            feature=np.arange(12,dtype=float)))
        frame['source'] = 'old'
        for market in ('open', 'close1', 'close2'):
            for side in ('red', 'blue'):
                frame[f'dec_{market}_{side}'] = 2.1
                frame[f'dec_fair_{market}_{side}'] = 2.0
        fresh = frame.iloc[8:].copy()
        fresh['source'] = 'new'
        fresh.loc[fresh.index[-1], 'winner'] = 2
        class Builder:
            valid_cols = ['date','winner','fighter_red','fighter_blue','feature']
        fits, predictions = [], []
        def fit(*args, **kw): fits.append(kw)
        def infer(rows, **kw):
            predictions.append((rows.copy(), kw))
            result = rows.copy()
            result['proba_red'] = .6 if kw['probability_model']=='regularized' else .8
            result['pred_winner'] = 1
            result['probability_model'] = kw['probability_model']
            path = Path(kw['pred_save_path'])
            path.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(path, index=False)
            return result
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(workflow,'make_builder',return_value=Builder()), \
             patch.object(workflow,'workflow',side_effect=fit), \
             patch.object(workflow,'run_inference',side_effect=infer):
            metrics = workflow.run_comparison(frame,fresh,directory,
                model_output_dir=Path(directory)/'chosen_models',
                feature_sets={m:['feature'] for m in ('open','close1','close2')},
                val_start_date='2025-05-01',test_start_date='2025-09-01')
            self.assertEqual(len(fits),6)
            self.assertEqual(len(metrics),60)
            self.assertEqual(metrics.prediction_path.nunique(),60)
            self.assertTrue(metrics.loc[metrics.split=='test','held_out'].all())
            self.assertFalse(metrics.loc[(metrics.fit_mode=='trainval') & (metrics.split=='val'),'held_out'].any())
            self.assertEqual(set(metrics.loc[metrics.split=='test','n_scored']),{3})
            for rows, kwargs in predictions:
                if rows.date.min() >= pd.Timestamp('2025-09-01'):
                    self.assertTrue(rows.source.eq('new').all())
            for fit in fits:
                self.assertTrue(fit['df_model'].loc[lambda x:x.date >= '2025-09-01','source'].eq('new').all())
            paths={str(fit['model_path']) for fit in fits}
            self.assertEqual(len(paths),6)
            for fit in fits:
                self.assertTrue(Path(fit['model_path']).is_relative_to(Path(directory)/'chosen_models'))
                self.assertFalse(fit['export_predictions'])
                self.assertIsNone(fit.get('train_split_path'))
                self.assertIsNone(fit.get('val_split_path'))
                self.assertIsNone(fit.get('test_split_path'))
            metadata = json.loads((Path(directory)/'metadata.json').read_text())
            self.assertEqual(metadata['status'], 'complete')
            self.assertEqual(metadata['split_start_dates'],
                             {'train': '2010-02-26', 'val': '2025-05-01', 'test': '2025-09-01'})
            self.assertFalse(list(Path(directory).rglob('cohorts')))
            self.assertEqual(len(metadata['model_fits']), 6)
            self.assertEqual(metadata['split_boundaries']['validation_start_inclusive'], '2025-05-01 00:00:00')
            self.assertEqual(metadata['model_fits'][0]['input_features'], ['feature'])
            self.assertEqual(metadata['model_fits'][0]['training_rows'], 4)
            self.assertEqual([p.name for p in Path(directory).iterdir() if p.is_file()], ['metadata.json'])
            from ufc_betting.Models.logit.train_lr_models import save_reports
            with patch('ufc_betting.Results.test_simulation.simulate_saved_predictions',
                       return_value=(pd.DataFrame(), pd.DataFrame())):
                save_reports(directory)
            self.assertEqual([p.name for p in Path(directory).iterdir() if p.is_file()], ['metadata.json'])
            self.assertTrue((Path(directory)/'train/reports/val_inference_metrics.csv').is_file())
            self.assertTrue((Path(directory)/'trainval/reports/test_inference_metrics.csv').is_file())

if __name__ == '__main__':
    unittest.main()
