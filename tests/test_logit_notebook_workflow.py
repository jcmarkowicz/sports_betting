"""Opening-model comparisons reuse training transforms and market-specific predictions."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder
from ufc_betting.Models.logit.prediction.inference import predict_logit
from ufc_betting.Models.logit import notebook_workflow as workflow


class NotebookWorkflowTests(unittest.TestCase):
    def setUp(self):
        n = 60
        frame = pd.DataFrame(dict(date=pd.date_range('2025-01-01', periods=n),
            winner=np.arange(n) % 2, fighter_red=[f'red{i}' for i in range(n)],
            fighter_blue='blue', strength=np.sin(np.arange(n)), elo_pred=np.arange(n) % 2,
            proba_fair_open_diff=np.linspace(-.8, .8, n),
            proba_fair_close1_diff=np.linspace(.6, -.6, n),
            proba_fair_close2_diff=np.linspace(-.2, .7, n)))
        for market in ('open', 'close1', 'close2'):
            for side in ('red', 'blue'):
                frame[f'dec_{market}_{side}'] = 2.1
                frame[f'dec_fair_{market}_{side}'] = 2.
        # Missing closing inputs must not remove a row from the opening cohort.
        frame.loc[25, 'proba_fair_close1_diff'] = np.nan
        frame.loc[45, 'dec_close2_red'] = np.nan
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.object(workflow, 'display'):
            source = Path(tmp)/'history.csv'
            frame.to_csv(source, index=False)
            self.pkt = workflow.load_experiment(
                history_path=source, test_data_path=None,
                features=['proba_fair_open_diff', 'strength', 'elo_pred'], model_market='open',
                train_start='2024-01-01', val_start='2025-01-21', test_start='2025-02-10')
            self.assertEqual(list(Path(tmp).iterdir()), [source])
        model = SimpleNamespace(
            model=SimpleNamespace(exog_names=['const', 'proba_fair_open_diff']),
            predict=lambda x: 1 / (1 + np.exp(-x['proba_fair_open_diff'])),
            get_prediction=lambda x: SimpleNamespace(summary_frame=lambda:
                pd.DataFrame({'se': np.full(len(x), .03)})))
        self.fit = {'model': model, 'model_se': model}

    def evaluate(self, markets=('open', 'close1', 'close2')):
        with redirect_stdout(io.StringIO()), patch.object(workflow, 'display'):
            return workflow.evaluate_markets(self.pkt, self.fit, model_market='open', markets=markets)

    def test_markets_reuse_one_model_and_training_transforms_without_changing_inputs(self):
        original = self.pkt['val_df'].copy(deep=True)
        with patch.object(workflow, 'train_logit_model') as train:
            predictions, metrics = self.evaluate()
            train.assert_not_called()
        pd.testing.assert_frame_equal(original, self.pkt['val_df'])
        self.assertEqual(len(metrics), 9)
        self.assertEqual(len(predictions['open']['val']), 20)
        self.assertEqual(len(predictions['close1']['val']), 19)
        self.assertEqual(len(predictions['close2']['test']), 19)
        for market, frames in predictions.items():
            for split, frame in frames.items():
                if market == 'open':
                    design = self.pkt[f'X_{split}'].loc[frame.index]
                else:
                    # Independently substitute the raw feature, then reuse the
                    # opening scaler/encoder rather than fitting a new transform.
                    raw = self.pkt[f'{split}_df'].loc[frame.index].copy()
                    raw['proba_fair_open_diff'] = raw[f'proba_fair_{market}_diff']
                    design = TrainTestBuilder.prepare_inference_data(
                        raw, self.pkt['scaler'], self.pkt['encoder'])
                expected = predict_logit(design, self.fit['model_se'], self.fit['model_se'])
                np.testing.assert_allclose(frame.proba_red, expected.proba_red, rtol=0, atol=0)
                np.testing.assert_allclose(frame.prediction_se, expected.proba_se, rtol=0, atol=0)
        self.assertFalse(np.allclose(predictions['open']['test'].proba_red,
                                     predictions['close1']['test'].proba_red))

    def test_closing_model_rejects_other_markets(self):
        with self.assertRaisesRegex(ValueError, 'own odds market'):
            workflow.evaluate_markets(self.pkt, self.fit, model_market='close1', markets=('close2',))

    def test_betting_reports_receive_the_matching_market_frame_and_policy(self):
        predictions, _ = self.evaluate()
        policies = {market: object() for market in predictions}
        def run(report, **kwargs):
            market, = kwargs['markets']
            self.assertIs(kwargs['predictions'][market], predictions[market][report.split])
            self.assertIs(kwargs['betting_params'][market], policies[market])
            self.assertEqual(report.model_family, 'open_models')
            return {market: (pd.DataFrame(), pd.DataFrame())}
        with patch.object(workflow, 'run_results', side_effect=run) as report, \
             patch.object(workflow, 'display'), redirect_stdout(io.StringIO()):
            results = workflow.run_betting_reports(predictions,
                model_market='open', probability_model='inference', markets=tuple(predictions),
                splits=('val', 'test'), initial_bankroll=500, kelly_params=policies)
        self.assertEqual(report.call_count, 6)
        self.assertEqual(set(results['val']), {'open', 'close1', 'close2'})


if __name__ == '__main__':
    unittest.main()
