import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder
from ufc_betting.Models.logit.prediction.inference import predict_logit
from ufc_betting.Models.logit.training.lr_workflow import make_builder, run_inference


def test_numeric_only_saved_inference_matches_direct_prediction(tmp_path):
    rng = np.random.default_rng(28)
    frame = pd.DataFrame({'x': rng.normal(size=180)})
    frame['winner'] = rng.binomial(1, 1 / (1 + np.exp(-frame.x)))
    frame['dec_open_red'] = 2.1
    frame['dec_open_blue'] = 1.9
    scaler = StandardScaler().fit(frame[['x']])
    design = TrainTestBuilder.prepare_inference_data(frame, scaler, None)
    fitted = sm.Logit(frame.winner, sm.add_constant(design)).fit(disp=False)
    model_path = tmp_path / 'model.pkl'
    fitted.save(model_path)
    scaler_path, encoder_path = tmp_path / 'scaler.pkl', tmp_path / 'encoder.pkl'
    joblib.dump(scaler, scaler_path)
    joblib.dump(None, encoder_path)
    expected = predict_logit(design, fitted, fitted)
    actual = run_inference(frame, model_path=model_path, model_se_path=model_path,
                           scaler_path=scaler_path, encoder_path=encoder_path,
                           probability_model='inference', model_type='open', odds_type='open')
    np.testing.assert_allclose(actual.proba_red, expected.proba_red, rtol=0, atol=0)
    np.testing.assert_allclose(actual.proba_se, expected.proba_se, rtol=0, atol=0)
    assert len(actual) == len(frame)


def test_training_builder_matches_notebook_required_feature_filtering():
    frame = pd.DataFrame({'date': ['2020-01-01', '2020-02-01'],
                          'winner': [0, 1], 'x': [1., 2.],
                          'unrelated': [np.nan, np.nan]})
    actual = make_builder(frame, ['x'], 'open')
    expected = TrainTestBuilder(frame, ['x'], 'winner', 'date', 'open',
                                2010, 2, 26, required_features_only=True,
                                retain_void_evaluation=True)
    pd.testing.assert_frame_equal(actual.df, expected.df)
    assert len(actual.df) == 2
