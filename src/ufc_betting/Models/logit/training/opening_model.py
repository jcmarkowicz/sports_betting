"""Fit opening-only Logit models and predict with selected market odds."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ufc_betting.config import config
from ufc_betting.Models.datasets.odds_input import replace_opening_odds
from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.odds_features import devig_two_way
ODDS_TYPES = config.odds_types

def opening_features(features=None):
    features = list(config.open_feats if features is None else features)
    if not features or any('close1' in name or 'close2' in name for name in features):
        raise ValueError('Model training accepts opening features only')
    return features


def prepare_history(frame, *, features=None, train_size=.7):
    features = opening_features(features)
    builder = TrainTestBuilder(
        frame, features, target_col='winner', date_col='date', odds_type='open',
        year=2010, month=2, day=26, required_features_only=True,
    )
    split = builder.prepare_train_test(train_size, scale=False, group_dates=True)
    return split['filtered_df'], split


def fit_opening_bundle(frame, cutoff, alpha, *, features=None, cv_brier=None):
    """Fit prediction and inference logits on the same opening-only history."""
    features = opening_features(features)
    data = training_frame(frame, cutoff, features)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('alpha must be positive and finite')
    X = opening_feature_frame(data, features)
    preprocessor = make_preprocessor(X)
    design = preprocessor.fit_transform(X)
    model = fit_model(design, data.winner, alpha)
    full_design = sm.add_constant(design, has_constant='add')

    # Post-selection inference: retain an intercept and independent active terms.
    active = np.flatnonzero(np.abs(np.asarray(model.params)) > 1e-8)
    selected = [0]
    for column in active:
        if column != 0 and np.linalg.matrix_rank(full_design[:, selected + [column]]) > len(selected):
            selected.append(int(column))
    inference = sm.Logit(data.winner.to_numpy(), full_design[:, selected]).fit(
        disp=False, maxiter=1000
    )
    if (not inference.mle_retvals.get('converged', True)
            or not np.isfinite(inference.cov_params()).all()):
        raise ValueError('Opening inference Logit has no valid converged covariance')
    return dict(model=model, inference_model=inference, inference_columns=selected,
                preprocessor=preprocessor, features=features, training_odds_type='open',
                training_cutoff=str(pd.Timestamp(cutoff).date()),
                training_start=str(data.date.min().date()),
                training_last_date=str(data.date.max().date()), training_rows=len(data),
                alpha=float(alpha), cv_brier=cv_brier)


def make_preprocessor(frame):
    categorical = list(frame.select_dtypes(include=['category', 'object', 'bool', 'str']).columns)
    numeric = [name for name in frame if name not in categorical]
    return ColumnTransformer([
        ('numeric', StandardScaler(), numeric),
        ('categorical', OneHotEncoder(drop='first', handle_unknown='ignore',
                                     sparse_output=False), categorical),
    ], sparse_threshold=0)


def predict_odds(frame, bundle, odds_type='open'):
    """Selected market prices enter opening-feature slots; never retrain here."""
    if odds_type not in ODDS_TYPES:
        raise ValueError(f'odds_type must be one of {ODDS_TYPES}')
    result = frame.copy().reset_index(drop=True)
    result['date'] = pd.to_datetime(result.date).dt.normalize()
    if (result.date < pd.Timestamp(bundle['training_cutoff'])).any():
        raise ValueError('Cannot use a model on dates before its training cutoff')
    inputs = replace_opening_odds(result, odds_type, features=bundle['features'])
    # Keep execution-market fields in the output without overwriting opening history.
    for name in inputs:
        if odds_type in name and name.startswith(('dec_', 'proba_fair_')):
            result[name] = inputs[name]
    design = bundle['preprocessor'].transform(opening_feature_frame(inputs, bundle['features']))
    design = sm.add_constant(design, has_constant='add')
    p = np.asarray(bundle['model'].predict(design))
    infer_design = design[:, bundle['inference_columns']]
    inference = bundle['inference_model']
    prediction = inference.get_prediction(infer_design).summary_frame()
    risk_p = prediction['predicted'].to_numpy()
    se = prediction['se'].to_numpy()
    if not np.isfinite(np.column_stack((p, risk_p, se))).all():
        raise ValueError('Nonfinite model probability or inference SE')
    result['proba_red'], result['proba_blue'] = p, 1 - p
    result['risk_red_proba'], result['prediction_se'] = risk_p, se
    result['pred_winner'] = (p >= .5).astype(int)
    result['odds_type'] = odds_type
    result['model_alpha'] = bundle['alpha']
    result['model_training_cutoff'] = bundle['training_cutoff']
    result['prediction_source'] = f'delayed_open_logit_{odds_type}_inputs'
    return result


def fair_probabilities(prices):
    return np.asarray([devig_two_way(red, blue, method="power")[:2]
                       for red, blue in prices])


def training_frame(frame, cutoff, features):
    data = frame.copy()
    data['date'] = pd.to_datetime(data.date, errors='raise').dt.normalize()
    data = data.sort_values('date', kind='stable').reset_index(drop=True)
    if data.empty or data.date.isna().any() or (data.date >= pd.Timestamp(cutoff)).any():
        raise ValueError('All training rows must precede the model training cutoff')
    if not data.winner.isin([0, 1]).all() or data[features].isna().any().any():
        raise ValueError('Training requires complete opening features and binary outcomes')
    return data


def opening_feature_frame(frame, features):
    X = frame[list(features)].copy()
    for name in ('math_red', 'math_blue', 'elo_pred', 'womens_fight'):
        if name in X:
            X[name] = X[name].astype('category')
    return X


def fit_model(X, y, alpha):
    model = sm.Logit(np.asarray(y), sm.add_constant(X, has_constant='add')).fit_regularized(
        method='l1', alpha=alpha, disp=False, maxiter=1000,
    )
    if not model.mle_retvals.get('converged', True):
        raise ValueError('Opening Logit did not converge')
    return model

