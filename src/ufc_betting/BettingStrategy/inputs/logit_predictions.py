"""Prepare saved or monthly LR predictions for betting searches."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from ufc_betting.config import settings, config
from ufc_betting.Models.datasets.odds_input import replace_opening_odds
from ufc_betting.Models.logit.prediction.alpha_history import discover_alpha_history
from ufc_betting.Models.logit.training.opening_model import prepare_history
from ufc_betting.Models.logit.prediction.monthly_predictions import apply_monthly_logit_models
ODDS_TYPES = config.odds_types

def load_validation_predictions(input_path, odds_type='close1', *, alpha_history=None,
                                training_input=None, search_dir=None,
                                use_monthly_models=True, model_refit_months=1):
    """Recompute predictions using the notebook's saved preprocessing artifacts.

    The input is an already selected validation cohort; every row is retained.
    By default discover other runs' monthly alphas and refit when available.
    alpha_history accepts a DataFrame or CSV path; an empty DataFrame means
    no monthly selections. Set use_monthly_models=False for saved-model only.
    Close prices replace only the opening market-probability feature, as in
    the notebook. Inference probabilities and SE use the separate saved model.
    """
    if odds_type not in ODDS_TYPES:
        raise ValueError(f'odds_type must be one of {ODDS_TYPES}')
    frame = pd.read_csv(input_path)
    frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.normalize()
    frame = frame.sort_values('date', kind='stable').reset_index(drop=True)
    keys = ['date', 'fighter_red', 'fighter_blue']
    if frame.empty or frame.date.isna().any() or frame.duplicated(keys).any():
        raise ValueError('Validation requires nonempty, dated, unique fights')

    # Fail rather than silently removing rows from the requested full cohort.
    training = pd.read_csv(settings.data_dir / 'model_results/train_logit_open.csv')
    training['date'] = pd.to_datetime(training.date).dt.normalize()
    if not frame.merge(training[keys], on=keys, how='inner').empty:
        raise ValueError('Validation contains opening-model training fights')

    model = sm.load(config.model_open_path)
    inference = sm.load(config.model_open_se_path)
    scaler = joblib.load(config.scaler_open_path)
    encoder = joblib.load(config.encoder_open_path)
    features = replace_opening_odds(frame, odds_type)[list(config.open_feats)]
    numeric = list(scaler.feature_names_in_)
    categorical = list(encoder.feature_names_in_)
    scaled = pd.DataFrame(scaler.transform(features[numeric]),
                          columns=numeric, index=frame.index)
    encoded = pd.DataFrame(encoder.transform(features[categorical]),
                           columns=encoder.get_feature_names_out(categorical),
                           index=frame.index)
    design = sm.add_constant(pd.concat([scaled, encoded], axis=1),
                             has_constant='add')
    if not np.isfinite(design.to_numpy(dtype=float)).all():
        raise ValueError('Validation model features must be finite')
    frame['proba_red'] = np.asarray(model.predict(design[model.model.exog_names]))
    prediction = inference.get_prediction(design[inference.model.exog_names]).summary_frame()
    frame['risk_red_proba'] = prediction['predicted'].to_numpy()
    frame['prediction_se'] = prediction['se'].to_numpy()
    frame['proba_blue'] = 1 - frame.proba_red
    frame['pred_winner'] = (frame.proba_red >= .5).astype(int)
    frame['odds_type'] = odds_type
    frame['prediction_source'] = 'saved_open_logit'
    if use_monthly_models:
        if alpha_history is None:
            alpha_history = discover_alpha_history(search_dir)
        elif not isinstance(alpha_history, pd.DataFrame):
            path = Path(alpha_history)
            alpha_history = pd.read_csv(path, float_precision='round_trip')
            alpha_history['alpha_source'] = str(path)
        training = pd.DataFrame()
        if not alpha_history.empty:
            training_path = (Path(training_input) if training_input is not None else
                             settings.data_dir / 'training_data/entire_odds_stats_2026-03-07.csv')
            training, _ = prepare_history(pd.read_csv(training_path))
        frame = apply_monthly_logit_models(frame, training, alpha_history, odds_type,
                                           model_refit_months=model_refit_months)
    return frame


