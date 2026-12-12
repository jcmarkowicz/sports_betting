"""Attach or infer predictions for saved fight paths."""
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_betting.BettingStrategy.paths.sampled_paths import load_sampled_paths

def predict_intermediate_paths(paths, *, prediction_model, prediction_model_type,
                               prediction_scalers, prediction_encoders,
                               prediction_se_model=None, search_market='close1'):
    """Infer on already sampled prices; never sample, fit or save anything.

    search_market is a downstream Kelly-search label, selected only at evaluation
    time. Intermediate execution prices are also placed in close1 columns for
    the existing simulator. The stored original paths are never modified.
    """
    from ufc_betting.BettingStrategy.monte_carlo.market_policy import load_predictor
    from ufc_betting.BettingStrategy.monte_carlo.market_policy import predict_sampled_prices
    from ufc_betting.Models.datasets.odds_input import replace_opening_odds
    from ufc_betting.BettingStrategy.policies.kelly_scaling import decimal_to_american

    if search_market not in ('close1', 'close2'):
        raise ValueError('search_market must be close1 or close2 for intermediate execution')
    predictor = load_predictor(prediction_model, prediction_model_type,
                               prediction_scalers, prediction_encoders, prediction_se_model)
    outputs = []
    for frame in load_sampled_paths(paths):
        columns = ['dec_intermediate_red', 'dec_intermediate_blue']
        if not set(columns) <= set(frame):
            raise ValueError('Paths must contain saved dec_intermediate_red/blue prices')
        prices = frame[columns].to_numpy(float)
        if not np.isfinite(prices).all() or (prices <= 1).any():
            raise ValueError('Intermediate decimal prices must be finite and greater than 1')
        for market in ('close1', 'close2'):
            for side in ('red', 'blue'):
                recorded = f'recorded_{market}_{side}'
                if recorded not in frame:
                    raise ValueError(f'Missing original endpoint: {recorded}')
                # Reset previous evaluation overrides before switching models.
                frame[f'dec_{market}_{side}'] = frame[recorded]
        frame = frame.drop(columns=[c for c in (
            'risk_proba_red', 'risk_proba_blue', 'risk_red_proba', 'risk_choice_proba',
            'prediction_se', 'se', 'choice_proba', 'choice_fighter_bool', 'odds_type',
            'correct_pred', 'prob_winner',
        ) if c in frame])
        frame = predict_sampled_prices(frame, prices, predictor, prediction_model_type)
        if search_market != 'close1':
            frame = replace_opening_odds(frame, search_market, prices=prices, features=[])
        for stage in {'close1', search_market}:
            for index, side in enumerate(('red', 'blue')):
                frame[f'{stage}_{side}'] = [decimal_to_american(x) for x in prices[:, index]]
        frame['execution_odds_type'] = 'intermediate'
        frame.attrs['generation'] = dict(frame.attrs.get('generation', {}),
                                         odds_type=search_market, sample_prices=True)
        outputs.append(frame)
    return outputs


# Compatibility import for existing callers.
from ufc_betting.BettingStrategy.inputs.prediction_alignment import attach_path_predictions
