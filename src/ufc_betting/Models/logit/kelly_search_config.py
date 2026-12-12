"""Edit this config and run the file to search LR betting parameters.

Uses train-only validation predictions and existing shared bootstrap paths.
No prediction models are trained and no paths are generated. This file can
also be passed to BettingStrategy/workflows/run_kelly_search.py.
"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ufc_betting.config import settings, VAL_START_DATE, TEST_START_DATE
from ufc_betting.Models.logit import train_config
from ufc_betting.BettingStrategy.workflows.configured_kelly_search import run_configured_search

# Choose 'inference' or 'regularized'. Preserve the saved prediction SEs.
probability_model = 'inference'
MODEL_FAMILY = 'open_models'  # 'open_models' or separately fitted 'market_models'.
RUN_NAME = train_config.RUN_NAME
predictions_root = train_config.OUTPUT_DIR
params_dir = settings.data_dir / 'kelly_params' / 'logit' / RUN_NAME / probability_model


def prediction_path(market):
    if MODEL_FAMILY not in ('open_models', 'market_models'):
        raise ValueError('MODEL_FAMILY must be open_models or market_models')
    model_market = 'open' if MODEL_FAMILY == 'open_models' else market
    return predictions_root / 'train' / model_market / probability_model / f'val_with_{market}.csv'

run_config = {
    # Warn and skip sampled fights without a model prediction; do not invent probabilities.
    'skip_missing_predictions': True,
    'split': 'val',
    'start_date': VAL_START_DATE,  # Inclusive source fight date.
    'stop_date': TEST_START_DATE,  # Exclusive source fight date.
    'paths_path': settings.data_dir / 'bootstrapped_paths/sampled_fights_recorded_prices_2024-05-11_to_2026-02-07',
    'n_trials': 250,
    'n_paths': 3000,
    'seed': 42,
    'initial_bankroll': 500,
    'score_kwargs': {
        'score_type': 'event_log_growth',
        'drawdown_penalty': 0.01,
        'ulcer_penalty': 0.02,
        'drawdown_tail_fraction': 0.4,
        'wealth_floor': 0.001,
    },
    'searches': [
        {
            'name': f'lr_{probability_model}_open',
            'market': 'open',
            'predictions_path': prediction_path('open'),
            'params_dir': params_dir,
        },
        {
            'name': f'lr_{probability_model}_close1',
            'market': 'close1',
            'predictions_path': prediction_path('close1'),
            'params_dir': params_dir,
        },
        {
            'name': f'lr_{probability_model}_close2',
            'market': 'close2',
            'predictions_path': prediction_path('close2'),
            'params_dir': params_dir,
        },
    ],
}

# Opening-model closing exports use closing feature inputs with the fitted opening
# parameters. MODEL_FAMILY also controls the genetic-result notebooks so their
# predictions match these searches. Rerun the search after changing model family.
# Keep the open search first, or supply an existing
# opening_params_path explicitly when running closing searches alone.

if __name__ == '__main__':
    results = run_configured_search(run_config)
