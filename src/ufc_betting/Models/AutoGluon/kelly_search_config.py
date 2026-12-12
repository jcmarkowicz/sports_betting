"""Run this file directly or pass it to workflows/run_kelly_search.py.

Select prediction models with entries in searches. Only betting parameters are
fitted; models are not retrained and existing bootstrap paths are never changed.
"""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ufc_betting.config import settings, VAL_START_DATE, TEST_START_DATE
from ufc_betting.BettingStrategy.workflows.configured_kelly_search import run_configured_search

run_config = {
    'split': 'val',
    'start_date': VAL_START_DATE,        # Inclusive original fight date.
    'stop_date': TEST_START_DATE,        # Exclusive original fight date.
    'paths_path': settings.data_dir / 'bootstrapped_paths/sampled_fights_recorded_prices_2024-05-11_to_2026-02-07',
    'n_trials': 250,
    'n_paths': 100,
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
            'name': 'autogluon_open',
            'market': 'open',
            'predictions_path': settings.project_root / 'models/autogluon/open/extreme_quality/train_val/predictions.csv',
            'standard_error': 0.0,  # No exported AutoGluon uncertainty estimate.
            'params_dir': settings.data_dir / 'kelly_params/autogluon',
        },
        {
            'name': 'autogluon_close1',
            'market': 'close1',
            'predictions_path': settings.project_root / 'models/autogluon/close1/extreme_quality/train_val/predictions.csv',
            'standard_error': 0.0,  # No exported AutoGluon uncertainty estimate.
            'params_dir': settings.data_dir / 'kelly_params/autogluon',
        },
        {
            'name': 'autogluon_close2',
            'market': 'close2',
            'predictions_path': settings.project_root / 'models/autogluon/close2/extreme_quality/train_val/predictions.csv',
            'standard_error': 0.0,  # No exported AutoGluon uncertainty estimate.
            'params_dir': settings.data_dir / 'kelly_params/autogluon',
        },
        # Add entries for close1/close2, LR inference, regularized LR, or other
        # models. Each entry chooses a CSV, execution market and output directory.
        # For closing searches, place the opening search first or specify
        # opening_params_path pointing to an existing open.json.
        # column_map can rename arbitrary CSV columns to canonical names:
        # {'red_win_probability': 'proba_red', 'event_date': 'date'}.
    ],
}


if __name__ == '__main__':
    results = run_configured_search(run_config)
