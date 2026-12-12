"""Prepare saved AutoGluon predictions and Kelly policies for notebook reports.

The notebooks choose paths and markets. This module validates the saved evaluation,
adapts its columns, and writes report inputs without training or changing models.
"""
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
import pandas as pd

from ufc_betting.config import VAL_START_DATE, TEST_START_DATE
from ufc_betting.BettingStrategy.policies.betting_params import BettingParams


def load_saved_run(run_dir, *, require_complete=False):
    """Read predictions and run metadata, optionally requiring successful completion."""
    for filename in ('run_config.json', 'predictions.csv'):
        if not (run_dir / filename).is_file():
            raise FileNotFoundError(
                f'Missing {run_dir / filename}. Check RUNS_ROOT and selected splits.')
    completed = (run_dir / 'completion.json').is_file()
    if require_complete and not completed:
        raise ValueError(f'AutoGluon run is not complete: {run_dir}')
    config = json.loads((run_dir / 'run_config.json').read_text())
    return pd.read_csv(run_dir / 'predictions.csv'), config, completed


def validate_predictions(frame, run_config, split, markets):
    """Check chronological boundaries, fight uniqueness, outcomes, probabilities and odds."""
    boundary = pd.Timestamp(VAL_START_DATE if split == 'val' else TEST_START_DATE)
    if pd.Timestamp(run_config['history_end']) >= boundary:
        raise ValueError(f'{split}: training history overlaps evaluation.')
    frame['date'] = pd.to_datetime(frame['date'], errors='raise')
    in_split = frame['date'] >= boundary
    if split == 'val':
        in_split &= frame['date'] < pd.Timestamp(TEST_START_DATE)
    if frame.empty or not in_split.all():
        raise ValueError(f'Predictions must contain only the original {split} split.')
    if frame.duplicated(['date', 'fighter_red', 'fighter_blue']).any():
        raise ValueError('Duplicate evaluation fights.')
    if len(frame) != run_config['evaluation_rows'] or not frame['winner'].isin([0, 1, 2, 3]).all():
        raise ValueError('Prediction rows/outcomes do not match the saved evaluation.')
    if not np.isfinite(frame['proba_red']).all() or not frame['proba_red'].between(0, 1).all():
        raise ValueError('Invalid saved AutoGluon probabilities.')
    required = {f'dec_{prefix}{market}_{side}' for prefix in ('', 'fair_')
                for market in markets for side in ('red', 'blue')}
    if required - set(frame):
        raise ValueError(f'Missing market odds: {sorted(required - set(frame))}')


def format_report_predictions(frame, *, drop_legacy_se=False):
    """Adapt saved probabilities to the simulator schema without changing their values."""
    frame = frame.drop(columns=['choice_proba', 'choice_fighter_bool', 'risk_choice_proba'], errors='ignore').copy()
    frame['proba_blue'] = 1 - frame['proba_red']
    frame['risk_red_proba'] = frame['proba_red']
    frame['pred_winner'] = (frame['proba_red'] >= .5).astype(int)
    if drop_legacy_se:
        frame = frame.drop(columns=['proba_se', 'se'], errors='ignore')
    frame['prediction_se'] = 0.0  # Schema placeholder; all policy z values are disabled.
    frame['probability_model'] = 'inference'  # Shared report routing label, not an LR refit.
    frame['model_source'] = 'autogluon'
    return frame


def save_report_inputs(frame, output_dir, source_params, split, fit_mode, model_market, markets):
    """Export frozen predictions and policies with unsupported uncertainty penalties disabled."""
    predictions_root = output_dir / 'predictions'
    prediction_dir = predictions_root / fit_mode / model_market / 'inference'
    params_dir = output_dir / 'params'
    prediction_dir.mkdir(parents=True, exist_ok=True)
    params_dir.mkdir(parents=True, exist_ok=True)
    original_z = {}
    for market in markets:
        frame.to_csv(prediction_dir / f'{split}_with_{market}.csv', index=False)
        source = BettingParams.load(source_params / f'{market}.json')
        opening = replace(source.opening_params, z=None) if source.opening_params is not None else None
        replace(source, z=None, opening_params=opening).save(params_dir / f'{market}.json')
        original_z[market] = source.z
    paths = dict(predictions_root=predictions_root, params_dir=params_dir,
                 output_dir=output_dir / 'plots')
    return paths, original_z


def save_report_manifest(output_dir, run_dir, source_params, *, split, markets,
                         fit_mode, completed, row_count, original_z,
                         model_market, initial_bankroll):
    """Record input provenance and the policy adjustments made for this report."""
    manifest = {
        'source_predictions': str((run_dir / 'predictions.csv').resolve()),
        'source_params': str(source_params.resolve()), 'model_source': 'autogluon',
        'split': split, 'markets': list(markets), 'fit_mode': fit_mode,
        'source_run_complete': completed, 'evaluation_rows': row_count,
        'uncertainty_adjustment': 'disabled for market and embedded opening policies: no probability SE',
        'original_z': original_z, 'effective_z': None,
        'prediction_policy': 'frozen opening-model probabilities for all markets',
    }
    if model_market != 'open':
        manifest.update(
            prediction_policy=f'saved AutoGluon {model_market} probabilities; {model_market} Kelly execution',
            show_probability_diagnostics=False, initial_bankroll=initial_bankroll)
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))


def prepare_report(split, *, runs_root, output_root, source_params,
                   model_market='open', markets=('open',), require_complete=False,
                   initial_bankroll=500):
    """Prepare one evaluation split and return the path arguments for run_results.

    runs_root contains train_val/ and/or trainval_test/. model_market selects
    the prediction routing folder; markets selects the quoted prices to export.
    Opening reports allow saved predictions from unfinished runs; callers can
    require a completion marker, as the close1 notebook does.
    """
    run_name, fit_mode = {'val': ('train_val', 'train'),
                          'test': ('trainval_test', 'trainval')}[split]
    run_dir = Path(runs_root) / run_name
    output_dir = Path(output_root) / run_name
    source_params = Path(source_params)
    frame, run_config, completed = load_saved_run(run_dir, require_complete=require_complete)
    validate_predictions(frame, run_config, split, markets)
    frame = format_report_predictions(frame, drop_legacy_se=model_market != 'open')
    paths, original_z = save_report_inputs(
        frame, output_dir, source_params, split, fit_mode, model_market, markets)
    save_report_manifest(
        output_dir, run_dir, source_params, split=split, markets=markets,
        fit_mode=fit_mode, completed=completed, row_count=len(frame),
        original_z=original_z, model_market=model_market, initial_bankroll=initial_bankroll)
    print(f'{split}: {len(frame)} fights; training history ends {run_config["history_end"]}')
    print('Source run completion marker:', 'present' if completed else 'MISSING; using saved predictions only')
    return paths
