"""Append missing void-fight predictions using an existing predictor; never fit.

Run with --run-dir and --evaluation-csv pointing to the original evaluation
split. Original exports are backed up before replacement. Existing probabilities
are preserved exactly as parsed from the CSV.
"""
from pathlib import Path
import sys
import json
import shutil

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
from ufc_betting.Models.AutoGluon.train import read_split, score_evaluation, write_json


def restore_void_predictions(run_dir, evaluation_csv, *, strict_features=False,
                             allow_python_version_mismatch=False, reproduction_tolerance=1e-6):
    from autogluon.tabular import TabularPredictor

    run_dir = Path(run_dir)
    config = json.loads((run_dir / 'run_config.json').read_text())
    features = config['features']
    source = read_split(evaluation_csv, features, strict_features=strict_features, include_void=True)
    old = pd.read_csv(run_dir / 'predictions.csv', float_precision='round_trip')
    old['date'] = pd.to_datetime(old.date).dt.normalize()
    keys = ['date', 'fighter_red', 'fighter_blue']
    if source.duplicated(keys).any() or old.duplicated(keys).any():
        raise ValueError('Duplicate evaluation fight keys')
    original, target = old.set_index(keys), source.set_index(keys)
    if len(original.index.difference(target.index)):
        raise ValueError('Source split does not cover every existing prediction')
    matching = target.loc[original.index]
    # Prevent using regenerated feature values with an older fitted input snapshot.
    for column in list(dict.fromkeys(features + ['winner'])):
        a, b = original[column], matching[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            agrees = np.allclose(a, b, rtol=1e-9, atol=1e-10, equal_nan=True)
        else:
            agrees = (a.eq(b) | (a.isna() & b.isna())).all()
        if not agrees:
            raise ValueError(f'Evaluation source differs from saved input: {column}')
    missing = target.loc[target.index.difference(original.index)].reset_index()
    if missing.empty:
        print(f'{run_dir}: no missing predictions')
        return old
    if not missing.winner.isin([2, 3]).all():
        raise ValueError('Missing rows include binary outcomes; this repair only appends void fights')
    if pd.Timestamp(config['history_end']) >= source.date.min():
        raise ValueError('Evaluation overlaps training')
    predictor = TabularPredictor.load(str(run_dir / 'predictor'),
        require_py_version_match=not allow_python_version_mismatch)
    selection = json.loads((run_dir / 'model_selection.json').read_text())
    model = selection['evaluation_model']
    # Use the complete original evaluation batch: some foundation-model inference
    # can depend on batching. Check all saved rows before changing exports.
    check = old
    reproduced = predictor.predict_proba(check[features], model=model)[1].to_numpy()
    if not np.isfinite(reproduction_tolerance) or not 0 <= reproduction_tolerance <= .001:
        raise ValueError('Reproduction tolerance must be between 0 and 0.001')
    if not np.allclose(reproduced, check.proba_red, rtol=0, atol=reproduction_tolerance):
        error = float(np.max(np.abs(reproduced - check.proba_red)))
        raise ValueError(f'Loaded predictor does not reproduce saved probabilities (max error {error:.8g}); exports unchanged')
    missing['proba_red'] = predictor.predict_proba(missing[features], model=model)[1].to_numpy()
    if not np.isfinite(missing.proba_red).all() or not missing.proba_red.between(0, 1).all():
        raise ValueError('Invalid repaired probabilities')
    missing['predicted_winner'] = missing.proba_red.ge(.5).astype(int)
    combined = pd.concat([old, missing.reindex(columns=old.columns)], ignore_index=True)
    combined = combined.sort_values('date', kind='stable').reset_index(drop=True)
    metrics = score_evaluation(combined, combined.proba_red)
    backup = run_dir / 'before_void_prediction_repair'
    backup.mkdir(exist_ok=False)
    for name in ('predictions.csv', 'run_config.json', 'metrics.json', 'completion.json'):
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, backup / name)
    combined.to_csv(run_dir / 'predictions.csv', index=False)
    config.update(evaluation_rows=len(combined),
                  evaluation_scored_rows=int(combined.winner.isin([0, 1]).sum()),
                  evaluation_start=combined.date.min(), evaluation_end=combined.date.max())
    write_json(run_dir / 'run_config.json', config)
    write_json(run_dir / 'metrics.json', metrics)
    if (run_dir / 'completion.json').is_file():
        completion = json.loads((run_dir / 'completion.json').read_text())
        completion['metrics'] = metrics
        write_json(run_dir / 'completion.json', completion)
    write_json(run_dir / 'void_prediction_repair.json', dict(
        added_rows=len(missing), source=str(Path(evaluation_csv).resolve()),
        model=model, original_probabilities_preserved=True,
        reproduction_tolerance=reproduction_tolerance,
        reproduction_max_absolute_error=float(np.max(np.abs(reproduced - check.proba_red))),
    ))
    print(f'{run_dir}: added {len(missing)} void predictions; {len(combined)} total rows')
    return combined


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--evaluation-csv', type=Path, required=True)
    parser.add_argument('--strict-features', action='store_true')
    parser.add_argument('--allow-python-version-mismatch', action='store_true')
    parser.add_argument('--reproduction-tolerance', type=float, default=1e-6)
    args = parser.parse_args()
    restore_void_predictions(args.run_dir, args.evaluation_csv,
        strict_features=args.strict_features,
        allow_python_version_mismatch=args.allow_python_version_mismatch,
        reproduction_tolerance=args.reproduction_tolerance)
