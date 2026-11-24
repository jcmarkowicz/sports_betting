"""Prepare isolated inference predictions from a frozen training-only GA winner."""
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from ufc_betting.config import VAL_START_DATE, TEST_START_DATE
from ufc_betting.Models.LogisticRegression.regularized import (
    BuilderPreprocessor, fit_regularized_probability,
)


def prepare_inference_reports(run_dir, period_name, *, splits_dir,
                              full_features_path, output_dir):
    """Use the winner's exact alpha/features; no search or policy tuning.

    Validation refits the saved training model's surviving columns. Test fits
    preprocessing and L1 selection on train+validation with the same numeric
    alpha, then refits surviving columns without a penalty. Test never fits.
    Generated CSVs follow the prediction layout expected by run_results.
    """
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if not (run_dir / 'completion.json').is_file():
        raise ValueError(f'Choose a completed search run: {run_dir}')
    config = json.loads((run_dir / 'run_config.json').read_text())
    period = run_dir / period_name
    winner = json.loads((period / 'winner.json').read_text())
    if pd.Timestamp(winner['cutoff']) != pd.Timestamp(VAL_START_DATE):
        raise ValueError('Full validation requires the winner at the validation start')
    with (period / 'model.pkl').open('rb') as stream:
        bundle = pickle.load(stream)
    alpha = float(winner['alpha'])
    if bundle['features'] != winner['features'] or not np.isclose(bundle['alpha'], alpha):
        raise ValueError('Saved model and winner specification disagree')
    date, target = config['date_col'], config['target_col']
    keys = [date, 'fighter_red', 'fighter_blue']
    required = list(dict.fromkeys(config['mandatory_features'] + config['optional_features']
        + ([config['market_probability_col']] if config['market_probability_col'] else [])
        + (config['offered_odds_cols'] or [])))
    raw = {split: pd.read_csv(Path(splits_dir) / f'{split}.csv')
           for split in ('train', 'val', 'test')}
    for split, frame in raw.items():
        frame[date] = pd.to_datetime(frame[date], errors='raise').dt.normalize()
        bounds = {
            'train': frame[date] < pd.Timestamp(VAL_START_DATE),
            'val': (frame[date] >= pd.Timestamp(VAL_START_DATE)) & (frame[date] < pd.Timestamp(TEST_START_DATE)),
            'test': frame[date] >= pd.Timestamp(TEST_START_DATE),
        }
        if not bounds[split].all() or frame.duplicated(keys).any():
            raise ValueError(f'Invalid dates or duplicate fights in {split}')
    missing = set(required) - set.intersection(*(set(f.columns) for f in raw.values()))
    if missing:
        source = pd.read_csv(full_features_path)
        source[date] = pd.to_datetime(source[date], errors='raise').dt.normalize()
        derived = {}
        for feature in missing:
            if feature not in source and feature.endswith('_1') and feature[:-2] in source:
                values = pd.to_numeric(source[feature[:-2]], errors='raise')
                if not values.dropna().isin([0, 1]).all():
                    raise ValueError(f'Not a binary feature: {feature}')
                derived[feature] = values
        source = pd.concat([source, pd.DataFrame(derived, index=source.index)], axis=1).copy()
        for split, frame in raw.items():
            needed = [name for name in required if name not in frame]
            if needed:
                merged = frame.merge(source[keys + needed].copy(), on=keys, how='left',
                                     validate='one_to_one', indicator=True, sort=False)
                if not merged['_merge'].eq('both').all():
                    raise ValueError(f'Missing source features for {split}; supply a full-feature file covering this split')
                raw[split] = merged.drop(columns='_merge')
    splits, coverage = {}, []
    for split, frame in raw.items():
        eligible = frame.loc[frame[target].isin([0, 1])].dropna(subset=required).copy()
        eligible = eligible.sort_values(date, kind='stable').reset_index(drop=True)
        for feature in config['categorical_cols']:
            if feature in required:
                eligible[feature] = eligible[feature].astype('category')
        if eligible.empty:
            raise ValueError(f'No eligible {split} fights')
        splits[split] = eligible
        coverage.append(dict(split=split, input_rows=len(frame), eligible_rows=len(eligible)))

    features = winner['features']
    train_design = bundle['preprocessing'].transform(splits['train'][features])
    if len(train_design) != winner['train_rows']:
        raise ValueError('Training cohort changed since search')
    np.testing.assert_allclose(sm.add_constant(train_design, has_constant='add'),
                               bundle['model'].model.exog, rtol=1e-10, atol=1e-10)
    np.testing.assert_array_equal(splits['train'][target], bundle['model'].model.endog)

    predictions, summaries = {}, []
    for split, fit_mode in (('val', 'train'), ('test', 'trainval')):
        if split == 'val':
            training, prep, regularized = splits['train'], bundle['preprocessing'], bundle['model']
            encoded = train_design
        else:
            training = pd.concat([splits['train'], splits['val']], ignore_index=True)
            prep = BuilderPreprocessor()
            encoded = prep.fit_transform(training[features])
            regularized = fit_regularized_probability(encoded, training[target], alpha=alpha)
        design = sm.add_constant(encoded, has_constant='add')
        selected = design.columns[~np.asarray(regularized.mle_retvals['trimmed'], dtype=bool)]
        if not len(selected) or not np.isfinite(design.to_numpy(dtype=float)).all():
            raise ValueError('Invalid inference training design')
        with warnings.catch_warnings():
            warnings.simplefilter('error', ConvergenceWarning)
            model = sm.Logit(training[target], design[selected]).fit(disp=False, maxiter=1000)
        if not model.mle_retvals['converged'] or not np.isfinite(model.params).all():
            raise ValueError('Inference refit did not converge')
        evaluation = splits[split]
        inputs = sm.add_constant(prep.transform(evaluation[features]), has_constant='add')[selected]
        if not np.isfinite(inputs.to_numpy(dtype=float)).all():
            raise ValueError(f'Nonfinite {split} prediction inputs')
        summary = model.get_prediction(inputs).summary_frame()
        frame = evaluation.copy()
        # Remove alternative prediction fields so stale probabilities cannot
        # override the inference predictions in read_frozen_predictions.
        frame = frame.drop(columns=['choice_proba', 'choice_fighter_bool', 'risk_choice_proba'], errors='ignore')
        frame['date'], frame['winner'] = frame[date], frame[target]
        frame['proba_red'] = np.asarray(model.predict(inputs))
        frame['proba_blue'] = 1 - frame.proba_red
        frame['risk_red_proba'] = frame.proba_red
        frame['prediction_se'] = np.asarray(summary['se'])
        frame['pred_winner'] = (frame.proba_red >= .5).astype(int)
        frame['probability_model'] = 'inference'
        if not frame.proba_red.between(0, 1).all() or not np.isfinite(frame.prediction_se).all():
            raise ValueError('Invalid inference predictions or uncertainty')
        frame['model_alpha'] = alpha
        predictions[split] = frame
        destination = output_dir / 'predictions' / fit_mode / 'open' / 'inference'
        destination.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination / f'{split}_with_open.csv', index=False)
        summaries.append(dict(split=split, fit_mode=fit_mode, alpha=alpha,
                              training_rows=len(training), evaluation_rows=len(frame),
                              selected_columns=list(selected)))
    (output_dir / 'manifest.json').write_text(json.dumps(dict(
        run_dir=str(run_dir.resolve()), period=period_name, features=features,
        alpha=alpha, alpha_policy='fixed winner alpha for both fits',
        fits=summaries, coverage=coverage), indent=2))
    return dict(predictions_root=output_dir / 'predictions', predictions=predictions,
                fits=pd.DataFrame(summaries), coverage=pd.DataFrame(coverage), winner=winner)
