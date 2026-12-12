"""Optuna Brier/accuracy/ECE tuning with event-grouped expanding-window validation.

Based on RiskManagement/delayed_walk_forward_logit.py. Preprocessing is fit
only on each training fold. The file runner tunes within the supplied dataset;
the optional walk_forward_regularization helper adds monthly outer evaluation. Input features must already be available at prediction time.
"""

import json
import os
from pathlib import Path
import subprocess
import sys

# Allow running this file directly from an editor or terminal.
if __package__ in (None, ''):
    sys.path.insert(0, str(next(parent / "src" for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())))

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from ufc_betting.Models.logit.training.regularized import (
    fit_regularized_probability, predict_regularized_probability, BuilderPreprocessor,
)


def chronological_folds(dates, n_splits=5, gap=0):
    """Split sorted unique event dates, then expand to positional fight indices.

    gap is measured in event dates, not fights or calendar days.
    """
    dates = pd.to_datetime(pd.Series(dates), errors='raise').dt.normalize().reset_index(drop=True)
    if dates.isna().any():
        raise ValueError('Event dates cannot be missing')
    events = np.sort(dates.unique())
    for train, valid in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(events):
        yield (np.flatnonzero(dates.isin(events[train])),
               np.flatnonzero(dates.isin(events[valid])))


def _preprocessor(X):
    return BuilderPreprocessor()


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Fight-count-weighted absolute bin gaps, matching score_predictions.

    Uses fixed equal-width probability bins, skips empty bins, and includes
    probabilities of both zero and one. No calibration is fitted to outcomes.
    """
    y = np.asarray(y_true)
    p = np.asarray(probabilities, dtype=float)
    if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError('n_bins must be a positive integer')
    if (y.ndim != 1 or p.ndim != 1 or len(y) == 0 or len(y) != len(p)
            or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any()):
        raise ValueError('ECE requires aligned binary outcomes and valid probabilities')
    bins = np.searchsorted(np.linspace(0, 1, n_bins + 1)[1:-1], p)
    return float(sum(abs(p[bins == i].mean() - y[bins == i].mean())
                     * (bins == i).sum() for i in range(n_bins)
                     if (bins == i).any()) / len(y))


def _objective_name(fold_half_life_days, metric):
    prefix = 'mean' if fold_half_life_days is None else 'time_weighted'
    return f'{prefix}_fold_{metric}'


def _cv_metrics(study):
    """Report the selected objective and all diagnostic metrics."""
    attrs = study.best_trial.user_attrs
    return dict(cv_objective=study.best_value, cv_brier=attrs['weighted_cv_brier'],
                weighted_cv_brier=attrs['weighted_cv_brier'],
                unweighted_cv_brier=attrs['unweighted_cv_brier'],
                weighted_cv_accuracy=attrs['weighted_cv_accuracy'],
                unweighted_cv_accuracy=attrs['unweighted_cv_accuracy'],
                weighted_cv_ece=attrs['weighted_cv_ece'],
                unweighted_cv_ece=attrs['unweighted_cv_ece'],
                metric=study.user_attrs['metric'], direction=study.direction.name.lower())


def fold_time_weights(validation_end_dates, fold_half_life_days=None):
    """Weights relative to the latest validation end date; None means equal."""
    if fold_half_life_days is not None:
        if (isinstance(fold_half_life_days, (bool, np.bool_))
                or not np.isfinite(fold_half_life_days) or fold_half_life_days <= 0):
            raise ValueError('fold_half_life_days must be a finite positive number or None')
    ends = pd.DatetimeIndex(pd.to_datetime(validation_end_dates))
    if len(ends) == 0 or ends.isna().any():
        raise ValueError('Validation end dates must be nonempty and valid')
    if fold_half_life_days is None:
        return np.ones(len(ends))
    age_days = (ends.max() - ends).total_seconds().to_numpy() / 86400
    return np.exp2(-age_days / fold_half_life_days)


def _inputs(X, y, dates):
    X = X.copy().reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    dates = pd.to_datetime(pd.Series(np.asarray(dates)), errors='raise').dt.normalize()
    if not len(X) or not X.shape[1] or len({len(X), len(y), len(dates)}) != 1:
        raise ValueError('Nonempty X, y, and dates must have equal lengths')
    if dates.isna().any() or X.isna().any().any() or not y.isin([0, 1]).all():
        raise ValueError('Complete features, valid dates, and binary outcomes are required')
    numeric = X.select_dtypes(include='number')
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError('Numeric features must be finite')
    return X, y, dates


def search_regularization(X, y, dates, *, model_type='logit', n_trials=50,
                          n_splits=5, gap=0, alpha_bounds=None,
                          l1_wt_bounds=(0.0, 1.0), seed=42, fold_half_life_days=None,
                          metric='brier'):
    """Optimize the selected fold metric, then refit on the supplied history.

    Returns study, model, preprocessor, and fold audit. X must be unscaled;
    X/y/dates align positionally. This CV score is a tuning score, not an
    independent test score. Use walk_forward_regularization for outer testing.
    fold_half_life_days weights validation folds by calendar age, not individual
    training observations. None preserves the equal-weight objective.
    metric="brier" minimizes Brier loss; metric="accuracy" maximizes accuracy
    at the fixed 0.5 probability threshold; metric="ece" minimizes expected
    calibration error using ten equal-width bins. Metrics are never combined.
    """
    if model_type not in ('logit', 'glm'):
        raise ValueError("model_type must be 'logit' or 'glm'")
    if n_trials < 1:
        raise ValueError('n_trials must be positive')
    if metric not in ('brier', 'accuracy', 'ece'):
        raise ValueError("metric must be 'brier', 'accuracy', or 'ece'")
    # Fail before fitting preprocessing or starting optimization.
    fold_time_weights(['2000-01-01'], fold_half_life_days)
    low, high = alpha_bounds if alpha_bounds is not None else (
        (0.2, 7.0) if model_type == 'logit' else (1e-5, 1.0))
    if not np.isfinite([low, high]).all() or not 0 < low <= high:
        raise ValueError('alpha_bounds must be finite, positive, and ordered')
    l1_low, l1_high = l1_wt_bounds
    if not 0 <= l1_low <= l1_high <= 1:
        raise ValueError('l1_wt_bounds must be ordered within [0, 1]')
    X, y, dates = _inputs(X, y, dates)
    folds, audit = [], []
    for train, valid in chronological_folds(dates, n_splits, gap):
        if y.iloc[train].nunique() != 2:
            raise ValueError('Each training fold must contain both outcome classes')
        preprocessor = _preprocessor(X.iloc[train])
        folds.append((preprocessor.fit_transform(X.iloc[train]), y.iloc[train],
                      preprocessor.transform(X.iloc[valid]), y.iloc[valid]))
        audit.append(dict(train_end=str(dates.iloc[train].max().date()),
                          validation_start=str(dates.iloc[valid].min().date()),
                          validation_end=str(dates.iloc[valid].max().date()),
                          train_rows=len(train), validation_rows=len(valid)))
    weights = fold_time_weights([fold['validation_end'] for fold in audit], fold_half_life_days)
    for fold, weight in zip(audit, weights):
        fold['weight'] = float(weight)
        fold['normalized_weight'] = float(weight / weights.sum())
    study = optuna.create_study(direction='maximize' if metric == 'accuracy' else 'minimize',
                               sampler=optuna.samplers.TPESampler(seed=seed))
    study.set_user_attr('folds', audit)
    study.set_user_attr('model_type', model_type)
    study.set_user_attr('objective', _objective_name(fold_half_life_days, metric))
    study.set_user_attr('metric', metric)
    study.set_user_attr('accuracy_threshold', 0.5)
    study.set_user_attr('ece_n_bins', 10)
    study.set_user_attr('fold_half_life_days', fold_half_life_days)

    def objective(trial):
        params = {'alpha': trial.suggest_float('alpha', low, high, log=True)}
        if model_type == 'glm':
            params['L1_wt'] = trial.suggest_float('L1_wt', l1_low, l1_high)
        scores, accuracies, calibration_errors = [], [], []
        for train_X, train_y, valid_X, valid_y in folds:
            try:
                model = fit_regularized_probability(train_X, train_y, model_type=model_type, **params)
                probabilities = np.asarray(predict_regularized_probability(model, valid_X))
                scores.append(float(brier_score_loss(valid_y, probabilities)))
                accuracies.append(float(accuracy_score(valid_y, probabilities >= 0.5)))
                calibration_errors.append(expected_calibration_error(valid_y, probabilities))
            except (ValueError, np.linalg.LinAlgError, ConvergenceWarning) as exc:
                raise optuna.TrialPruned(str(exc)) from exc
        trial.set_user_attr('fold_brier', scores)
        unweighted = float(np.mean(scores))
        weighted = float(np.average(scores, weights=weights))
        trial.set_user_attr('unweighted_cv_brier', unweighted)
        trial.set_user_attr('weighted_cv_brier', weighted)
        weighted_accuracy = float(np.average(accuracies, weights=weights))
        trial.set_user_attr('fold_accuracy', accuracies)
        trial.set_user_attr('weighted_cv_accuracy', weighted_accuracy)
        trial.set_user_attr('unweighted_cv_accuracy', float(np.mean(accuracies)))
        weighted_ece = float(np.average(calibration_errors, weights=weights))
        trial.set_user_attr('fold_ece', calibration_errors)
        trial.set_user_attr('weighted_cv_ece', weighted_ece)
        trial.set_user_attr('unweighted_cv_ece', float(np.mean(calibration_errors)))
        fold_objectives = np.asarray({'brier': scores, 'accuracy': accuracies,
                                      'ece': calibration_errors}[metric])
        trial.set_user_attr('fold_objective', fold_objectives.tolist())
        value = {'brier': weighted, 'accuracy': weighted_accuracy, 'ece': weighted_ece}[metric]
        trial.set_user_attr('cv_objective', value)
        return value

    study.optimize(objective, n_trials=n_trials)
    if not any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise ValueError('No trial completed; inspect fold sizes, features, and convergence')
    preprocessor = _preprocessor(X)
    model = fit_regularized_probability(preprocessor.fit_transform(X), y,
                                        model_type=model_type, **study.best_params)
    return dict(study=study, model=model, preprocessor=preprocessor,
                folds=pd.DataFrame(audit))


def walk_forward_regularization(builder, *, n_trials=50, n_splits=5, gap=0,
                                logit_alpha_bounds=(0.2, 7.0),
                                glm_alpha_bounds=(1e-5, 1.0),
                                l1_wt_bounds=(0.0, 1.0), seed=42, fold_half_life_days=None,
                                metric='brier'):
    """Tune both models on past events, refit, and predict each holdout month.

    Uses builder.all_processed_df, selected_feats, target_col, date_col, and
    start_date, as in RiskManagement/logit_walk_forward.py. Returns long-form
    predictions, monthly_results, summary, and studies keyed by (model, month).
    Earlier holdouts become eligible training history in subsequent months.
    """
    df = builder.all_processed_df.copy().reset_index(drop=True)
    X, y, dates = _inputs(df[builder.selected_feats], df[builder.target_col], df[builder.date_col])
    if builder.target_col in X or builder.date_col in X:
        raise ValueError('Target and date columns cannot be model features')
    start = pd.Timestamp(builder.start_date).normalize()
    months = sorted(dates.loc[dates >= start].dt.to_period('M').unique())
    if not months:
        raise ValueError('No holdout events on or after builder.start_date')
    predictions, results, studies = [], [], {}
    for month in months:
        cutoff = max(start, month.start_time)
        train = np.flatnonzero(dates < cutoff)
        test = np.flatnonzero((dates >= cutoff) & (dates < (month + 1).start_time))
        for model_type, bounds in [('logit', logit_alpha_bounds), ('glm', glm_alpha_bounds)]:
            bundle = search_regularization(
                X.iloc[train], y.iloc[train], dates.iloc[train], model_type=model_type,
                n_trials=n_trials, n_splits=n_splits, gap=gap, alpha_bounds=bounds,
                l1_wt_bounds=l1_wt_bounds, seed=seed,
                fold_half_life_days=fold_half_life_days, metric=metric)
            study = bundle['study']
            p = predict_regularized_probability(bundle['model'],
                                                bundle['preprocessor'].transform(X.iloc[test]))
            part = df.iloc[test].copy()
            part['source_index'] = test
            part['model_type'] = model_type
            part['month'] = str(month)
            part['training_cutoff'] = cutoff
            part['proba_red'] = p
            part['proba_blue'] = 1 - p
            for name, value in study.best_params.items():
                part[f'best_{name}'] = value
            predictions.append(part)
            results.append(dict(model_type=model_type, month=str(month),
                                training_cutoff=cutoff, train_rows=len(train), test_rows=len(test),
                                **_cv_metrics(study),
                                fold_half_life_days=fold_half_life_days, holdout_brier=brier_score_loss(y.iloc[test], p),
                                holdout_accuracy=accuracy_score(y.iloc[test], np.asarray(p) >= 0.5),
                                **study.best_params))
            studies[(model_type, str(month))] = study
    predictions = pd.concat(predictions, ignore_index=True)
    summary = pd.DataFrame([
        dict(model_type=name, holdout_brier=brier_score_loss(part[builder.target_col], part.proba_red),
             holdout_accuracy=accuracy_score(part[builder.target_col], part.proba_red >= 0.5),
             holdout_rows=len(part)) for name, part in predictions.groupby('model_type')])
    return dict(predictions=predictions, monthly_results=pd.DataFrame(results),
                summary=summary, studies=studies)


def run_from_csv(
    input_path, output_dir, features, *, target_col='winner', date_col='date',
    categorical_cols=('math_red', 'math_blue', 'elo_pred', 'womens_fight'),
    n_trials=50, n_splits=5, gap=0, seed=42,
    logit_alpha_bounds=(0.2, 7.0), glm_alpha_bounds=(1e-5, 1.0),
    l1_wt_bounds=(0.0, 1.0), model_types=('logit',), fold_half_life_days=None, metric='brier',
):
    """Tune selected models (Logit by default) directly on an unscaled TrainTestBuilder split CSV.

    There is no separate outer holdout. Each trial fits on earlier events and
    scores later events; the objective is either optionally time-weighted fold
    Brier/ECE (minimized) or accuracy (maximized). Selected models are
    refit on the complete supplied dataset for future inference.
    """
    output_dir = Path(output_dir)
    features = list(features)
    if not features or len(set(features)) != len(features):
        raise ValueError('Supply a nonempty list of distinct feature names')
    if target_col in features or date_col in features:
        raise ValueError('Target and date columns cannot be model features')

    # Split exports already contain the chosen rows. Do not filter or split again.
    data = input_path.copy() if isinstance(input_path, pd.DataFrame) else pd.read_csv(input_path)
    required = set(features + [target_col, date_col])
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f'Missing CSV columns: {sorted(missing)}')
    data[date_col] = pd.to_datetime(data[date_col], errors='raise').dt.normalize()
    data = data.sort_values(date_col, kind='stable').reset_index(drop=True)
    # CSV does not preserve category dtypes used by TrainTestBuilder.
    for name in set(categorical_cols) & set(features):
        data[name] = data[name].astype('category')
    X, y, dates = _inputs(data[features], data[target_col], data[date_col])
    if not model_types or not set(model_types) <= {'logit', 'glm'}:
        raise ValueError('model_types must contain logit and/or glm')
    bundles, summaries = {}, []
    for model_type, bounds in [('logit', logit_alpha_bounds), ('glm', glm_alpha_bounds)]:
        if model_type not in model_types:
            continue
        bundle = search_regularization(
            X, y, dates, model_type=model_type, n_trials=n_trials,
            n_splits=n_splits, gap=gap, seed=seed,
            alpha_bounds=bounds, l1_wt_bounds=l1_wt_bounds,
            fold_half_life_days=fold_half_life_days, metric=metric,
        )
        bundles[model_type] = bundle
        study = bundle['study']
        summaries.append(dict(model_type=model_type, **_cv_metrics(study),
                              fold_half_life_days=fold_half_life_days,
                              **study.best_params))

    output_dir.mkdir(parents=True, exist_ok=True)
    best_params = {}
    for model_type, bundle in bundles.items():
        best_params[model_type] = bundle['study'].best_params.copy()
        params_path = output_dir / f'{model_type}_best_params.json'
        params_path.write_text(
            json.dumps(best_params[model_type], indent=2) + '\n', encoding='utf-8')
        bundle['folds'].assign(
            best_trial_brier=bundle['study'].best_trial.user_attrs['fold_brier'],
            best_trial_accuracy=bundle['study'].best_trial.user_attrs['fold_accuracy'],
            best_trial_ece=bundle['study'].best_trial.user_attrs['fold_ece'],
            best_trial_objective=bundle['study'].best_trial.user_attrs['fold_objective'],
        ).to_csv(output_dir / f'{model_type}_folds.csv', index=False)
        bundle['study'].trials_dataframe().to_csv(
            output_dir / f'{model_type}_trials.csv', index=False)
    (output_dir / 'run_config.json').write_text(json.dumps(dict(
        fold_half_life_days=fold_half_life_days,
        objective=_objective_name(fold_half_life_days, metric),
        metric=metric, direction='maximize' if metric == 'accuracy' else 'minimize',
        accuracy_threshold=0.5, ece_n_bins=10,
        n_trials=n_trials, n_splits=n_splits, gap=gap, seed=seed,
        logit_alpha_bounds=logit_alpha_bounds, glm_alpha_bounds=glm_alpha_bounds,
        l1_wt_bounds=l1_wt_bounds, features=features,
    ), indent=2) + '\n', encoding='utf-8')
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / 'summary.csv', index=False)
    print(summary.to_string(index=False))
    print(f'Results saved to {output_dir.resolve()}')
    return dict(best_params=best_params, summary=summary, bundles=bundles)


def run_market_searches(input_path, output_dir, *, n_trials=100, n_splits=20,
                        gap=0, seed=42, logit_alpha_bounds=(0.2, 8.0),
                        fold_half_life_days=None, metric='brier'):
    """Search only Logit with configured features for each odds market."""
    from ufc_betting.config import config
    feature_sets = {'open': config.open_feats, 'close1': config.open_close1_feats,
                    'close2': config.open_close2_feats}
    # Check every market before starting the expensive searches.
    data = input_path.copy() if isinstance(input_path, pd.DataFrame) else pd.read_csv(input_path)
    for market, features in feature_sets.items():
        missing = set(features + ['winner', 'date']) - set(data.columns)
        if missing:
            raise ValueError(f'{market}: missing CSV columns: {sorted(missing)}')
        _inputs(data[features], data.winner, pd.to_datetime(data.date))
    results = {}
    for market, features in feature_sets.items():
        directory = Path(output_dir) / market
        print(f'Searching {market}: {len(features)} configured features', flush=True)
        results[market] = run_from_csv(input_path, directory, features,
            model_types=('logit',), n_trials=n_trials, n_splits=n_splits,
            gap=gap, seed=seed, logit_alpha_bounds=logit_alpha_bounds,
            fold_half_life_days=fold_half_life_days, metric=metric)
        results[market]['summary'].to_csv(directory/'summary.csv', index=False)
        (directory/'features.json').write_text(json.dumps(list(features), indent=2)+'\n', encoding='utf-8')
    pd.concat([r['summary'].assign(market=m) for m,r in results.items()], ignore_index=True).to_csv(
        Path(output_dir)/'summary.csv', index=False)
    return results


def run_split_market_searches(train_path, val_path, output_dir, *,
                             fold_half_life_days=None, metric='brier', **search_kwargs):
    """Six Logit searches: three odds markets for train and train+validation."""
    from ufc_betting.config import VAL_START_DATE, TEST_START_DATE
    search_kwargs['fold_half_life_days'] = fold_half_life_days
    search_kwargs['metric'] = metric
    train, val = pd.read_csv(train_path), pd.read_csv(val_path)
    keys = ['date', 'fighter_red', 'fighter_blue']
    for label, frame in [('train', train), ('val', val)]:
        frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.normalize()
        if frame.date.isna().any() or frame.duplicated(keys).any():
            raise ValueError(f'{label}: missing dates or duplicate fights')
        if not frame.winner.isin([0, 1, 2, 3]).all():
            raise ValueError(f'{label}: invalid or missing outcomes')
    if not (train.date < pd.Timestamp(VAL_START_DATE)).all():
        raise ValueError('Training CSV crosses the validation boundary')
    if not (val.date.ge(pd.Timestamp(VAL_START_DATE)) & val.date.lt(pd.Timestamp(TEST_START_DATE))).all():
        raise ValueError('Validation CSV crosses the validation/test boundaries')
    # Draws and no-contests are not binary classification targets.
    excluded = {'train': int((~train.winner.isin([0, 1])).sum()),
                'val': int((~val.winner.isin([0, 1])).sum())}
    train = train.loc[train.winner.isin([0, 1])].copy()
    val = val.loc[val.winner.isin([0, 1])].copy()
    datasets = {'train': train, 'trainval': pd.concat([train, val], ignore_index=True)}
    results = {}
    for fit_mode, data in datasets.items():
        directory = Path(output_dir)/fit_mode
        results[fit_mode] = run_market_searches(data, directory, **search_kwargs)
        metadata = dict(fit_mode=fit_mode, train_path=str(Path(train_path).resolve()),
            val_path=str(Path(val_path).resolve()) if fit_mode=='trainval' else None,
            rows=len(data), first_date=str(data.date.min()), last_date=str(data.date.max()),
            excluded_nonbinary=excluded if fit_mode=='trainval' else {'train': excluded['train']},
            search_settings=search_kwargs, test_used=False)
        (directory/'dataset.json').write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    return results


def run_search_and_train(train_path, val_path, output_dir, **search_kwargs):
    """Complete all six searches, then train LR models and refresh reports.

    The training runner reads this run's saved alphas. Search or training
    failures propagate to the caller; a failed search never starts training.
    """
    results = run_split_market_searches(train_path, val_path, output_dir, **search_kwargs)
    project_root = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
    environment = os.environ.copy()
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (
        str(project_root / 'src'), environment.get('PYTHONPATH'),
    )))
    print('All regularization searches completed. Training LR models and refreshing reports...',
          flush=True)
    subprocess.run(
        [sys.executable, str(project_root / 'src/ufc_betting/Models/LogisticRegression/train_lr_models.py'),
         '--regularization-dir', str(Path(output_dir).resolve())],
        cwd=project_root, env=environment, check=True,
    )
    print('LR model training and reports completed.', flush=True)
    return results


if __name__ == '__main__':
    from ufc_betting.config import settings
    splits_dir = settings.data_dir / 'train_val_test/splits'
    output_dir = settings.data_dir / 'search_results/regularization'
    results = run_search_and_train(
        train_path=splits_dir/'train.csv', val_path=splits_dir/'val.csv',
        output_dir=output_dir,
        n_trials=200, n_splits=60, gap=0, seed=42,
        logit_alpha_bounds=(0.2, 35.0),
        fold_half_life_days=730,  # Calendar days; None disables fold time decay.
        metric="ece",  # "ece" or "brier" minimizes loss; "accuracy" maximizes accuracy.
    )
