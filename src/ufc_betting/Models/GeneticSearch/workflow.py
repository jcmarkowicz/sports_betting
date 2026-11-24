"""Nested chronological genetic search. No production artifacts are modified."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import logging
import pickle
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationError

from ufc_betting.Models.LogisticRegression.regularized import (
    BuilderPreprocessor, fit_regularized_probability, predict_regularized_probability,
)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchConfig:
    population_size: int = 50
    max_generations: int = 100
    patience: int = 15
    minimum_improvement: float = 0.0001
    elite_count: int = 2
    mutation_rate: float = 0.15
    penalty_min: float = 0.0001
    penalty_max: float = 0.02
    inner_validation_start_date: str = '2022-05-11'
    inner_months: int = 3
    min_train_events: int = 30
    seed: int = 42

    def __post_init__(self):
        start = pd.Timestamp(self.inner_validation_start_date)
        if pd.isna(start) or start.tz is not None or start != start.normalize():
            raise ValueError('inner_validation_start_date must be a valid timezone-free date')
        for name in ('population_size', 'max_generations', 'patience', 'elite_count',
                     'inner_months', 'min_train_events'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError('elite_count must be smaller than population_size')
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError('mutation_rate must be between zero and one')
        if not np.isfinite(self.minimum_improvement) or self.minimum_improvement <= 0:
            raise ValueError('minimum_improvement must be finite and positive')
        if not 0 < self.penalty_min <= self.penalty_max < float('inf'):
            raise ValueError('penalty bounds must be finite and positive')


@dataclass(frozen=True)
class Candidate:
    features: tuple
    penalty: float


def binary_log_loss(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if not len(y) or y.shape != p.shape or not np.isin(y, [0, 1]).all():
        raise ValueError('Log loss requires matching, nonempty binary outcomes')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid probabilities')
    p = np.clip(p, np.finfo(float).eps, 1 - np.finfo(float).eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def calendar_periods(start, end, months=3):
    """Return half-open calendar periods; include a shorter final period."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(start) or pd.isna(end) or start >= end or months < 1:
        raise ValueError('Invalid period boundaries or months')
    result = []
    while start < end:
        stop = min(start + pd.DateOffset(months=months), end)
        result.append((start, stop))
        start = stop
    return result


def shifted_inner_start(initial_start, initial_outer_start, outer_start):
    """Shift the initial inner boundary by the outer calendar displacement."""
    initial_start, anchor, current = map(pd.Timestamp,
                                       (initial_start, initial_outer_start, outer_start))
    if initial_start >= anchor or current < anchor:
        raise ValueError('Inner start must precede outer anchor; outer periods cannot precede anchor')
    delta = relativedelta(current.to_pydatetime(), anchor.to_pydatetime())
    return pd.Timestamp(initial_start.to_pydatetime() + delta)


def build_inner_folds(history, cutoff, cfg, date_col='date', target_col='winner',
                      validation_start=None):
    """Fixed calendar blocks within the explicitly bounded inner window."""
    cutoff = pd.Timestamp(cutoff)
    if not (history[date_col] < cutoff).all():
        raise ValueError('Inner history must strictly precede cutoff')
    first_validation = pd.Timestamp(validation_start if validation_start is not None
                                    else cfg.inner_validation_start_date)
    if pd.isna(first_validation) or first_validation >= cutoff:
        raise ValueError('Inner validation start must precede the outer cutoff')
    initial_train = history.loc[history[date_col] < first_validation]
    if initial_train[date_col].nunique() < cfg.min_train_events:
        raise ValueError('Insufficient training events before the configured inner validation start')
    if initial_train[target_col].nunique() != 2:
        raise ValueError('Initial training history requires both outcome classes')
    folds = []
    for start, end in calendar_periods(first_validation, cutoff, cfg.inner_months):
        train = history.loc[history[date_col] < start]
        valid = history.loc[(history[date_col] >= start) & (history[date_col] < end)]
        if valid.empty:
            continue
        valid = valid.copy()
        valid.attrs['validation_start'] = str(start)
        valid.attrs['validation_end_exclusive'] = str(end)
        folds.append((train, valid))
    if not folds:
        raise ValueError('No eligible fights in the configured inner validation window')
    return folds


def fit_bundle(frame, candidate, mandatory, target_col):
    features = list(mandatory) + list(candidate.features)
    preprocessing = BuilderPreprocessor()
    design = preprocessing.fit_transform(frame[features])
    alpha = candidate.penalty * len(frame)
    model = fit_regularized_probability(design, frame[target_col], alpha=alpha)
    return dict(features=features, preprocessing=preprocessing, model=model,
                alpha=alpha, normalized_penalty=candidate.penalty,
                encoded_features=list(design.columns))


def predict_bundle(bundle, frame):
    design = bundle['preprocessing'].transform(frame[bundle['features']])
    return predict_regularized_probability(bundle['model'], design)


def score_candidate(candidate, folds, mandatory, target_col='winner'):
    outcomes, probabilities, losses = [], [], []
    try:
        for train, valid in folds:
            bundle = fit_bundle(train, candidate, mandatory, target_col)
            p = predict_bundle(bundle, valid)
            losses.append(binary_log_loss(valid[target_col], p))
            outcomes.extend(valid[target_col])
            probabilities.extend(p)
        return dict(fitness=-binary_log_loss(outcomes, probabilities),
                    fold_losses=losses, error=None)
    except (ValueError, np.linalg.LinAlgError, RuntimeError,
            ConvergenceWarning, PerfectSeparationError) as exc:
        return dict(fitness=-float('inf'), fold_losses=losses,
                    error=f'{type(exc).__name__}: {exc}')


def genetic_search(history, cutoff, optional, mandatory, cfg=SearchConfig(),
                   date_col='date', target_col='winner', seed=None, inner_start=None):
    """Search history only. Returns winner, cache, logs, and fold audit."""
    cutoff = pd.Timestamp(cutoff)
    if not (history[date_col] < cutoff).all():
        raise ValueError('Search history must strictly precede the outer cutoff')
    folds = build_inner_folds(history, cutoff, cfg, date_col, target_col, inner_start)
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    optional, mandatory = tuple(optional), tuple(mandatory)
    if not mandatory or set(optional) & set(mandatory):
        raise ValueError('Mandatory features required; optional features must be disjoint')

    def random_penalty():
        if cfg.penalty_min == cfg.penalty_max:
            return cfg.penalty_min
        return float(np.exp(rng.uniform(np.log(cfg.penalty_min), np.log(cfg.penalty_max))))

    def random_candidate():
        return Candidate(tuple(f for f in optional if rng.random() < 0.5), random_penalty())

    midpoint = float(np.sqrt(cfg.penalty_min * cfg.penalty_max))
    population = list(dict.fromkeys([Candidate((), midpoint), Candidate(optional, midpoint)]))

    def fill_unique(items, factory):
        seen = set(items)
        for _ in range(cfg.population_size * 100):
            if len(items) >= cfg.population_size:
                break
            candidate = factory()
            if candidate not in seen:
                items.append(candidate)
                seen.add(candidate)
        return items

    fill_unique(population, random_candidate)
    cache, logs = {}, []
    best, best_score, reference, stale = None, -float('inf'), None, 0
    stop_reason = 'max_generations'
    for generation in range(1, cfg.max_generations + 1):
        for candidate in population:
            if candidate not in cache:
                cache[candidate] = score_candidate(candidate, folds, mandatory, target_col)
        ranked = sorted(population, key=lambda c: cache[c]['fitness'], reverse=True)
        valid = [c for c in ranked if np.isfinite(cache[c]['fitness'])]
        if not valid:
            errors = sorted({cache[c]['error'] for c in ranked})
            raise RuntimeError(f'All candidates failed: {errors}')
        if cache[valid[0]]['fitness'] > best_score:
            best, best_score = valid[0], cache[valid[0]]['fitness']
        if reference is None or best_score >= reference + cfg.minimum_improvement:
            reference, stale = best_score, 0
        else:
            stale += 1
        logs.append(dict(generation=generation, best_fitness=best_score,
                         best_features=list(best.features), best_penalty=best.penalty,
                         stale_generations=stale, evaluated_candidates=len(cache)))
        LOG.info('cutoff=%s generation=%d log_loss=%.6f stale=%d candidates=%d',
                 cutoff.date(), generation, -best_score, stale, len(cache))
        if stale >= cfg.patience:
            stop_reason = 'patience'
            break
        if generation == cfg.max_generations:
            break

        def parent():
            contestants = [valid[i] for i in rng.integers(0, len(valid), size=3)]
            return max(contestants, key=lambda c: cache[c]['fitness'])

        def child():
            a, b = parent(), parent()
            selected = []
            for feature in optional:
                included = feature in (a.features if rng.random() < 0.5 else b.features)
                if rng.random() < cfg.mutation_rate:
                    included = not included
                if included:
                    selected.append(feature)
            penalty = a.penalty if rng.random() < 0.5 else b.penalty
            if rng.random() < cfg.mutation_rate:
                penalty = float(np.clip(penalty * np.exp(rng.normal(0, .75)),
                                        cfg.penalty_min, cfg.penalty_max))
            return Candidate(tuple(selected), penalty)

        population = valid[:cfg.elite_count]
        fill_unique(population, child)
        fill_unique(population, random_candidate)
        # Small finite spaces may have fewer candidates than population_size.

    audit = [dict(fold=i, train_start=str(tr[date_col].min()),
                  train_end=str(tr[date_col].max()), validation_start=str(va[date_col].min()),
                  validation_end=str(va[date_col].max()), train_rows=len(tr),
                  validation_rows=len(va),
                  validation_window_start=va.attrs['validation_start'],
                  validation_window_end_exclusive=va.attrs['validation_end_exclusive'])
             for i, (tr, va) in enumerate(folds)]
    return dict(winner=best, fitness=best_score, cache=cache, generations=logs,
                folds=audit, stop_reason=stop_reason)


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf-8')


def run_workflow(data, optional_features, mandatory_features, outer_periods, output_dir,
                 cfg=SearchConfig(), date_col='date', target_col='winner',
                 market_probability_col=None, categorical_cols=(), offered_odds_cols=None,
                 outer_anchor_date=None):
    """Evaluate settled binary outcomes on a fixed complete-case feature cohort.

    Output directory must not exist. offered_odds_cols is (red_decimal, blue_decimal)
    and enables a fixed quarter-Kelly singles diagnostic, capped at 1% per bet
    and 5% per event date. Diagnostics never affect selection.
    """
    optional, mandatory = tuple(optional_features), tuple(mandatory_features)
    features = mandatory + optional
    if not mandatory or len(set(features)) != len(features):
        raise ValueError('Features must be unique with at least one mandatory feature')
    if target_col in features or date_col in features:
        raise ValueError('Date and outcome cannot be model features')
    periods = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in outer_periods]
    if not periods or any(pd.isna(a) or pd.isna(b) or a >= b for a, b in periods):
        raise ValueError('Provide valid outer periods')
    if any(periods[i][0] < periods[i-1][1] for i in range(1, len(periods))):
        raise ValueError('Outer periods must be ordered and non-overlapping')
    anchor = pd.Timestamp(outer_anchor_date) if outer_anchor_date is not None else periods[0][0]
    inner_starts = [shifted_inner_start(cfg.inner_validation_start_date, anchor, start)
                    for start, _ in periods]
    frame = data.copy()
    frame['_source_row'] = np.arange(len(frame))
    frame[date_col] = pd.to_datetime(frame[date_col], errors='raise').dt.normalize()
    if frame[date_col].isna().any():
        raise ValueError('Missing event dates')
    frame[target_col] = pd.to_numeric(frame[target_col], errors='raise')
    required = list(features)
    if market_probability_col:
        required.append(market_probability_col)
    if offered_odds_cols:
        required.extend(offered_odds_cols)
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f'Missing input columns: {missing}')
    binary = frame.loc[frame[target_col].isin([0, 1])].copy()
    frame = binary.dropna(subset=required).copy()
    for col in categorical_cols:
        if col in features:
            frame[col] = frame[col].astype('category')
    numeric = frame[list(features)].select_dtypes(include='number')
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite feature values')
    if market_probability_col:
        q = frame[market_probability_col].to_numpy(dtype=float)
        if not np.isfinite(q).all() or ((q <= 0) | (q >= 1)).any():
            raise ValueError('Market probabilities must be strictly between zero and one')
    if offered_odds_cols:
        odds = frame[list(offered_odds_cols)].to_numpy(dtype=float)
        if not np.isfinite(odds).all() or (odds <= 1).any():
            raise ValueError('Decimal offered odds must exceed one')
    frame = frame.sort_values([date_col, '_source_row']).reset_index(drop=True)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    _json(root / 'run_config.json', dict(config=asdict(cfg), optional_features=optional,
          mandatory_features=mandatory, periods=periods, date_col=date_col,
          target_col=target_col, market_probability_col=market_probability_col,
          categorical_cols=list(categorical_cols), offered_odds_cols=offered_odds_cols,
          input_rows=len(data), binary_rows=len(binary), complete_rows=len(frame),
          fitness='negative_pooled_log_loss', status='running', outer_anchor_date=anchor,
          inner_validation_starts=inner_starts))
    all_predictions, selections = [], []
    for i, (start, end) in enumerate(periods):
        history = frame.loc[frame[date_col] < start]
        evaluation = frame.loc[(frame[date_col] >= start) & (frame[date_col] < end)]
        if evaluation.empty:
            raise ValueError(f'Empty outer period: {start}..{end}')
        result = genetic_search(history, start, optional, mandatory, cfg,
                                date_col, target_col, cfg.seed + i, inner_start=inner_starts[i])
        winner = result['winner']
        bundle = fit_bundle(history, winner, mandatory, target_col)
        directory = root / f'{i:03d}_{start.date()}'
        directory.mkdir()
        with (directory / 'model.pkl').open('wb') as stream:
            pickle.dump(bundle, stream)
        _json(directory / 'winner.json', dict(features=bundle['features'],
              normalized_penalty=winner.penalty, alpha=bundle['alpha'],
              fitness=result['fitness'], stop_reason=result['stop_reason'],
              train_rows=len(history), cutoff=start, seed=cfg.seed + i,
              inner_validation_start=inner_starts[i], inner_validation_end_exclusive=start))
        pd.DataFrame(result['folds']).to_csv(directory / 'folds.csv', index=False)
        _json(directory / 'generations.json', result['generations'])
        _json(directory / 'candidates.json', [dict(features=c.features, penalty=c.penalty,
              fitness=s['fitness'] if np.isfinite(s['fitness']) else None,
              fold_losses=s['fold_losses'], error=s['error']) for c, s in result['cache'].items()])
        coefficients = dict(zip(['const'] + bundle['encoded_features'], bundle['model'].params))
        _json(directory / 'coefficients.json', coefficients)
        selections.append(dict(period=i, features=bundle['features'], coefficients=coefficients))
        prediction = evaluation.copy()
        prediction['proba_red'] = predict_bundle(bundle, evaluation)
        prediction['outer_period'] = i
        prediction.to_csv(directory / 'predictions.csv', index=False)
        all_predictions.append(prediction)
    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(root / 'predictions.csv', index=False)
    from .reports import write_reports
    write_reports(predictions, selections, features, root, date_col, target_col,
                  market_probability_col, offered_odds_cols)
    _json(root / 'completion.json', dict(status='complete', periods=len(periods),
          predictions=len(predictions), pooled_log_loss=binary_log_loss(
              predictions[target_col], predictions.proba_red)))
    return predictions
