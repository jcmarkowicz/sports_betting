"""Nested chronological genetic search. No production artifacts are modified."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import logging
import pickle
import shutil
import time
from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning, PerfectSeparationError
from ufc_betting.Models.datasets.odds_input import replace_opening_odds

from ufc_betting.Models.logit.training.regularized import (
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
    max_optional_features: int = 50
    kelly_fraction: float = 0.75
    drawdown_penalty: float = 0.5
    instability_penalty: float = 0.25
    min_bets_per_fold: int = 10
    island_count: int = 4
    evaluation_market: str = 'open'

    def __post_init__(self):
        if self.evaluation_market not in ('open', 'close1', 'close2'):
            raise ValueError('evaluation_market must be open, close1, or close2')
        start = pd.Timestamp(self.inner_validation_start_date)
        if pd.isna(start) or start.tz is not None or start != start.normalize():
            raise ValueError('inner_validation_start_date must be a valid timezone-free date')
        for name in ('population_size', 'max_generations', 'patience', 'elite_count',
                     'inner_months', 'min_train_events', 'max_optional_features', 'min_bets_per_fold', 'island_count'):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError('elite_count must be smaller than population_size')
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError('mutation_rate must be between zero and one')
        if not 0 < self.kelly_fraction <= 1:
            raise ValueError('kelly_fraction must be in (0, 1]')
        if self.drawdown_penalty < 0 or self.instability_penalty < 0:
            raise ValueError('Risk penalties must be nonnegative')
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


def evaluation_feature_columns(features, market):
    """Raw columns needed to evaluate opening-model features at selected odds."""
    if market not in ('open', 'close1', 'close2'):
        raise ValueError('Unknown evaluation market')
    return [name.replace('open', market) for name in features]


def evaluation_odds_columns(cfg, offered_odds_cols=None):
    expected = tuple(f'dec_{cfg.evaluation_market}_{side}' for side in ('red', 'blue'))
    if offered_odds_cols is None:
        return expected
    columns = tuple(offered_odds_cols)
    if len(columns) != 2:
        raise ValueError('Supply red and blue offered odds columns')
    if cfg.evaluation_market != 'open' and columns != expected:
        raise ValueError('Offered odds columns must match evaluation_market')
    return columns


def fit_bundle(frame, candidate, mandatory, target_col, *, evaluation_market='open'):
    features = list(mandatory) + list(candidate.features)
    if evaluation_market != 'open' and any('close1' in name or 'close2' in name for name in features):
        raise ValueError('Closing evaluation requires opening-model training features')
    preprocessing = BuilderPreprocessor()
    design = preprocessing.fit_transform(frame[features])
    alpha = candidate.penalty * len(frame)
    model = fit_regularized_probability(design, frame[target_col], alpha=alpha)
    return dict(features=features, preprocessing=preprocessing, model=model,
                alpha=alpha, normalized_penalty=candidate.penalty,
                encoded_features=list(design.columns), evaluation_market=evaluation_market,
                model_market='open')


def predict_bundle(bundle, frame):
    features = bundle['features']
    market = bundle.get('evaluation_market', 'open')
    if market == 'open':
        inputs = frame[features]
    else:
        columns = list(dict.fromkeys(features + evaluation_feature_columns(features, market)))
        inputs = replace_opening_odds(frame[columns], market, features=features)[features]
    design = bundle['preprocessing'].transform(inputs)
    return predict_regularized_probability(bundle['model'], design)


def score_candidate(candidate, folds, mandatory, target_col='winner',
                    offered_odds_cols=None, cfg=SearchConfig()):
    offered_odds_cols = evaluation_odds_columns(cfg, offered_odds_cols)
    fold_scores, fold_drawdowns, losses = [], [], []
    try:
        for train, valid in folds:
            bundle = fit_bundle(train, candidate, mandatory, target_col,
                                evaluation_market=cfg.evaluation_market)
            p = predict_bundle(bundle, valid)
            losses.append(binary_log_loss(valid[target_col], p))
            odds = valid[list(offered_odds_cols)].to_numpy(float)
            y = valid[target_col].to_numpy(int)
            # winner/pred_winner use 1=red and 0=blue; odds are red, blue.
            side = np.where(p >= 0.5, 1, 0)
            chosen_p = np.where(side == 1, p, 1 - p)
            chosen_odds = np.where(side == 1, odds[:, 0], odds[:, 1])
            edge = chosen_p * chosen_odds - 1
            fraction = np.where(edge > 0, cfg.kelly_fraction * edge / (chosen_odds - 1), 0.0)
            if int(np.count_nonzero(fraction > 0)) < cfg.min_bets_per_fold:
                raise ValueError('too few bets in validation fold')
            single_profit = fraction * np.where(side == y, chosen_odds - 1, -1.0)

            # Add one two-leg parlay per event using the two highest positive-EV
            # fights. All stakes share one event-level bankroll exposure cap.
            valid_dates = pd.to_datetime(valid['date']).dt.normalize().to_numpy()
            event_returns = []
            for event_date in np.unique(valid_dates):
                ids = np.flatnonzero(valid_dates == event_date)
                ranked = ids[np.argsort(edge[ids])[::-1]]
                legs = ranked[:2]
                parlay_fraction = parlay_profit = 0.0
                if len(legs) == 2 and edge[legs].min() > 0:
                    parlay_probability = float(np.prod(chosen_p[legs]))
                    parlay_odds = float(np.prod(chosen_odds[legs]))
                    parlay_edge = parlay_probability * parlay_odds - 1
                    parlay_fraction = (cfg.kelly_fraction * parlay_edge / (parlay_odds - 1)
                                       if parlay_edge > 0 else 0.0)
                    parlay_unit = (parlay_odds - 1 if np.all(side[legs] == y[legs]) else -1.0)
                    parlay_profit = parlay_fraction * parlay_unit
                raw_single = float(fraction[ids].sum())
                exposure = raw_single + parlay_fraction
                multiplier = min(1.0, 1.0 / exposure) if exposure > 0 else 1.0
                event_returns.append(multiplier * (float(single_profit[ids].sum()) + parlay_profit))
            event_returns = np.asarray(event_returns)
            wealth = np.cumprod(1 + event_returns)
            if not np.isfinite(wealth).all() or (wealth <= 0).any():
                raise ValueError('bankroll ruin')
            fold_scores.append(float(np.mean(np.log1p(event_returns))))
            peaks = np.maximum(1.0, np.maximum.accumulate(wealth))
            fold_drawdowns.append(float(np.max(1 - wealth / peaks)))
        fitness = (np.median(fold_scores) - cfg.drawdown_penalty * np.median(fold_drawdowns)
                   - cfg.instability_penalty * np.std(fold_scores))
        return dict(fitness=float(fitness), fold_losses=losses, fold_scores=fold_scores,
                    fold_drawdowns=fold_drawdowns, error=None)
    except (ValueError, np.linalg.LinAlgError, RuntimeError,
            ConvergenceWarning, PerfectSeparationError) as exc:
        return dict(fitness=-float('inf'), fold_losses=losses,
                    fold_scores=fold_scores, fold_drawdowns=fold_drawdowns,
                    error=f'{type(exc).__name__}: {exc}')


def genetic_search(history, cutoff, optional, mandatory, cfg=SearchConfig(),
                   date_col='date', target_col='winner', seed=None, inner_start=None,
                   offered_odds_cols=None, folds=None,
                   initial_population=None):
    """Search history only. Returns winner, cache, logs, and fold audit."""
    cutoff = pd.Timestamp(cutoff)
    offered_odds_cols = evaluation_odds_columns(cfg, offered_odds_cols)
    if not (history[date_col] < cutoff).all():
        raise ValueError('Search history must strictly precede the outer cutoff')
    folds = (build_inner_folds(history, cutoff, cfg, date_col, target_col, inner_start)
             if folds is None else folds)
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    optional, mandatory = tuple(optional), tuple(mandatory)
    if not mandatory or set(optional) & set(mandatory):
        raise ValueError('Mandatory features required; optional features must be disjoint')
    if cfg.max_optional_features < 1:
        raise ValueError('max_optional_features must be positive')

    def random_penalty():
        if cfg.penalty_min == cfg.penalty_max:
            return cfg.penalty_min
        return float(np.exp(rng.uniform(np.log(cfg.penalty_min), np.log(cfg.penalty_max))))

    def random_candidate():
        # Sample the subset size first. With hundreds of candidates, drawing
        # each feature at p=.5 then truncating would make almost every member
        # a max-size subset and would barely explore small feature sets.
        size = int(rng.integers(1, min(cfg.max_optional_features, len(optional)) + 1))
        selected = list(rng.choice(optional, size, replace=False))
        return Candidate(tuple(selected), random_penalty())

    midpoint = float(np.sqrt(cfg.penalty_min * cfg.penalty_max))
    if initial_population is None:
        population = [Candidate((), midpoint)]
        # Seed a range of subset sizes so the search compares sparse and dense
        # models from the first generation.
        seed_sizes = [1, 2, 5, 10, 20, 30, 40, cfg.max_optional_features]
        for size in seed_sizes:
            size = min(size, len(optional), cfg.max_optional_features)
            if size:
                population.append(Candidate(tuple(optional[:size]), midpoint))
        population = list(dict.fromkeys(population))[:cfg.population_size]
    else:
        population = list(dict.fromkeys(initial_population))[:cfg.population_size]
        if not population:
            population = [Candidate((), midpoint)]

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
    started = time.perf_counter()
    for generation in range(1, cfg.max_generations + 1):
        for candidate_index, candidate in enumerate(population, start=1):
            if candidate not in cache:
                if len(candidate.features) > cfg.max_optional_features:
                    cache[candidate] = dict(fitness=-float('inf'), fold_losses=[],
                                            fold_scores=[], fold_drawdowns=[], error='feature limit')
                else:
                    cache[candidate] = score_candidate(candidate, folds, mandatory, target_col,
                                                       offered_odds_cols, cfg)
            if candidate_index == 1 or candidate_index == len(population) or candidate_index % 5 == 0:
                print(f'[genetic] cutoff={cutoff.date()} generation={generation} '
                      f'candidate={candidate_index}/{len(population)}', flush=True)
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
        print(
            f'[genetic] cutoff={cutoff.date()} generation={generation}/'
            f'{cfg.max_generations} candidates={len(cache)} '
            f'best_fitness={best_score:.8f} optional_features={len(best.features)} '
            f'stale={stale} elapsed={time.perf_counter() - started:.1f}s',
            flush=True,
        )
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
            if len(selected) > cfg.max_optional_features:
                selected = list(rng.choice(selected, cfg.max_optional_features, replace=False))
            penalty = a.penalty if rng.random() < 0.5 else b.penalty
            if rng.random() < cfg.mutation_rate:
                penalty = float(np.clip(penalty * np.exp(rng.normal(0, .75)),
                                        cfg.penalty_min, cfg.penalty_max))
            return Candidate(tuple(selected), penalty)

        population = valid[:cfg.elite_count]
        # Keep exploration alive: reserve roughly 20% of every generation for
        # fresh subsets, otherwise singleton winners can monopolize all parents.
        random_slots = max(1, cfg.population_size // 5)
        fill_unique(population, child)
        while len(population) > cfg.population_size - random_slots:
            population.pop()
        fill_unique(population, random_candidate)
        fill_unique(population, child)
        # Small finite spaces may have fewer candidates than population_size.

    audit = [dict(fold=i, train_start=str(tr[date_col].min()),
                  train_end=str(tr[date_col].max()), validation_start=str(va[date_col].min()),
                  validation_end=str(va[date_col].max()), train_rows=len(tr),
                  validation_rows=len(va),
                  validation_window_start=str(va[date_col].min()),
                  validation_window_end_exclusive=str(va[date_col].max()))
             for i, (tr, va) in enumerate(folds)]
    return dict(winner=best, fitness=best_score, cache=cache, generations=logs,
                population=population,
                folds=audit, stop_reason=stop_reason)


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf-8')


def run_workflow(data, optional_features, mandatory_features, outer_periods, output_dir,
                 cfg=SearchConfig(), date_col='date', target_col='winner',
                 market_probability_col=None, categorical_cols=(), offered_odds_cols=None,
                 outer_anchor_date=None):
    """Evaluate settled binary outcomes on a fixed complete-case feature cohort.

    Reusing an output directory replaces it. offered_odds_cols is ordered red,
    blue and sets execution prices. Closing availability filters validation only;
    every fold's fitting history uses complete opening-model inputs.
    """
    optional, mandatory = tuple(optional_features), tuple(mandatory_features)
    features = mandatory + optional
    offered_odds_cols = evaluation_odds_columns(cfg, offered_odds_cols)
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
    frame = data.copy()
    frame['_source_row'] = np.arange(len(frame))
    frame[date_col] = pd.to_datetime(frame[date_col], errors='raise').dt.normalize()
    if frame[date_col].isna().any():
        raise ValueError('Missing event dates')
    frame[target_col] = pd.to_numeric(frame[target_col], errors='raise')
    training_odds = (('dec_open_red', 'dec_open_blue')
                     if cfg.evaluation_market != 'open' else offered_odds_cols)
    training_required = list(features) + list(training_odds)
    evaluation_required = evaluation_feature_columns(features, cfg.evaluation_market) + list(offered_odds_cols)
    if market_probability_col:
        evaluation_required.append(market_probability_col)
    missing = sorted(set(training_required + evaluation_required) - set(frame.columns))
    if missing:
        raise ValueError(f'Missing input columns: {missing}')
    binary = frame.loc[frame[target_col].isin([0, 1])].copy()
    frame = binary.dropna(subset=training_required).copy()
    for col in categorical_cols:
        if col in features:
            frame[col] = frame[col].astype('category')
    numeric = frame[list(features)].select_dtypes(include='number')
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError('Nonfinite feature values')
    evaluation_frame = frame.dropna(subset=evaluation_required).copy()
    if market_probability_col:
        q = evaluation_frame[market_probability_col].to_numpy(dtype=float)
        if not np.isfinite(q).all() or ((q <= 0) | (q >= 1)).any():
            raise ValueError('Market probabilities must be strictly between zero and one')
    for cohort, columns in ((frame, training_odds), (evaluation_frame, offered_odds_cols)):
        odds = cohort[list(columns)].to_numpy(dtype=float)
        if not np.isfinite(odds).all() or (odds <= 1).any():
            raise ValueError('Decimal offered odds must exceed one')
    frame = frame.sort_values([date_col, '_source_row']).reset_index(drop=True)
    evaluation_frame = frame.dropna(subset=evaluation_required).copy()
    root = Path(output_dir)
    if root.exists():
        if not root.is_dir():
            raise ValueError(f'Output path exists and is not a directory: {root}')
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=False)
    _json(root / 'run_config.json', dict(config=asdict(cfg), optional_features=optional,
          mandatory_features=mandatory, periods=periods, date_col=date_col,
          target_col=target_col, market_probability_col=market_probability_col,
          categorical_cols=list(categorical_cols), offered_odds_cols=offered_odds_cols,
          input_rows=len(data), binary_rows=len(binary), complete_rows=len(frame),
          evaluation_rows=len(evaluation_frame), training_odds_cols=training_odds,
          fitness='risk_adjusted_median_log_growth', status='running', outer_anchor_date=anchor,
          fitness_version='event_compounded_v2', model_market='open',
          evaluation_market=cfg.evaluation_market,
          walk_forward_periods=periods))
    all_predictions, selections = [], []
    evolving_population = None
    for i, (start, end) in enumerate(periods):
        history = frame.loc[frame[date_col] < start]
        evaluation = evaluation_frame.loc[(evaluation_frame[date_col] >= start) & (evaluation_frame[date_col] < end)]
        if evaluation.empty:
            raise ValueError(f'Empty outer period: {start}..{end}')
        print(f'[genetic] outer period {i + 1}/{len(periods)}: '
              f'{start.date()} to {end.date()} | history={len(history)} '
              f'evaluation={len(evaluation)}', flush=True)
        prior_folds = []
        for fold_start, fold_end in periods[:i]:
            fold_train = frame.loc[frame[date_col] < fold_start]
            fold_valid = evaluation_frame.loc[(evaluation_frame[date_col] >= fold_start) & (evaluation_frame[date_col] < fold_end)]
            if not fold_train.empty and not fold_valid.empty:
                prior_folds.append((fold_train, fold_valid))
        # Every walk-forward period participates in feature selection. The
        # candidate is trained only on rows before each fold's validation block.
        search_folds = prior_folds + [(history, evaluation)]
        island_results = []
        for island in range(cfg.island_count):
            island_results.append(genetic_search(
                history, start, optional, mandatory, cfg,
                date_col, target_col, cfg.seed + i * cfg.island_count + island,
                offered_odds_cols=offered_odds_cols,
                folds=search_folds,
                initial_population=evolving_population if island == 0 else None))
        result = max(island_results, key=lambda r: r['fitness'])
        # Carry only the elite candidates into the next period; regenerate the
        # rest so one period's local optimum cannot dominate future periods.
        evolving_population = result['population'][:cfg.elite_count]
        winner = result['winner']
        bundle = fit_bundle(history, winner, mandatory, target_col,
                            evaluation_market=cfg.evaluation_market)
        directory = root / f'{i:03d}_{start.date()}'
        directory.mkdir()
        with (directory / 'model.pkl').open('wb') as stream:
            pickle.dump(bundle, stream)
        _json(directory / 'winner.json', dict(features=bundle['features'],
              normalized_penalty=winner.penalty, alpha=bundle['alpha'],
              fitness=result['fitness'], stop_reason=result['stop_reason'],
              model_market='open', evaluation_market=cfg.evaluation_market,
              train_rows=len(history), cutoff=start, period_end=end, seed=cfg.seed + i))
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
        prediction['model_market'] = 'open'
        prediction['evaluation_market'] = cfg.evaluation_market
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
