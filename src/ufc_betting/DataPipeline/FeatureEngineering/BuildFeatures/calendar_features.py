"""Past-date-only calendar-decayed posterior rates and opponent adjustments.

Counts and exposures are decayed together. Priors pool *observed* counts and
exposures from earlier dates, by division with global fallback. A complete date
is predicted before any of its results enter fighter or population histories.
"""
from collections import defaultdict
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd

from .chronology import chronological_fights
from .rate_config import DEFAULT_RATE_CONFIG


@dataclass(frozen=True)
class RateSpec:
    name: str
    numerator: str
    denominator: str
    strength: float
    bounded: bool = False


BASE_COUNTS = ('kd', 'sig_str_landed', 'sig_str_absorbed', 'sig_str_attempted',
               'leg_str', 'head_str', 'body_str', 'clinch_str', 'ground_str',
               'distance_str', 'total_strikes_landed', 'td_landed',
               'td_attempted', 'td_defended', 'control', 'sub_att', 'reverse')


def rate_specs(config=DEFAULT_RATE_CONFIG):
    specs = []
    for suffix in ('', '_rd1'):
        exposure = 'fight_minutes' + suffix
        for feature in BASE_COUNTS:
            specs.append(RateSpec(feature + suffix + '_pm', feature + suffix,
                                  exposure, config.prior_minutes(feature), feature == 'control'))
        for family in ('sig_str', 'td', 'head', 'body', 'leg', 'distance', 'clinch', 'ground'):
            for defense in (False, True):
                against = '_against' if defense else ''
                specs.append(RateSpec(f'{family}{suffix}_{"defense" if defense else "accuracy"}_pct',
                    family + '_landed' + suffix + against,
                    family + '_attempted' + suffix + against,
                    config.accuracy_prior_attempts, True))
    for family in ('distance', 'clinch', 'ground', 'head', 'body', 'leg'):
        specs.append(RateSpec(f'{family}_share', f'{family}_str', 'sig_str_landed',
                              config.share_prior_attempts, True))
    specs.extend([
        RateSpec('body_leg_share', 'body_leg_str', 'sig_str_landed', config.share_prior_attempts, True),
        RateSpec('ground_str_per_control', 'ground_str', 'control', config.productivity_prior_minutes),
        RateSpec('sub_att_per_control', 'sub_att', 'control', config.productivity_prior_minutes),
        RateSpec('td_landed_per_control', 'td_landed', 'control', config.productivity_prior_minutes),
        RateSpec('ground_str_per_td', 'ground_str', 'td_landed', config.accuracy_prior_attempts),
        RateSpec('td_att_per_sig_str_att', 'td_attempted', 'sig_str_attempted', config.share_prior_attempts),
        RateSpec('reverse_per_opp_control', 'reverse', 'control_against', config.productivity_prior_minutes),
        RateSpec('sub_att_per_all_control', 'sub_att', 'all_control', config.productivity_prior_minutes),
        RateSpec('sig_str_pressure', 'sig_str_landed_rd1', 'sig_str_landed', config.share_prior_attempts, True),
    ])
    for outcome in ('win', 'ko', 'sub'):
        specs.append(RateSpec(outcome + '_rd1_pct', outcome + '_rd1', 'one', 4.0, True))
    return specs


def calendar_weights(dates, as_of, half_life_years):
    days = (pd.Timestamp(as_of) - pd.DatetimeIndex(dates)).total_seconds().to_numpy() / 86400
    if np.any(days <= 0):
        raise ValueError('Feature history must precede the prediction date')
    return np.exp2(-days / (365.25 * half_life_years))


def observations(row, color, specs):
    """Use paired finite observations; missing counts never become zero."""
    other = 'blue' if color == 'red' else 'red'
    own = {key[:-len(color)-1]: value for key, value in row.items() if key.endswith('_' + color)}
    opp = {key[:-len(other)-1]: value for key, value in row.items() if key.endswith('_' + other)}
    own.update({key + '_against': value for key, value in opp.items()})
    own['fight_minutes'] = row.get('fight_minutes', np.nan)
    own['fight_minutes_rd1'] = row.get('fight_minutes_rd1', np.nan)
    own['one'] = 1.0
    own['body_leg_str'] = own.get('body_str', np.nan) + own.get('leg_str', np.nan)
    own['all_control'] = own.get('control', np.nan) + opp.get('control', np.nan)
    # Target/range landed aliases are used for both accuracy and rate features.
    for source in (own, opp):
        for suffix in ('', '_rd1'):
            for family in ('head', 'body', 'leg', 'distance', 'clinch', 'ground'):
                source.setdefault(family + '_landed' + suffix, source.get(family + '_str' + suffix, np.nan))
    own.update({key + '_against': value for key, value in opp.items()})
    n = np.array([own.get(s.numerator, np.nan) for s in specs], dtype=float)
    d = np.array([own.get(s.denominator, np.nan) for s in specs], dtype=float)
    bounded = np.array([s.bounded for s in specs])
    valid = np.isfinite(n) & np.isfinite(d) & (n >= 0) & (d > 0)
    valid &= ~bounded | (n <= d + 1e-9)
    return np.where(valid, n, np.nan), np.where(valid, d, np.nan)


def _prior(totals, fallback):
    n, d = totals
    gn, gd = fallback
    global_rate = np.divide(gn, gd, out=np.full_like(gn, np.nan), where=gd > 0)
    return np.divide(n, d, out=global_rate.copy(), where=d > 0)


def posterior(history, prior, date, specs, config):
    strength = np.array([s.strength for s in specs])
    if not history:
        return prior.copy(), np.zeros(len(specs))
    weights = calendar_weights([h[0] for h in history], date, config.half_life_years)[:, None]
    numerators = np.array([h[1] for h in history])
    denominators = np.array([h[2] for h in history])
    n = np.nansum(numerators * weights, axis=0)
    d = np.nansum(denominators * weights, axis=0)
    # Without a population prior, observed history is still usable.
    tau = np.where(np.isfinite(prior), strength, 0.)
    rate = np.divide(n + np.nan_to_num(prior) * tau, d + tau,
                     out=np.full(len(specs), np.nan), where=(d + tau) > 0)
    return rate, d


def _moments(values):
    if not values:
        return None
    array = np.array(values)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmean(array, axis=0)
        mad = np.nanmedian(np.abs(array - np.nanmedian(array, axis=0)), axis=0)
    return center, mad


def adjusted_score(observed, opponent_history, population, date, config):
    if population is None or not opponent_history:
        return np.full_like(observed, np.nan)
    dates, values = zip(*opponent_history)
    values = np.array(values)
    weights = calendar_weights(dates, date, config.half_life_years)[:, None]
    w = np.where(np.isfinite(values), weights, 0.)
    sw = w.sum(axis=0)
    mean = np.divide(np.nansum(values * w, axis=0), sw,
                     out=np.full_like(observed, np.nan), where=sw > 0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        mad = np.nanmedian(np.abs(values - np.nanmedian(values, axis=0)), axis=0)
    ess = np.divide(sw ** 2, (w ** 2).sum(axis=0), out=np.zeros_like(sw), where=sw > 0)
    shrink = ess / (ess + config.adjusted_prior_fights)
    pop_mean, pop_mad = population
    mu = shrink * mean + (1 - shrink) * pop_mean
    scale = np.maximum(shrink * mad + (1 - shrink) * pop_mad, np.maximum(pop_mad * .1, 1e-3))
    return np.clip((observed - mu) / scale, -7, 7)


def build_calendar_features(frame, config=DEFAULT_RATE_CONFIG):
    frame = frame.copy()
    frame['date'] = pd.to_datetime(frame['date'], errors='raise').dt.normalize()
    if frame['date'].isna().any():
        raise ValueError('Feature rows require a valid event date')
    frame = chronological_fights(frame)
    specs = rate_specs(config)
    names = [s.name for s in specs]
    size = len(specs)
    histories, allowed, adjusted = defaultdict(list), defaultdict(list), defaultdict(list)
    division_values = defaultdict(list)
    totals = defaultdict(lambda: np.zeros((2, size)))
    global_totals = np.zeros((2, size))
    all_values = []
    output = []
    raw_totals = defaultdict(lambda: defaultdict(float))
    raw_seen = defaultdict(set)
    for date, day in frame.groupby('date', sort=False):
        populations = {wc: _moments(division_values[wc]) for wc in day.weight_class.unique()}
        global_population = _moments(all_values)
        pending = []
        for row in day.to_dict('records'):
            wc = row['weight_class']
            prior = _prior(totals[wc], global_totals)
            result = {k: v for k, v in row.items() if k in (
                'date', 'event_location', 'weight_class', 'title_fight', 'bout_position',
                'event_name', 'event_type', 'fight_url', 'performance_bonus_winner',
                'fight_otn_bonus', 'method', 'fighter_red', 'fighter_blue')
                or k in [f'{attr}_{c}' for attr in ('age', 'height', 'reach') for c in ('red', 'blue')]}
            winner = row.get('winner')
            result['winner_name'] = winner
            result['winner'] = (3. if pd.isna(winner) else 1. if winner == row['fighter_red']
                                else 0. if winner == row['fighter_blue'] else 2.)
            bout = {}
            for color, other in (('red', 'blue'), ('blue', 'red')):
                fighter, opponent = row['fighter_' + color], row['fighter_' + other]
                n, d = observations(row, color, specs)
                rate, exposure = posterior(histories[fighter], prior, date, specs, config)
                for i, name in enumerate(names):
                    value = 1 - rate[i] if '_defense_' in name else rate[i]
                    result[f'{name}_{color}'] = value
                result[f'history_exposure_minutes_{color}'] = exposure[0]
                result[f'rd1_history_exposure_minutes_{color}'] = exposure[names.index('kd_rd1_pm')]
                for feature in BASE_COUNTS:
                    result[f'{feature}_total_{color}'] = raw_totals[fighter][feature] if feature in raw_seen[fighter] else np.nan
                for family in ('td', 'sig_str'):
                    for kind in ('landed', 'attempted'):
                        key = f'{family}_{kind}_against'
                        result[f'{family}_total_{kind}_against_{color}'] = raw_totals[fighter][key] if key in raw_seen[fighter] else np.nan
                result[f'total_fight_time_{color}'] = raw_totals[fighter]['fight_minutes']
                history = adjusted[fighter]
                if history:
                    dates, scores = zip(*history)
                    w = calendar_weights(dates, date, config.half_life_years)[:, None]
                    scores = np.array(scores)
                    denom = np.sum(np.where(np.isfinite(scores), w, 0), axis=0)
                    avg = np.divide(np.nansum(scores * w, axis=0), denom,
                                    out=np.full(size, np.nan), where=denom > 0)
                else:
                    avg = np.full(size, np.nan)
                for i, name in enumerate(names):
                    result[f'adjusted_{name}_{color}'] = -avg[i] if '_defense_' in name else avg[i]
                # Preserve existing model column names; TD now also uses per-minute performance.
                for alias, name in (('sig_str', 'sig_str_landed_pm'), ('control', 'control_pm'), ('td', 'td_landed_pm')):
                    result[f'adjusted_{alias}_{color}'] = avg[names.index(name)]
                observed = np.divide(n, d, out=np.full(size, np.nan), where=d > 0)
                score = adjusted_score(observed, allowed[opponent],
                    populations[wc] if populations[wc] is not None else global_population, date, config)
                bout[color] = (fighter, n, d, observed, score)
            for alias, feature in (('td', 'td_landed_pm'), ('control', 'control_pm'), ('sig_str', 'sig_str_landed_pm')):
                for color, other in (('red', 'blue'), ('blue', 'red')):
                    a, b = result[f'{feature}_{color}'], result[f'{feature}_{other}']
                    result[f'ratio_{alias}_{color}'] = a / b if b > 0 else (1. if a == 0 and b == 0 else np.nan)
            output.append(result)
            # Upcoming rows never become observations or alter any prior.
            if pd.notna(winner) and pd.notna(row.get('fight_minutes')) and row['fight_minutes'] > 0:
                pending.append((row, bout))
        for row, bout in pending:
            wc = row['weight_class']
            for color, other in (('red', 'blue'), ('blue', 'red')):
                fighter, n, d, observed, score = bout[color]
                histories[fighter].append((date, n, d))
                allowed[bout[other][0]].append((date, observed))
                adjusted[fighter].append((date, score))
                division_values[wc].append(observed)
                all_values.append(observed)
                counts = np.array([np.nan_to_num(n), np.nan_to_num(d)])
                totals[wc] += counts
                global_totals += counts
                for feature in BASE_COUNTS + ('fight_minutes',):
                    value = row.get(feature if feature == 'fight_minutes' else f'{feature}_{color}', np.nan)
                    if pd.notna(value):
                        raw_totals[fighter][feature] += value
                        raw_seen[fighter].add(feature)
                for family in ('td', 'sig_str'):
                    for kind in ('landed', 'attempted'):
                        key = f'{family}_{kind}_against'
                        value = row.get(f'{family}_{kind}_{other}', np.nan)
                        if pd.notna(value):
                            raw_totals[fighter][key] += value
                            raw_seen[fighter].add(key)
    result = pd.DataFrame(output)
    differences = {c[:-4] + '_diff': result[c] - result[c[:-4] + '_blue']
                   for c in result if c.endswith('_red') and c[:-4] + '_blue' in result
                   and pd.api.types.is_numeric_dtype(result[c])}
    result = pd.concat([result, pd.DataFrame(differences, index=result.index)], axis=1)
    result['ratio_sigstrike_diff'] = result['ratio_sig_str_diff']
    return result
