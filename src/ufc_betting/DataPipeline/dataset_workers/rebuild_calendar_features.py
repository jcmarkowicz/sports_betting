"""Build upgraded features and preserve existing cohorts/odds in separate files.

python -m ufc_betting.DataPipeline.dataset_workers.rebuild_calendar_features
    [--stats enriched_raw.csv] [--output directory] [--half-life-years 2]
The output contains splits/ and per-market feature lists for AutoGluon input_dir.
Existing trained artifacts and active datasets are not overwritten.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ufc_betting.config import settings
from ufc_betting.DataPipeline.dataframes.stats import StatsRepository
from ufc_betting.DataPipeline.FeatureEngineering.features_pipeline import FeatureEngineering
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.rate_config import RateConfig
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.calendar_features import rate_specs
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.fight_time_feats import single_event_features
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.rolling_stats import apply_rolling_stats
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.round_stats import ROUND_RAW_COLUMNS
from .backfill_first_round import normalized


def keys(frame):
    def name(value):
        return normalized(str(value).lower().replace('saint', 'st').replace('zachary reese', 'zach reese'))
    return (pd.to_datetime(frame.date).dt.strftime('%Y-%m-%d') + '|'
            + frame.fighter_red.map(name) + '|' + frame.fighter_blue.map(name)
            + '|' + frame.winner.astype(float).astype(str))


def refresh_cohort(old, fresh):
    """Replace feature values by fight identity, retaining rows, outcomes and prices."""
    old_keys, fresh_keys = keys(old), keys(fresh)
    if fresh_keys.duplicated().any():
        raise ValueError('Ambiguous fight identity in rebuilt features')
    missing = old_keys[~old_keys.isin(fresh_keys)]
    if len(missing):
        raise ValueError(f'Unmatched existing fights: {missing.tolist()[:10]}')
    indexed = fresh.set_index(fresh_keys)
    aligned = indexed.loc[old_keys].reset_index(drop=True)
    if not np.array_equal(old.winner.to_numpy(float), aligned.winner.to_numpy(float)):
        raise ValueError('Raw outcomes disagree with the existing cohort')
    preserve = {'date', 'fighter_red', 'fighter_blue', 'winner', 'winner_name', 'method',
                'event_date', 'event_name', 'event_location', 'weight_class', 'bout_position',
                'fight_url', 'title_fight', 'performance_bonus_winner', 'fight_otn_bonus'}
    columns = [c for c in fresh if c not in preserve]
    updates = aligned[columns].copy()
    for c in old:
        if c.endswith('_1') and c[:-2] in aligned:
            updates[c] = aligned[c[:-2]]
    result = pd.concat([old.reset_index(drop=True).drop(columns=old.columns.intersection(updates.columns)), updates], axis=1)
    result = result.reindex(columns=list(old) + [c for c in result if c not in old])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stats', type=Path)
    parser.add_argument('--output', type=Path, default=settings.all_feats_dir)
    parser.add_argument('--half-life-years', type=float, default=2.)
    args = parser.parse_args()
    config = RateConfig(half_life_years=args.half_life_years)
    args.output.mkdir(parents=True, exist_ok=True)
    raw = (pd.read_csv(args.stats) if args.stats else
           StatsRepository(settings.stats_history_file, settings.non_merged_stats_file).load_combined())
    print(f'Rebuilding {len(raw)} fights with calendar decay and Bayesian rates', flush=True)
    # Only regenerate the affected statistical features. Existing Elo/Glicko,
    # outcome counts, labels and quotes remain from the user's saved cohorts.
    fresh = apply_rolling_stats(single_event_features(raw), config)
    numeric = fresh.select_dtypes('number').to_numpy()
    if np.isinf(numeric).any() or fresh.columns.duplicated().any():
        raise ValueError('Invalid generated features: infinite values or duplicate columns')
    fresh.to_csv(args.output / 'features.csv', index=False)
    outputs = []
    sources = sorted(settings.split_feats_dir.glob('*.csv'))
    for path in sources:
        old = pd.read_csv(path)
        result = refresh_cohort(old, fresh)
        target = args.output / 'splits' / path.name
        target.parent.mkdir(exist_ok=True)
        result.to_csv(target, index=False)
        outputs.append(dict(path=str(target), rows=len(result), columns=len(result.columns),
                            sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    # Candidate generation is schema-only: no evaluation labels/importance used.
    ranked = pd.read_csv(settings.feature_selection_dir / 'lasso' / 'ranked_features.csv').feature.head(150).tolist()
    new = [prefix + spec.name + '_diff' for spec in rate_specs(config) for prefix in ('', 'adjusted_')]
    new += ['history_exposure_minutes_red', 'history_exposure_minutes_blue',
            'rd1_history_exposure_minutes_red', 'rd1_history_exposure_minutes_blue']
    for market in ('open', 'close1', 'close2'):
        candidates = [c for c in ranked if not any(m in c for m in ('open', 'close1', 'close2'))]
        candidates += new + ['proba_fair_open_diff']
        if market != 'open':
            candidates.append(f'proba_fair_{market}_diff')
        (args.output / f'features_{market}.json').write_text(json.dumps(list(dict.fromkeys(candidates)), indent=2))
    round_columns = raw.reindex(columns=ROUND_RAW_COLUMNS).replace({'--': np.nan, '---': np.nan})
    missing_multiround = int((pd.to_numeric(raw['round']) > 1).mul(round_columns.isna().any(axis=1)).sum())
    missing_core_rounds = int(((pd.to_numeric(raw['round']) > 1) &
                              round_columns[['sig_str_rd1_red', 'sig_str_rd1_blue']].isna().any(axis=1)).sum())
    report = dict(feature_version='calendar_bayes_v1', config=asdict(config), raw_fights=len(raw),
                  generated_columns=len(fresh.columns), multiround_fights_missing_round_data=missing_multiround,
                  multiround_fights_missing_significant_strikes=missing_core_rounds,
                  round_data_complete=missing_multiround == 0, outputs=outputs,
                  trained_models='Not retrained; cached predictions use their original feature definitions.')
    (args.output / 'manifest.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
