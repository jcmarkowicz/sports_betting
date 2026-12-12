"""Load explicitly configured inputs and start a genetic feature search.

Importing this module never reads datasets or starts a search.
"""
import logging
from pathlib import Path

import pandas as pd

from ufc_betting.config import VAL_START_DATE, TEST_START_DATE
from .workflow import calendar_periods, evaluation_feature_columns, evaluation_odds_columns, run_workflow


def load_optional_features(config):
    ranked = pd.read_csv(config.RANKED_FEATURES_PATH)
    limit = config.RANKED_FEATURE_LIMIT
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError('RANKED_FEATURE_LIMIT must be None or a positive integer')
    if 'feature' not in ranked or ranked['feature'].iloc[:limit].isna().any():
        raise ValueError('Ranked file must contain nonmissing feature names')
    if 'vanish_index' not in ranked:
        raise ValueError('Ranked file must contain vanish_index for candidate filtering')
    ranked['vanish_index'] = pd.to_numeric(ranked['vanish_index'], errors='raise')
    ranked = ranked.loc[ranked.vanish_index > 0]
    close_tokens = ('close1', 'close2', 'dec_close', 'recorded_close')
    candidates = list(dict.fromkeys(feature for feature in ranked.feature.head(limit)
        if not feature.startswith('proba_fair')
        and not any(token in feature.lower() for token in close_tokens)
        and feature not in config.MANDATORY_FEATURES))
    available = set(pd.read_csv(config.FULL_FEATURES_PATH, nrows=0).columns)
    unavailable = [feature for feature in candidates if feature not in available]
    if unavailable:
        logging.warning('Skipping %d ranked features absent from %s', len(unavailable), config.FULL_FEATURES_PATH)
    return [feature for feature in candidates if feature in available]


def load_development_data(config):
    """Load configured train/validation CSVs and reject test-period observations."""
    train = pd.read_csv(config.TRAIN_INPUT_PATH)
    validation = pd.read_csv(config.VALIDATION_INPUT_PATH)
    date = config.DATE_COLUMN
    for frame in (train, validation):
        frame[date] = pd.to_datetime(frame[date], errors='raise').dt.normalize()
        if frame[date].isna().any():
            raise ValueError('Missing dates in development splits')
    if not (train[date] < pd.Timestamp(VAL_START_DATE)).all():
        raise ValueError('Training split contains dates at or after validation start')
    if not ((validation[date] >= pd.Timestamp(VAL_START_DATE)) &
            (validation[date] < pd.Timestamp(TEST_START_DATE))).all():
        raise ValueError('Validation split contains dates outside configured boundaries')
    if not (train[date].min() < pd.Timestamp(config.WALK_FORWARD_START_DATE) <
            pd.Timestamp(config.WALK_FORWARD_END_DATE) <= pd.Timestamp(TEST_START_DATE)):
        raise ValueError('Walk-forward boundaries must begin inside training and end by validation end')
    data = pd.concat([train, validation], ignore_index=True)
    keys = [date, 'fighter_red', 'fighter_blue']
    if data.duplicated(keys).any():
        raise ValueError('Duplicate fights in combined development data')
    return data.sort_values(date, kind='stable').reset_index(drop=True)


def required_columns(config, optional_features):
    features = list(config.MANDATORY_FEATURES) + list(optional_features)
    columns = features + evaluation_feature_columns(features, config.EVALUATION_MARKET)
    columns += ['dec_open_red', 'dec_open_blue'] + list(evaluation_odds_columns(config.SEARCH_CONFIG))
    if config.MARKET_PROBABILITY_COLUMN:
        columns.append(config.MARKET_PROBABILITY_COLUMN)
    return list(dict.fromkeys(columns))


def add_ranked_feature_columns(data, optional_features, config):
    """Join missing columns by fight identity without replacing existing inputs."""
    missing = [column for column in required_columns(config, optional_features) if column not in data]
    if not missing:
        return data
    path = Path(config.FULL_FEATURES_PATH)
    if path.name == 'train.csv' and path.parent.name == 'splits':
        source = pd.concat([pd.read_csv(path.parent / f'{split}.csv')
                            for split in ('train', 'val')], ignore_index=True)
    else:
        source = pd.read_csv(path)
    date = config.DATE_COLUMN
    keys = [date, 'fighter_red', 'fighter_blue']
    source[date] = pd.to_datetime(source[date], errors='raise').dt.normalize()
    source = source.loc[source[date] < pd.Timestamp(TEST_START_DATE)].copy()
    for feature in missing:
        if feature not in source and feature.endswith('_1') and feature[:-2] in source:
            values = pd.to_numeric(source[feature[:-2]], errors='raise')
            if not values.dropna().isin([0, 1]).all():
                raise ValueError(f'Cannot derive binary ranked feature {feature}')
            source[feature] = values
    unavailable = [feature for feature in missing if feature not in source]
    if unavailable:
        raise ValueError(f'Features missing from full-feature source: {unavailable}')
    merged = data.merge(source[keys + missing], on=keys, how='left',
                        validate='one_to_one', indicator='_feature_match', sort=False)
    if not merged['_feature_match'].eq('both').all():
        raise ValueError('Some development fights are missing from the full-feature source')
    logging.info('Added %d feature columns from %s', len(missing), path)
    return merged.drop(columns='_feature_match')


def evaluation_periods(data, optional_features, config):
    """Omit empty calendar blocks using the same evaluation requirements as the search."""
    required = required_columns(config, optional_features)
    eligible = data.loc[data[config.TARGET_COLUMN].isin([0, 1])].dropna(subset=required)
    periods = []
    for start, end in calendar_periods(config.WALK_FORWARD_START_DATE,
                                     config.WALK_FORWARD_END_DATE, config.WALK_FORWARD_MONTHS):
        if ((eligible[config.DATE_COLUMN] >= start) & (eligible[config.DATE_COLUMN] < end)).any():
            periods.append((start, end))
        else:
            logging.info('No eligible fights in %s..%s; skipping block', start.date(), end.date())
    if not periods:
        raise ValueError('No eligible fights in the walk-forward validation range')
    return periods


def run_configured_search(config, *, check_only=False):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if config.SEARCH_CONFIG.evaluation_market != config.EVALUATION_MARKET:
        raise ValueError('SEARCH_CONFIG.evaluation_market must match EVALUATION_MARKET')
    print(f'[genetic] training market=open | prediction inputs={config.EVALUATION_MARKET} '
          f'| betting prices={config.EVALUATION_MARKET} | Kelly={config.SEARCH_CONFIG.kelly_fraction:.0%}', flush=True)
    print(f'[genetic] output={config.OUTPUT_DIR}', flush=True)
    optional = load_optional_features(config)
    data = add_ranked_feature_columns(load_development_data(config), optional, config)
    periods = evaluation_periods(data, optional, config)
    print(f'[genetic] features={len(config.MANDATORY_FEATURES)} mandatory + {len(optional)} optional '
          f'| walk-forward periods={len(periods)} '
          f'| start={periods[0][0].date()} | end={periods[-1][1].date()} (exclusive)', flush=True)
    if check_only:
        print('[genetic] Input check passed. No models fitted or results written.', flush=True)
        return dict(optional_features=optional, periods=periods, input_rows=len(data))
    return run_workflow(
        data=data, optional_features=optional, mandatory_features=config.MANDATORY_FEATURES,
        outer_periods=periods, output_dir=config.OUTPUT_DIR, cfg=config.SEARCH_CONFIG,
        date_col=config.DATE_COLUMN, target_col=config.TARGET_COLUMN,
        market_probability_col=config.MARKET_PROBABILITY_COLUMN,
        categorical_cols=config.CATEGORICAL_COLUMNS,
        offered_odds_cols=evaluation_odds_columns(config.SEARCH_CONFIG),
        outer_anchor_date=config.WALK_FORWARD_START_DATE,
    )
