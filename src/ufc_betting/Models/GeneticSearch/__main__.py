"""Edit the settings below, then run python -m ufc_betting.Models.GeneticSearch."""
import logging
import pandas as pd
from ufc_betting.config import settings, VAL_START_DATE, TEST_START_DATE
from ufc_betting.Models.GeneticSearch.workflow import (
    SearchConfig, calendar_periods, run_workflow,
)


# Edit run settings here. Paths are relative to the project's configured data directory.
TRAIN_INPUT_PATH = settings.data_dir / 'train_val_test/splits/train.csv'
VALIDATION_INPUT_PATH = settings.data_dir / 'train_val_test/splits/val.csv'
OUTPUT_DIR = settings.data_dir / 'search_results/genetic_open_run_001'
START_DATE = VAL_START_DATE    # 2024-05-11, inclusive
END_DATE = TEST_START_DATE     # 2026-02-21, exclusive; never load test.csv
OUTER_MONTHS = 15
INNER_VALIDATION_START_DATE = '2018-05-11'  # Initial start; shifts with outer START_DATE
INNER_FOLD_MONTHS = 6

MANDATORY_FEATURES = ['proba_fair_open_diff']
RANKED_FEATURES_PATH = settings.data_dir / 'feature_selection/ranked_features.csv'
RANKED_FEATURE_LIMIT = 150      # Take first 150 rows, then exclude proba_fair features
FULL_FEATURES_PATH = settings.data_dir / 'train_val_test/all_feats/entire_odds_stats_2026-10-11.csv'


def load_optional_features(path=RANKED_FEATURES_PATH, limit=RANKED_FEATURE_LIMIT):
    ranked = pd.read_csv(path)
    if 'feature' not in ranked or ranked['feature'].iloc[:limit].isna().any():
        raise ValueError('Ranked file must contain nonmissing feature names')
    return list(dict.fromkeys(feature for feature in ranked['feature'].head(limit)
                             if not feature.startswith('proba_fair')
                             and feature not in MANDATORY_FEATURES))


OPTIONAL_FEATURES = load_optional_features()
CATEGORICAL_COLUMNS = []
DATE_COLUMN = 'date'
TARGET_COLUMN = 'winner'

# Optional diagnostics: set to None to disable.
MARKET_PROBABILITY_COLUMN = None
OFFERED_ODDS_COLUMNS = None    # Example: ('dec_close1_red', 'dec_close1_blue')

SEARCH_CONFIG = SearchConfig(
    population_size=25,
    max_generations=30,
    patience=7,
    minimum_improvement=0.0001,
    elite_count=2,
    mutation_rate=0.15,
    penalty_min=0.0001,
    penalty_max=0.02,
    inner_validation_start_date=INNER_VALIDATION_START_DATE,
    inner_months=INNER_FOLD_MONTHS,
    min_train_events=30,       # Minimum training history required before each inner window
    seed=42,
)


def load_development_data():
    """Load original training + validation splits, rejecting boundary violations."""
    train = pd.read_csv(TRAIN_INPUT_PATH)
    validation = pd.read_csv(VALIDATION_INPUT_PATH)
    for frame in (train, validation):
        frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors='raise').dt.normalize()
        if frame[DATE_COLUMN].isna().any():
            raise ValueError('Missing dates in development splits')
    if not (train[DATE_COLUMN] < pd.Timestamp(VAL_START_DATE)).all():
        raise ValueError('Training split contains dates at or after validation start')
    if not ((validation[DATE_COLUMN] >= pd.Timestamp(VAL_START_DATE)) &
            (validation[DATE_COLUMN] < pd.Timestamp(TEST_START_DATE))).all():
        raise ValueError('Validation split contains dates outside validation boundaries')
    if not (pd.Timestamp(VAL_START_DATE) <= pd.Timestamp(START_DATE) <
            pd.Timestamp(END_DATE) <= pd.Timestamp(TEST_START_DATE)):
        raise ValueError('Outer evaluation must remain within the original validation range')
    data = pd.concat([train, validation], ignore_index=True)
    identity = [DATE_COLUMN, 'fighter_red', 'fighter_blue']
    if all(col in data for col in identity) and data.duplicated(identity).any():
        raise ValueError('Duplicate fights in combined development data')
    return data.sort_values(DATE_COLUMN, kind='stable').reset_index(drop=True)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    data = add_ranked_feature_columns(load_development_data())
    periods = evaluation_periods(data)
    return run_workflow(
        data=data,
        optional_features=OPTIONAL_FEATURES,
        mandatory_features=MANDATORY_FEATURES,
        outer_periods=periods,
        output_dir=OUTPUT_DIR,
        cfg=SEARCH_CONFIG,
        date_col=DATE_COLUMN,
        target_col=TARGET_COLUMN,
        market_probability_col=MARKET_PROBABILITY_COLUMN,
        categorical_cols=CATEGORICAL_COLUMNS,
        offered_odds_cols=OFFERED_ODDS_COLUMNS,
        outer_anchor_date=START_DATE,
    )


def add_ranked_feature_columns(data):
    """Join missing feature columns only; preserve split rows and existing values."""
    missing = [f for f in OPTIONAL_FEATURES + MANDATORY_FEATURES if f not in data]
    if not missing:
        return data
    keys = [DATE_COLUMN, 'fighter_red', 'fighter_blue']
    source = pd.read_csv(FULL_FEATURES_PATH)
    source[DATE_COLUMN] = pd.to_datetime(source[DATE_COLUMN], errors='raise').dt.normalize()
    source = source.loc[source[DATE_COLUMN] < pd.Timestamp(TEST_START_DATE)].copy()
    # Ranked names refer to binary one-hot indicators; preserve missingness.
    for feature in missing:
        if feature not in source and feature.endswith('_1') and feature[:-2] in source:
            values = pd.to_numeric(source[feature[:-2]], errors='raise')
            if not values.dropna().isin([0, 1]).all():
                raise ValueError(f'Cannot derive binary ranked feature {feature}')
            source[feature] = values
    unavailable = [f for f in missing if f not in source]
    if unavailable:
        raise ValueError(f'Ranked features missing from full-feature source: {unavailable}')
    merged = data.merge(source[keys + missing], on=keys, how='left',
                        validate='one_to_one', indicator='_feature_match', sort=False)
    if not merged['_feature_match'].eq('both').all():
        raise ValueError('Some development fights are missing from the full-feature source')
    logging.info('Added %d ranked feature columns from %s', len(missing), FULL_FEATURES_PATH)
    return merged.drop(columns='_feature_match')


def evaluation_periods(data):
    """Omit calendar blocks containing no eligible fights; log each omission."""
    required = MANDATORY_FEATURES + OPTIONAL_FEATURES
    if MARKET_PROBABILITY_COLUMN:
        required = required + [MARKET_PROBABILITY_COLUMN]
    if OFFERED_ODDS_COLUMNS:
        required = required + list(OFFERED_ODDS_COLUMNS)
    eligible = data.loc[data[TARGET_COLUMN].isin([0, 1])].dropna(subset=required)
    periods = []
    for start, end in calendar_periods(START_DATE, END_DATE, OUTER_MONTHS):
        if ((eligible[DATE_COLUMN] >= start) & (eligible[DATE_COLUMN] < end)).any():
            periods.append((start, end))
        else:
            logging.info('No eligible outer fights in %s..%s; skipping calendar block',
                         start.date(), end.date())
    if not periods:
        raise ValueError('No eligible fights in the outer validation range')
    return periods


if __name__ == '__main__':
    main()
