"""Edit the inputs below, then run this file. Add --check to validate inputs only."""
from pathlib import Path
import sys

# Support Run File from the editor, including kernels in another directory.
if __package__ in (None, ''):
    project_root = next(parent for parent in Path(__file__).resolve().parents
                        if (parent / 'pyproject.toml').is_file())
    sys.path.insert(0, str(project_root / 'src'))

from ufc_betting.config import settings
from ufc_betting.Models.FeatureSelection.GeneticSearch.workflow import SearchConfig


# Model and evaluation market
# Coefficients/preprocessing always fit on opening inputs. Select the odds used
# as prediction inputs and execution prices when calculating fitness.
EVALUATION_MARKET = 'close1'  # 'open', 'close1', or 'close2'

# Data and output paths
TRAIN_INPUT_PATH = settings.data_dir / 'train_val_test/splits/train.csv'
VALIDATION_INPUT_PATH = settings.data_dir / 'train_val_test/splits/val.csv'
OUTPUT_DIR = settings.reports_dir / 'search' / f'genetic_open_at_{EVALUATION_MARKET}_run_002'
# Reusing this output folder replaces the previous results in that folder.

# Walk forward: initial training uses all eligible history before START_DATE.
# End is exclusive and must not extend past the project's test-start boundary.
WALK_FORWARD_START_DATE = '2016-05-11'
WALK_FORWARD_END_DATE = '2026-02-21'
WALK_FORWARD_MONTHS = 8

# Feature inputs: pooled Lasso features with vanish_index > 0.
# Closing-only features are excluded from training regardless of evaluation odds.
RANKED_FEATURES_PATH = settings.feature_selection_dir / 'ranked_features.csv'
RANKED_FEATURE_LIMIT = None  # None keeps every qualifying available feature.
FULL_FEATURES_PATH = settings.data_dir / 'train_val_test/splits/train.csv'
MANDATORY_FEATURES = ['proba_fair_open_diff']
CATEGORICAL_COLUMNS = []

# Dataset column names and optional market-probability diagnostics.
DATE_COLUMN = 'date'
TARGET_COLUMN = 'winner'
MARKET_PROBABILITY_COLUMN = None

# Genetic algorithm, regularization and betting fitness.
SEARCH_CONFIG = SearchConfig(
    evaluation_market=EVALUATION_MARKET,
    population_size=150,
    max_generations=200,
    patience=60,
    minimum_improvement=0.0001,
    elite_count=15,
    mutation_rate=0.25,
    penalty_min=0.0001,  # Normalized penalty; fitted alpha = penalty * training rows.
    penalty_max=0.02,
    max_optional_features=35,  # Mandatory features are additional to this limit.
    min_train_events=30,
    seed=42,
    island_count=1,
    kelly_fraction=0.75,  # Moneylines plus one eligible two-leg parlay per event.
    drawdown_penalty=0.5,
    instability_penalty=0.25,
    min_bets_per_fold=10,
)


def main(argv=None):
    import argparse
    from ufc_betting.Models.FeatureSelection.GeneticSearch.configured_search import run_configured_search

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate inputs without fitting or writing results.')
    args = parser.parse_args(argv)
    return run_configured_search(sys.modules[__name__], check_only=args.check)


if __name__ == '__main__':
    main()
