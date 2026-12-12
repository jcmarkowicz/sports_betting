"""Train direct two-leg opening parlay probabilities; --check validates inputs only."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ufc_betting.config import settings, VAL_START_DATE, TEST_START_DATE
from ufc_betting.config import TRAIN_START_YEAR, TRAIN_START_MONTH, TRAIN_START_DAY
from ufc_betting.Models.AutoGluon.parlay_workflow import run_parlay_training


INPUT_DIR = settings.data_dir / 'train_val_test'
LASSO_RESULTS_DIR = settings.feature_selection_dir
RANKED_FEATURES_PATH = None  # Newest Lasso ranking; every vanish_index > 0 feature.
RUN_NAME = 'parlay_open_001'
MODEL_OUTPUT_DIR = settings.project_root / 'models' / 'autogluon' / 'parlays' / 'open'
PREDICTION_OUTPUT_DIR = settings.reports_dir / 'model_predictions' / 'autogluon' / 'parlays' / 'open'
BACKTEST_OUTPUT_DIR = settings.reports_dir / 'backtest_results' / 'autogluon' / 'parlays' / 'open'

# Uses the same configured outer dates as the rest of the project. No test data is read.
TRAIN_START = f'{TRAIN_START_YEAR:04d}-{TRAIN_START_MONTH:02d}-{TRAIN_START_DAY:02d}'
QUALITY = 'medium_quality'
TIME_LIMIT = 300  # Seconds for the initial experiment; increase for a longer run.
NUM_GPUS = 1
EXPECTED_GPU = '4090'
NUM_BAG_FOLDS = 5  # Entire cards assigned together; only training-period cards.
HYPERPARAMETERS = None  # AutoGluon preset defaults; e.g. {'GBM': {}, 'CAT': {}}.
NORMALIZE_PAIR_PROBABILITIES = True  # Four possible tickets per pair sum to one.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    return run_parlay_training(sys.modules[__name__], check_only=args.check)


if __name__ == '__main__':
    main()
