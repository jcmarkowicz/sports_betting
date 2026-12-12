"""Edit the settings below, then run this file to train one AutoGluon predictor.

Pass --check to verify features, splits and output paths without training.
"""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ufc_betting.config import settings
from ufc_betting.Models.AutoGluon.train import main as train_model


# Input paths. No scraping or dataset regeneration occurs here.
INPUT_DIR = settings.data_dir / 'train_val_test'  # Reads this directory's splits/.
LASSO_RESULTS_DIR = settings.feature_selection_dir
RANKED_FEATURES_PATH = None  # None = newest ranked_features.csv in this directory or lasso/.

# Output roots. The workflow adds <odds>/<quality>/<train>_<eval> for models,
# and <odds>/<train>_<eval> for predictions. Rerunning replaces that model run.
MODEL_OUTPUT_DIR = settings.project_root / 'models' / 'autogluon'
PREDICTION_OUTPUT_DIR = settings.reports_dir / 'model_predictions' / 'autogluon'

ODDS = 'open'          # 'open', 'close1', or 'close2'; fits this market's inputs.
# Statistical features: every Lasso row with vanish_index > 0, without a count cap.
# As in train.py, opening probability is required; closing fits also add their
# market probability. These closing runs fit closing inputs, not an open-only fit.
TRAIN_SET = 'train'      # 'train' or 'train+val'.
EVAL_SET = 'val'         # 'val' or 'test'; train+val must use test.
QUALITY = 'extreme_quality'
TIME_LIMIT = None       # Seconds per fit; None = no time limit.
FEATURE_SELECTION = True  # AutoGluon's internal pruning, after the Lasso filter.
SKIP_IMPORTANCE = True    # Skip post-fit permutation importance only.
SHUFFLE_SETS = 15
AUTO_STACK = True
DYNAMIC_STACKING = True
NUM_STACK_LEVELS = None
NUM_GPUS = 1
EXPECTED_GPU = '4090'


def build_run_config():
    """Read current settings at execution, including edits made in a notebook."""
    return {
        'input_dir': str(INPUT_DIR),
        'ranked_features_dir': str(LASSO_RESULTS_DIR),
        'ranked_features_path': str(RANKED_FEATURES_PATH) if RANKED_FEATURES_PATH is not None else None,
        'output_dir': str(MODEL_OUTPUT_DIR),
        'prediction_output_dir': str(PREDICTION_OUTPUT_DIR),
        'odds': ODDS, 'train_set': TRAIN_SET, 'eval_set': EVAL_SET,
        'quality': QUALITY, 'time_limit': TIME_LIMIT,
        'feature_selection': FEATURE_SELECTION, 'skip_importance': SKIP_IMPORTANCE,
        'shuffle_sets': SHUFFLE_SETS, 'auto_stack': AUTO_STACK,
        'dynamic_stacking': DYNAMIC_STACKING, 'num_stack_levels': NUM_STACK_LEVELS,
        'num_gpus': NUM_GPUS, 'expected_gpu': EXPECTED_GPU,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate inputs without training or writing files.')
    args = parser.parse_args(argv)
    return train_model(build_run_config(), check_only=args.check)


if __name__ == '__main__':
    main()
