"""Edit these settings, then run this file to train and save the Logit models."""
from pathlib import Path
import sys

# Support the editor's Run File action, regardless of its working directory.
if __package__ in (None, ''):
    project_root = next(parent for parent in Path(__file__).resolve().parents
                        if (parent / 'pyproject.toml').is_file())
    sys.path.insert(0, str(project_root / 'src'))

from ufc_betting.config import settings, VAL_START_DATE, TEST_START_DATE

# None selects the newest dated entire_odds_stats CSV from all_feats.
HISTORY_PATH = None
# None uses that same updated dataset for the held-out test dates.
TEST_DATA_PATH = None
# Set a name such as 'open_features_v2' to keep this training run separate.
# Each run gets its own folder containing metadata.json, train/ and trainval/.

ALPHAS = {
    'train': {'open': 7.5, 'close1': 10, 'close2': 10},
    'trainval': {'open': 7.5, 'close1': 10, 'close2': 10},
}

# Shared fighter features. Add/remove names here for all three models.
FIGHTER_FEATURES = [
    'opp_reach_blue',
    'sig_str_landed_pm_red',
    'months_since_diff',
    'adjusted_td_landed_pm_red',
    'leg_rd1_defense_pct_diff',
    'sig_str_attempted_rd1_pm_diff',
    'sig_str_rd1_accuracy_pct_red',
    'body_share_blue',
    'height_red',
    'adjusted_sub_att_per_all_control_diff',
    'adjusted_sig_str_rd1_defense_pct_red',
    'distance_accuracy_pct_diff',
    'sig_str_absorbed_pm_red',
    'leg_str_rd1_pm_blue',
    'adjusted_body_rd1_accuracy_pct_blue',
    'adjusted_ground_accuracy_pct_diff',
    'adjusted_td_defended_rd1_pm_blue',
    'clinch_rd1_accuracy_pct_red',
    'adjusted_sig_str_rd1_accuracy_pct_diff',
    'sub_att_per_control_blue',
    'adjusted_head_accuracy_pct_diff',
    'control_rd1_pm_red',
    'adjusted_body_share_red',
    
    'elo_red', 'elo_blue', 'elo_pred', 'age_red', 'age_blue', 
]

# Each market can also have its own complete feature list.
FEATURES = {
    'open': ['proba_fair_open_diff', *FIGHTER_FEATURES],
    'close1': ['proba_fair_close1_diff', *FIGHTER_FEATURES],
    'close2': ['proba_fair_close2_diff', *FIGHTER_FEATURES],
}
FIT_MODES = ('train', 'trainval')
PROBABILITY_MODELS = ('inference',)
# True also saves opening-model predictions and metrics using close1/close2 odds.
# False saves only opening odds for that model. The separately trained closing
# models still save results using their own odds. Applies to future training runs.
SAVE_OPEN_MODEL_CLOSING_ODDS = True
# False matches test_model's per-market input filtering. True uses only rows
# with complete features/prices for every configured market model.
COMMON_COHORT = False

RUN_NAME = 'genetic_search_001'
if not RUN_NAME.strip():
    raise ValueError('Set RUN_NAME to a nonempty folder name before training.')
OUTPUT_DIR = settings.reports_dir / 'model_predictions' / 'logit' / RUN_NAME
MODEL_DIR = settings.saved_models_dir / 'logit' / RUN_NAME


def history_path():
    if HISTORY_PATH is not None:
        return HISTORY_PATH
    candidates = list(settings.all_feats_dir.glob('entire_odds_stats_*.csv'))
    if not candidates:
        raise FileNotFoundError(f'No historical feature CSVs in {settings.all_feats_dir}')
    return max(candidates, key=lambda path: path.name)


if __name__ == '__main__':
    from ufc_betting.Models.logit.train_lr_models import main
    main()
