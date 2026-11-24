"""Edit the settings below, then run python -m ufc_betting.Models.AutoGluon.train."""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from ufc_betting.config import settings


# Editable run settings.
TRAIN_SET = 'train'  # 'train' or 'train+val'
EVAL_SET = 'val'  # 'val' or 'test'; train+val requires test
ODDS = 'open'  # 'open', 'close1', or 'close2'
SPLIT_DIR = settings.split_feats_dir
OUTPUT_DIR = settings.data_dir / 'saved_models' / 'autogluon' 
FEATURES_JSON = None  # Optional Path/string to a JSON list; otherwise use the first 150 Lasso-ranked features.
TIME_LIMIT = None  # Seconds per initial fit; importance takes extra time.
SHUFFLE_SETS = 15  # Repetitions for post-training permutation importance.
FEATURE_SELECTION = True
PRESET = 'extreme_quality'
AUTO_STACK = True
DYNAMIC_STACKING = True  # DyStack may disable stacking if it detects overfitting.
NUM_STACK_LEVELS = None  # Override the preset's zero; let auto_stack choose depth.
NUM_GPUS = 1
EXPECTED_GPU = '4090'  # Fail early if CUDA does not expose the expected device.


RANKED_FEATURES_PATH = settings.feature_selection_dir / 'ranked_features.csv'
RANKED_FEATURE_LIMIT = 150
FULL_FEATURES_PATH = settings.all_feats_dir / 'entire_odds_stats_2026-10-11.csv'


def load_stat_features(path=None, limit=None):
    """Take the first N rows in the saved Lasso ranking, preserving tie order."""
    ranked = pd.read_csv(RANKED_FEATURES_PATH if path is None else path)
    limit = RANKED_FEATURE_LIMIT if limit is None else limit
    if limit < 1 or 'feature' not in ranked or len(ranked) < limit:
        raise ValueError(f'Lasso ranking must contain at least {limit} feature rows')
    features = ranked['feature'].head(limit)
    if features.isna().any() or features.duplicated().any():
        raise ValueError('Top Lasso features must be nonmissing and unique')
    return features.tolist()


def add_ranked_feature_columns(frame, features):
    """Add missing columns only; never replace split outcomes or existing features."""
    missing = [name for name in features if name not in frame]
    if not missing:
        return frame
    keys = ['date', 'fighter_red', 'fighter_blue']
    source = pd.read_csv(FULL_FEATURES_PATH)
    source['date'] = pd.to_datetime(source['date'], errors='raise').dt.normalize()
    for name in missing:
        if name not in source and name.endswith('_1') and name[:-2] in source:
            values = pd.to_numeric(source[name[:-2]], errors='raise')
            if not values.dropna().isin([0, 1]).all():
                raise ValueError(f'Cannot derive binary ranked feature {name}')
            source[name] = values
    unavailable = set(missing) - set(source.columns)
    if unavailable:
        raise ValueError(f'Full feature source is missing: {sorted(unavailable)}')
    merged = frame.merge(source[keys + missing], on=keys, how='left',
                         validate='one_to_one', indicator='_feature_match', sort=False)
    if not merged['_feature_match'].eq('both').all():
        raise ValueError('Some split fights have no match in the full feature source')
    return merged.drop(columns='_feature_match')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str), encoding='utf-8')


def read_split(path, features):
    frame = pd.read_csv(path)
    required = ['date', 'winner']
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    frame['date'] = pd.to_datetime(frame['date'], errors='raise').dt.normalize()
    if frame['date'].isna().any():
        raise ValueError(f'{path}: missing dates')
    # Draws/no contests are not binary win/loss observations.
    frame = frame.loc[frame['winner'].isin([0, 1])].copy()
    frame['winner'] = frame['winner'].astype(int)
    frame = add_ranked_feature_columns(frame, features)
    if frame.empty:
        raise ValueError(f'{path}: no binary outcomes')
    return frame.sort_values('date', kind='stable').reset_index(drop=True)


def assert_chronological(earlier, later):
    if earlier['date'].max() >= later['date'].min():
        raise ValueError('Splits must be strictly chronological, with no shared event dates')


def run_stage(history, evaluation, features, output, *, time_limit=600,
              feature_selection=True, shuffle_sets=5,
              preset=PRESET, num_gpus=NUM_GPUS, predictor_class=None):
    assert_chronological(history, evaluation)
    if predictor_class is None:
        from autogluon.tabular import TabularPredictor
        predictor_class = TabularPredictor
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    columns = features + ['winner']
    write_json(output / 'run_config.json', dict(
        features=features, feature_selection=feature_selection,
        time_limit=time_limit, validation_strategy="autogluon_managed",
        preset=preset, num_gpus=num_gpus,
        auto_stack=AUTO_STACK, dynamic_stacking=DYNAMIC_STACKING,
        requested_stack_levels=NUM_STACK_LEVELS,
        train_rows=len(history), refit_full=False,
        evaluation_rows=len(evaluation),
        history_end=history.date.max(),
        evaluation_start=evaluation.date.min(), evaluation_end=evaluation.date.max(),
    ))
    predictor = predictor_class(
        label='winner', problem_type='binary', positive_class=1,
        eval_metric='log_loss', path=str(output / 'predictor'),
    ).fit(
        train_data=history[columns],
        presets=preset, num_gpus=num_gpus,
        auto_stack=AUTO_STACK, dynamic_stacking=DYNAMIC_STACKING,
        num_stack_levels=NUM_STACK_LEVELS,
        # Preserve the original ensemble even for presets that normally refit.
        refit_full=False, set_best_to_refit_full=False, save_bag_folds=True,
        feature_prune_kwargs={} if feature_selection else None,
        time_limit=time_limit,
    )
    # Keep the validation-selected original model, including its bagged children.
    model = predictor.model_best
    write_json(output / 'model_selection.json', dict(
        original_best=model, evaluation_model=model, refit_full=False,
    ))
    predictor.leaderboard(silent=True).to_csv(output / 'leaderboard.csv', index=False)
    # Model-specific transformed features include any accepted pruning; an
    # ensemble's own inputs may be model predictions. Preserve all model records.
    write_json(output / 'model_info.json', predictor.info())
    probabilities = predictor.predict_proba(evaluation[features], model=model)[1]
    y = evaluation['winner']
    metrics = dict(
        log_loss=float(log_loss(y, probabilities, labels=[0, 1])),
        brier_score=float(brier_score_loss(y, probabilities)),
        accuracy=float(accuracy_score(y, probabilities >= .5)),
        roc_auc=float(roc_auc_score(y, probabilities)) if y.nunique() == 2 else None,
    )
    write_json(output / 'metrics.json', metrics)
    predictions = evaluation.copy()
    predictions['proba_red'] = probabilities.to_numpy()
    predictions['predicted_winner'] = (probabilities.to_numpy() >= .5).astype(int)
    predictions.to_csv(output / 'predictions.csv', index=False)
    importance = predictor.feature_importance(
        data=evaluation[columns], model=model, features=features,
        num_shuffle_sets=shuffle_sets,
    )
    importance.to_csv(output / 'feature_importance.csv', index_label='feature')
    write_json(output / 'completion.json', dict(model=model, metrics=metrics))
    return importance


def load_run_data(train_set, eval_set, features):
    if train_set not in ('train', 'train+val') or eval_set not in ('val', 'test'):
        raise ValueError('Choose train/train+val for training and val/test for evaluation')
    if train_set == 'train+val' and eval_set == 'val':
        raise ValueError('Cannot evaluate on val when val is included in training; choose test')
    suffix = '' if ODDS == 'open' else f'_{ODDS}'
    history = read_split(Path(SPLIT_DIR) / f'train{suffix}.csv', features)
    if train_set == 'train+val':
        val = read_split(Path(SPLIT_DIR) / f'val{suffix}.csv', features)
        assert_chronological(history, val)
        history = pd.concat([history, val], ignore_index=True)
    evaluation = read_split(Path(SPLIT_DIR) / f'{eval_set}{suffix}.csv', features)
    assert_chronological(history, evaluation)
    return history, evaluation


def remove_previous_run(root, output_dir):
    """Remove only a resolved run directory strictly below the output directory."""
    root = Path(root)
    base = Path(output_dir).resolve()
    target = root.resolve()
    if target == base or not target.is_relative_to(base):
        raise ValueError(f'Refusing to overwrite outside the output directory: {target}')
    if root.is_symlink() or (hasattr(root, 'is_junction') and root.is_junction()):
        raise ValueError(f'Refusing to overwrite a linked run directory: {root}')
    if target.exists():
        if not target.is_dir():
            raise ValueError(f'Run path is not a directory: {target}')
        print(f'Replacing previous run: {target}')
        shutil.rmtree(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train one AutoGluon predictor on the selected split.')
    parser.add_argument('--quality', default=PRESET, choices=[
        'extreme_quality', 'best_quality', 'high_quality', 'good_quality', 'medium_quality'])
    parser.add_argument('--train-set', default=TRAIN_SET, choices=['train', 'train+val'])
    parser.add_argument('--eval-set', default=EVAL_SET, choices=['val', 'test'])
    args = parser.parse_args(argv)
    if ODDS not in ('open', 'close1', 'close2'):
        raise ValueError("ODDS must be 'open', 'close1', or 'close2'")

    features = (json.loads(Path(FEATURES_JSON).read_text(encoding='utf-8'))
                if FEATURES_JSON else list(dict.fromkeys(load_stat_features() + [f'proba_fair_{ODDS}_diff'])))
    if (not isinstance(features, list) or not features
            or not all(isinstance(f, str) for f in features)
            or len(set(features)) != len(features)):
        raise ValueError('Features must be a nonempty JSON list of unique column names')
    forbidden = {'winner', 'date', 'method', 'winner_name', 'performance_bonus_winner', 'fight_otn_bonus'}
    if forbidden.intersection(features):
        raise ValueError('Features contain an outcome or date column')
    history, evaluation = load_run_data(args.train_set, args.eval_set, features)
    run_name = f"{args.train_set.replace('+', '')}_{args.eval_set}"
    root = Path(OUTPUT_DIR) / ODDS / args.quality / run_name
    from ufc_betting.Models.AutoGluon.check_gpu import check_gpu
    gpu_report = check_gpu(expected_gpu=EXPECTED_GPU, num_gpus=NUM_GPUS)
    remove_previous_run(root, OUTPUT_DIR)
    run_stage(
        history, evaluation, features, root,
        time_limit=TIME_LIMIT,
        feature_selection=FEATURE_SELECTION, shuffle_sets=SHUFFLE_SETS,
        preset=args.quality, num_gpus=NUM_GPUS,
    )
    write_json(root / 'gpu_check.json', gpu_report)
    write_json(root / 'split_selection.json', dict(train_set=args.train_set, eval_set=args.eval_set))
    print(f'Results saved to {root}')


if __name__ == '__main__':
    main()
