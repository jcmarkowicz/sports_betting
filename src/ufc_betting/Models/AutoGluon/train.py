"""AutoGluon training workflow; edit and run the adjacent train_config.py."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

# Allow running this file directly without setting PYTHONPATH.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from ufc_betting.config import settings


SPLIT_DIR = settings.split_feats_dir


RANKED_FEATURES_PATH = settings.feature_selection_dir / 'ranked_features.csv'
FULL_FEATURES_PATH = settings.all_feats_dir / 'entire_odds_stats_2026-10-11.csv'


def latest_lasso_ranking(directory=None):
    """Find the newest saved Lasso ranking, including the legacy pooled export."""
    directory = Path(settings.feature_selection_dir if directory is None else directory)
    candidates = [directory / 'ranked_features.csv']
    lasso_dir = directory / 'lasso'
    if lasso_dir.is_dir():
        candidates.extend(lasso_dir.rglob('ranked_features.csv'))
    candidates = [path for path in candidates if path.is_file()]
    if not candidates:
        raise FileNotFoundError(f'No saved Lasso ranked_features.csv found under {directory}')
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, str(path))).resolve()


def load_stat_features(path=None, limit=None):
    """Keep every positive-vanish Lasso feature in its saved ranking order."""
    ranked = pd.read_csv(latest_lasso_ranking() if path is None else path)
    if not {'feature', 'vanish_index'}.issubset(ranked.columns):
        raise ValueError('Lasso ranking must contain feature and vanish_index columns')
    values = pd.to_numeric(ranked['vanish_index'], errors='raise')
    if values.isna().any() or not values.between(0, float('inf'), inclusive='left').all():
        raise ValueError('Lasso vanish_index values must be finite and nonnegative')
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError('Feature limit must be None or a positive integer')
    features = ranked.loc[values > 0, 'feature'].iloc[:limit]
    if (features.empty or features.isna().any() or features.duplicated().any()
            or not features.map(lambda name: isinstance(name, str) and bool(name.strip())).all()):
        raise ValueError('Qualifying Lasso features must be nonempty, nonmissing and unique')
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


def read_split(path, features, *, strict_features=False, include_void=False):
    frame = pd.read_csv(path)
    required = ['date', 'winner']
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    frame['date'] = pd.to_datetime(frame['date'], errors='raise').dt.normalize()
    if frame['date'].isna().any():
        raise ValueError(f'{path}: missing dates')
    # Draws/no contests are not binary win/loss observations.
    frame = frame.loc[frame['winner'].isin([0, 1, 2, 3] if include_void else [0, 1])].copy()
    frame['winner'] = frame['winner'].astype(int)
    if strict_features:
        # Existing rankings encode binary columns with a _1 suffix. Derive
        # these only from this regenerated split, never an older data source.
        for name in features:
            if name not in frame and name.endswith('_1') and name[:-2] in frame:
                values = pd.to_numeric(frame[name[:-2]], errors='raise')
                if not values.dropna().isin([0, 1]).all():
                    raise ValueError(f'Cannot derive binary regenerated feature {name}')
                frame[name] = values
        missing = set(features) - set(frame.columns)
        if missing:
            raise ValueError(f'{path}: missing regenerated features: {sorted(missing)}')
    else:
        frame = add_ranked_feature_columns(frame, features)
    if frame.empty:
        raise ValueError(f'{path}: no eligible outcomes')
    return frame.sort_values('date', kind='stable').reset_index(drop=True)


def assert_chronological(earlier, later):
    if earlier['date'].max() >= later['date'].min():
        raise ValueError('Splits must be strictly chronological, with no shared event dates')


def score_evaluation(evaluation, probabilities):
    """Score binary outcomes only; void fights still receive exported predictions."""
    scored = evaluation['winner'].isin([0, 1]).to_numpy()
    y = evaluation.loc[scored, 'winner']
    probabilities = probabilities.to_numpy()[scored]
    if y.empty:
        return dict(log_loss=None, brier_score=None, accuracy=None, roc_auc=None)
    return dict(
        log_loss=float(log_loss(y, probabilities, labels=[0, 1])),
        brier_score=float(brier_score_loss(y, probabilities)),
        accuracy=float(accuracy_score(y, probabilities >= .5)),
        roc_auc=float(roc_auc_score(y, probabilities)) if y.nunique() == 2 else None,
    )


def run_stage(history, evaluation, features, output, *, time_limit=600,
              feature_selection=True, shuffle_sets=5,
              preset='extreme_quality', num_gpus=1, predictor_class=None,
              compute_importance=True, auto_stack=True, dynamic_stacking=True,
              num_stack_levels=None, prediction_output=None):
    history = history.loc[history['winner'].isin([0, 1])].copy()
    if history.empty:
        raise ValueError('Training requires binary outcomes')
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
        auto_stack=auto_stack, dynamic_stacking=dynamic_stacking,
        requested_stack_levels=num_stack_levels,
        train_rows=len(history), refit_full=False,
        evaluation_rows=len(evaluation),
        evaluation_scored_rows=int(evaluation.winner.isin([0, 1]).sum()),
        history_end=history.date.max(),
        evaluation_start=evaluation.date.min(), evaluation_end=evaluation.date.max(),
        compute_importance=compute_importance,
    ))
    predictor = predictor_class(
        label='winner', problem_type='binary', positive_class=1,
        eval_metric='log_loss', path=str(output / 'predictor'),
    ).fit(
        train_data=history[columns],
        presets=preset, num_gpus=num_gpus,
        auto_stack=auto_stack, dynamic_stacking=dynamic_stacking,
        num_stack_levels=num_stack_levels,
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
    metrics = score_evaluation(evaluation, probabilities)
    write_json(output / 'metrics.json', metrics)
    predictions = evaluation.copy()
    predictions['proba_red'] = probabilities.to_numpy()
    predictions['predicted_winner'] = (probabilities.to_numpy() >= .5).astype(int)
    predictions.to_csv(output / 'predictions.csv', index=False)
    if prediction_output is not None:
        prediction_output = Path(prediction_output)
        prediction_output.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(prediction_output / 'predictions.csv', index=False)
    if not compute_importance or not evaluation.winner.isin([0, 1]).any():
        write_json(output / 'completion.json', dict(model=model, metrics=metrics,
                   feature_importance='skipped; fitting and feature selection unchanged'))
        return None
    importance = predictor.feature_importance(
        data=evaluation.loc[evaluation.winner.isin([0, 1]), columns], model=model, features=features,
        num_shuffle_sets=shuffle_sets,
    )
    importance.to_csv(output / 'feature_importance.csv', index_label='feature')
    write_json(output / 'completion.json', dict(model=model, metrics=metrics))
    return importance


def load_run_data(train_set, eval_set, features, odds=None, input_dir=None):
    if train_set not in ('train', 'train+val') or eval_set not in ('val', 'test'):
        raise ValueError('Choose train/train+val for training and val/test for evaluation')
    if train_set == 'train+val' and eval_set == 'val':
        raise ValueError('Cannot evaluate on val when val is included in training; choose test')
    odds = 'open' if odds is None else odds
    suffix = '' if odds == 'open' else f'_{odds}'
    split_dir = Path(input_dir) / 'splits' if input_dir else Path(SPLIT_DIR)
    kwargs = {'strict_features': True} if input_dir else {}
    history = read_split(split_dir / f'train{suffix}.csv', features, **kwargs)
    if train_set == 'train+val':
        val = read_split(split_dir / f'val{suffix}.csv', features, **kwargs)
        assert_chronological(history, val)
        history = pd.concat([history, val], ignore_index=True)
    evaluation = read_split(split_dir / f'{eval_set}{suffix}.csv', features, include_void=True, **kwargs)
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


def main(run_config=None, *, check_only=False):
    """Validate inputs, then train using the supplied dictionary."""
    defaults = {
        'output_dir': str(settings.data_dir / 'saved_models' / 'autogluon'),
        'prediction_output_dir': str(settings.reports_dir / 'model_predictions' / 'autogluon'),
        'odds': 'close1',              # 'open', 'close1', or 'close2'
        'train_set': 'train',          # 'train' or 'train+val'
        'eval_set': 'val',             # 'val' or 'test'; train+val requires test
        'quality': 'extreme_quality',
        'time_limit': None,            # Seconds per fit; None means no limit
        'feature_selection': True,
        'skip_importance': True,       # Skip only the post-training permutation report
        'shuffle_sets': 15,
        'auto_stack': True,
        'dynamic_stacking': True,
        'num_stack_levels': None,
        'num_gpus': 1,
        'expected_gpu': '4090',
        'ranked_features_path': None,  # None selects the latest saved Lasso ranking
        'ranked_features_dir': str(settings.feature_selection_dir),
        'features_json': None,         # Legacy explicit override; the config uses Lasso
        'input_dir': None,             # Regenerated features directory, with splits/ and feature lists
    }
    overrides = {} if run_config is None else run_config
    if not isinstance(overrides, dict):
        raise TypeError('Run settings must be a dictionary')
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise ValueError(f'Unknown run settings: {sorted(unknown)}')
    cfg = {**defaults, **overrides}
    if cfg['odds'] not in ('open', 'close1', 'close2'):
        raise ValueError("odds must be 'open', 'close1', or 'close2'")
    if cfg['quality'] not in ('extreme_quality', 'best_quality', 'high_quality',
                              'good_quality', 'medium_quality'):
        raise ValueError('Invalid quality preset')
    if cfg['time_limit'] is not None and cfg['time_limit'] <= 0:
        raise ValueError('time_limit must be positive or None')
    if cfg['shuffle_sets'] < 1:
        raise ValueError('shuffle_sets must be positive')
    for name in ('feature_selection', 'skip_importance', 'auto_stack', 'dynamic_stacking'):
        if not isinstance(cfg[name], bool):
            raise ValueError(f'{name} must be True or False')

    lasso_source = None
    if not cfg['features_json']:
        ranking = (Path(cfg['ranked_features_path']).resolve() if cfg['ranked_features_path']
                   else latest_lasso_ranking(cfg['ranked_features_dir']))
        cfg['ranked_features_path'] = str(ranking)
        lasso_source = dict(path=str(ranking), modified_time_ns=ranking.stat().st_mtime_ns,
                            sha256=hashlib.sha256(ranking.read_bytes()).hexdigest(),
                            filter='vanish_index > 0', feature_limit=None)
    features = (json.loads(Path(cfg['features_json']).read_text(encoding='utf-8'))
                if cfg['features_json'] else list(dict.fromkeys(
                    [f for f in load_stat_features(ranking)
                     if not any(m in f for m in ('open', 'close1', 'close2'))]
                    + ['proba_fair_open_diff']
                    + ([] if cfg['odds'] == 'open' else [f"proba_fair_{cfg['odds']}_diff"]))))
    if (not isinstance(features, list) or not features
            or not all(isinstance(f, str) for f in features)
            or len(set(features)) != len(features)):
        raise ValueError('Features must be a nonempty JSON list of unique column names')
    forbidden = {'winner', 'date', 'method', 'winner_name', 'performance_bonus_winner', 'fight_otn_bonus'}
    if forbidden.intersection(features):
        raise ValueError('Features contain an outcome or date column')
    input_kwargs = {'input_dir': cfg['input_dir']} if cfg['input_dir'] else {}
    history, evaluation = load_run_data(cfg['train_set'], cfg['eval_set'], features, odds=cfg['odds'], **input_kwargs)
    run_name = f"{cfg['train_set'].replace('+', '')}_{cfg['eval_set']}"
    model_output = Path(cfg['output_dir'])
    root = model_output / cfg['odds'] / cfg['quality'] / run_name
    prediction_output = Path(cfg['prediction_output_dir']) / cfg['odds'] / run_name
    selection = dict(features=features, feature_count=len(features), lasso_source=lasso_source,
                     market=cfg['odds'], train_set=cfg['train_set'], eval_set=cfg['eval_set'],
                     train_rows=len(history), evaluation_rows=len(evaluation),
                     train_start=str(history.date.min()), train_end=str(history.date.max()),
                     evaluation_start=str(evaluation.date.min()), evaluation_end=str(evaluation.date.max()),
                     model_output=str(root), prediction_output=str(prediction_output))
    print(f"Lasso ranking: {lasso_source['path']} (vanish_index > 0)" if lasso_source
          else f"Explicit feature override: {cfg['features_json']}")
    print(f"Features: {len(features)} | {cfg['train_set']}: {len(history)} rows "
          f"| {cfg['eval_set']}: {len(evaluation)} rows")
    print(f'Model output: {root}\nPrediction output: {prediction_output}')
    if check_only:
        print('Input check passed. No models fitted or files written.')
        return selection
    from ufc_betting.Models.AutoGluon.check_gpu import check_gpu
    gpu_report = check_gpu(expected_gpu=cfg['expected_gpu'], num_gpus=cfg['num_gpus'])
    remove_previous_run(root, model_output)
    run_stage(
        history, evaluation, features, root,
        time_limit=cfg['time_limit'],
        feature_selection=cfg['feature_selection'], shuffle_sets=cfg['shuffle_sets'],
        preset=cfg['quality'], num_gpus=cfg['num_gpus'],
        compute_importance=not cfg['skip_importance'],
        auto_stack=cfg['auto_stack'], dynamic_stacking=cfg['dynamic_stacking'],
        num_stack_levels=cfg['num_stack_levels'],
        prediction_output=prediction_output,
    )
    write_json(root / 'gpu_check.json', gpu_report)
    write_json(root / 'split_selection.json', dict(train_set=cfg['train_set'], eval_set=cfg['eval_set']))
    write_json(root / 'requested_settings.json', cfg)
    write_json(root / 'feature_selection.json', selection)
    write_json(prediction_output / 'training_metadata.json', dict(**selection, settings=cfg))
    print(f'Results saved to {root}')
    return selection


if __name__ == '__main__':
    from ufc_betting.Models.AutoGluon.train_config import main as configured_main
    configured_main()
