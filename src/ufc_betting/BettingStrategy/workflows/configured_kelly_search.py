"""Run explicitly selected betting searches against existing recorded-price paths."""
from pathlib import Path
import runpy

import pandas as pd

from ufc_betting.BettingStrategy.inputs.prediction_alignment import (
    load_model_predictions, validate_date_window, attach_path_predictions, validate_event_alignment,
)
from ufc_betting.BettingStrategy.paths.compact_paths import CompactPaths
from ufc_betting.BettingStrategy.paths.sampled_paths import load_sampled_paths


def validate_search_source(paths_path, predictions, market, start, stop, *,
                           skip_missing_predictions=False):
    """Check the full source cohort, including donors absent from selected paths."""
    paths_path = Path(paths_path)
    if paths_path.is_dir():
        with CompactPaths(paths_path) as saved:
            window = saved.metadata.get('split_window')
            if window and (pd.Timestamp(window['start_date']) != pd.Timestamp(start)
                           or pd.Timestamp(window['stop_date']) != pd.Timestamp(stop)):
                raise ValueError('Saved path split_window does not match the configured date window')
            source = saved.source.copy()
            source.attrs['generation'] = saved.metadata['generation']
        source['date'] = pd.to_datetime(source.date, errors='raise').dt.normalize().astype('datetime64[ns]')
        source['source_date'] = source['date']
        if 'event_name' in source:
            source['source_event_name'] = source['event_name']
        aligned_source = source
        if skip_missing_predictions:
            keys = ['date', 'fighter_red', 'fighter_blue']
            prediction_keys = predictions[keys].copy()
            prediction_keys['date'] = pd.to_datetime(prediction_keys.date, errors='raise').dt.normalize().astype('datetime64[ns]')
            aligned_source = source.loc[pd.MultiIndex.from_frame(source[keys]).isin(
                pd.MultiIndex.from_frame(prediction_keys))]
        validate_event_alignment(aligned_source, predictions, require_all_events=True)
        # A temporary view of every original card for coverage validation only;
        # saved donor arrays and the paths used in optimization are untouched.
        source['sampled_event_id'] = pd.factorize(source['date'])[0]
        frames = [source]
    else:
        frames = load_sampled_paths(paths_path)
    for frame in frames:
        validate_date_window(frame, start, stop, date_column='source_date', label='Path donors')
    # Also verifies full fight coverage, outcomes and quoted prices. Never filters.
    attach_path_predictions(frames, predictions, odds_type=market,
                            skip_missing_predictions=skip_missing_predictions)


def run_configured_search(config):
    """Fit Kelly policies for listed model predictions, not the prediction models."""
    from ufc_betting.BettingStrategy.workflows.run_kelly_search import run_search
    start, stop = config['start_date'], config['stop_date']
    searches = config['searches']
    if not searches:
        raise ValueError('Select at least one search')
    prepared, names, policies = [], set(), set()
    for search in searches:
        name, market = search['name'], search['market']
        if name in names:
            raise ValueError(f'Duplicate search name: {name}')
        names.add(name)
        if market not in ('open', 'close1', 'close2'):
            raise ValueError(f'Invalid market: {market}')
        paths = Path(search.get('paths_path', config['paths_path']))
        params = Path(search['params_dir'])
        policy = (params / f'{market}.json').resolve()
        if policy in policies:
            raise ValueError(f'Searches would overwrite the same policy: {policy}')
        opening = Path(search.get('opening_params_path', params / 'open.json'))
        if market != 'open' and not opening.is_file() and opening.resolve() not in policies:
            raise FileNotFoundError(f'Place the opening search first or supply an existing policy: {opening}')
        frame = load_model_predictions(
            search['predictions_path'], column_map=search.get('column_map'),
            standard_error=search.get('standard_error'), start_date=start, stop_date=stop)
        validate_search_source(paths, frame, market, start, stop,
                               skip_missing_predictions=config.get('skip_missing_predictions', False))
        prepared.append((search, frame, paths, params, opening))
        policies.add(policy)

    # No search or output writes until every selected model passes alignment.
    results = {}
    for search, frame, paths, params, opening in prepared:
        prediction_path = params / 'search_inputs' / f"val_with_{search['market']}.csv"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(prediction_path, index=False)
        results[search['name']] = run_search(
            search_market=search['market'], predictions_path=prediction_path,
            paths_path=paths, params_dir=params, opening_params_path=opening,
            n_trials=config['n_trials'], n_paths=config['n_paths'],
            seed=config['seed'], initial_bankroll=config['initial_bankroll'],
            skip_missing_predictions=config.get('skip_missing_predictions', False),
            **config.get('score_kwargs', {}),
        )
        result = results[search['name']]
        result['path_selection'].update(
            model_name=search['name'], split=config['split'],
            start_date=str(start), stop_date=str(stop), stop_date_exclusive=True,
            source_predictions=str(Path(search['predictions_path']).resolve()))
        pd.to_pickle(result, params / 'search_results' / f"{search['market']}_search_results.pkl")
    return results


def run_config_file(path):
    """Read a trusted local Python config defining run_config."""
    config = runpy.run_path(str(path))['run_config']
    return run_configured_search(config)
