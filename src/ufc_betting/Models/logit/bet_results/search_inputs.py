"""Verify that displayed prediction runs match the inputs used to fit Kelly policies."""
from pathlib import Path
import json

import pandas as pd

from ufc_betting.BettingStrategy.inputs.prediction_alignment import load_model_predictions


def verify_search_inputs(*, predictions_root, params_dir, probability_model='inference',
                         model_family='open_models', markets=('open', 'close1', 'close2')):
    if model_family not in ('open_models', 'market_models'):
        raise ValueError('Unknown model family')
    root, params = Path(predictions_root), Path(params_dir)
    metadata_path = root / 'metadata.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.is_file() else {}
    if metadata.get('status', 'complete') != 'complete':
        raise ValueError('Training run is unfinished. Wait for train_config.py to complete before displaying results.')
    rows = []
    keys = ['date', 'fighter_red', 'fighter_blue']
    for market in markets:
        model = 'open' if model_family == 'open_models' else market
        prediction = root / 'train' / model / probability_model / f'val_with_{market}.csv'
        snapshot = params / 'search_inputs' / f'val_with_{market}.csv'
        result_path = params / 'search_results' / f'{market}_search_results.pkl'
        policy = params / f'{market}.json'
        for path in (prediction, snapshot, result_path, policy):
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path}. Run logit/kelly_search_config.py before displaying this run.')
        result = pd.read_pickle(result_path)
        original = result.get('path_selection', {}).get('source_predictions')
        if (not original or Path(original).resolve() != prediction.resolve()
                or policy.stat().st_mtime_ns < snapshot.stat().st_mtime_ns):
            raise ValueError(f'{market}: Kelly policies were fitted from another prediction source or a search is unfinished. '
                             'Rerun logit/kelly_search_config.py and wait for completion.')
        expected, actual = load_model_predictions(prediction), load_model_predictions(snapshot)
        columns = keys + ['winner', 'proba_red', 'risk_red_proba', 'prediction_se']
        columns += [f'{prefix}_{odds}_{side}' for odds in dict.fromkeys(('open', market))
                    for prefix in ('dec', 'dec_fair') for side in ('red', 'blue')]
        try:
            pd.testing.assert_frame_equal(
                expected[columns].sort_values(keys).reset_index(drop=True),
                actual[columns].sort_values(keys).reset_index(drop=True),
                check_dtype=False, rtol=1e-12, atol=1e-12)
        except (AssertionError, KeyError) as error:
            raise ValueError(f'{market}: Kelly search inputs differ from the current predictions. '
                             'Rerun logit/kelly_search_config.py before displaying these results.') from error
        rows.append(dict(market=market, model_market=model, validation_predictions=len(expected),
                         input_features=len(metadata.get('features', {}).get(model, [])),
                         alpha=metadata.get('alphas', {}).get('train', {}).get(model),
                         trained_at_utc=metadata.get('created_at_utc'),
                         predictions=str(prediction.resolve()), policy=str(policy.resolve())))
    return pd.DataFrame(rows)
