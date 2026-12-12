"""Read saved genetic candidates and winners into selection-frequency tables."""
from collections import Counter
import json
import math
from numbers import Real
from pathlib import Path

import pandas as pd


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'Incomplete or invalid saved JSON: {path}. '
                         'If a search is writing this period, rerun after it finishes saving.') from exc


def load_selection_tables(run_dir, *, top_rate=.10, expected_market=None):
    """Return four feature-indexed tables from completed saved search periods.

    selection_rate counts a feature once per finite-fitness candidate, divided
    by all such candidates across periods. top_candidate_rate uses the top
    ceil(top_rate * candidates) within each period and divides by the number of
    top candidates, not the total number of feature occurrences. Winner counts
    use winner.json. Period rates divide by completed periods with valid saved
    candidates. Mandatory features are omitted because they are always required.
    """
    if not isinstance(top_rate, Real) or isinstance(top_rate, bool) or not 0 < top_rate <= 1:
        raise ValueError('top_rate must be greater than zero and at most one')
    root = Path(run_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'Genetic search results folder does not exist: {root}')
    config_path = root / 'run_config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'Missing saved search configuration: {config_path}')
    config = _read_json(config_path)
    market = config.get('evaluation_market') or config.get('config', {}).get('evaluation_market')
    if market is None:
        # Older opening runs predate the explicit evaluation-market field.
        odds = config.get('offered_odds_cols')
        market = next((name for name in ('open', 'close1', 'close2')
                       if odds == [f'dec_{name}_red', f'dec_{name}_blue']), None)
    if expected_market is not None and market != expected_market:
        raise ValueError(f'Expected {expected_market} results, but {root} records evaluation market {market}')
    mandatory = set(config.get('mandatory_features', []))
    features = set(config.get('optional_features', [])) - mandatory
    selected, top_selected, winners = Counter(), Counter(), Counter()
    candidate_count = top_count = 0
    periods = []
    for path in sorted(root.glob('*/candidates.json')):
        winner_path = path.parent / 'winner.json'
        if not winner_path.is_file():
            continue
        candidates = _read_json(path)
        valid = [row for row in candidates
                 if isinstance(row.get('fitness'), Real) and not isinstance(row['fitness'], bool)
                 and math.isfinite(row['fitness'])]
        if not valid:
            continue
        valid.sort(key=lambda row: row['fitness'], reverse=True)
        top_n = max(1, math.ceil(top_rate * len(valid)))
        for rank, row in enumerate(valid):
            included = set(row.get('features', [])) - mandatory
            features.update(included)
            selected.update(included)
            if rank < top_n:
                top_selected.update(included)
        winning_features = set(_read_json(winner_path).get('features', [])) - mandatory
        features.update(winning_features)
        winners.update(winning_features)
        candidate_count += len(valid)
        top_count += top_n
        periods.append(path.parent.name)
    if not periods:
        raise ValueError(f'No completed periods with valid candidates and winner.json found in {root}')
    summary = pd.DataFrame([
        dict(feature=feature, selection_rate=selected[feature] / candidate_count,
             top_candidate_rate=top_selected[feature] / top_count,
             periods_selected=winners[feature], period_selection_rate=winners[feature] / len(periods))
        for feature in sorted(features)
    ], columns=['feature', 'selection_rate', 'top_candidate_rate', 'periods_selected',
                'period_selection_rate']).set_index('feature')
    tables = {}
    for column in summary.columns:
        table = summary[[column]].sort_values(column, ascending=False, kind='stable')
        table.attrs.update(run_dir=str(root), evaluation_market=market,
                           completed_periods=len(periods), valid_candidates=candidate_count,
                           top_candidates=top_count, top_rate=top_rate)
        tables[column] = table
    return tables
