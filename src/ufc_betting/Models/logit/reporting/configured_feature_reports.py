"""Display the live configured Logit features alongside their saved Lasso ranks."""
from pathlib import Path

import pandas as pd

from ufc_betting.config import config


def configured_feature_ranking(ranked_path, *, evaluation_market='open'):
    """Keep exactly config.open_feats; closing names describe inference only.

    Ranks describe the supplied pooled Lasso CSV, not genetic-search frequency.
    A binary raw feature can match its saved _1 encoded name. Missing ranks remain
    blank; they never cause a configured model feature to be removed.
    """
    if evaluation_market not in ('open', 'close1', 'close2'):
        raise ValueError('Choose open, close1, or close2')
    ranked = pd.read_csv(Path(ranked_path))
    required = {'feature', 'vanish_index', 'rank'}
    if not required <= set(ranked):
        raise ValueError(f'Lasso ranking needs columns: {sorted(required)}')
    if ranked.feature.duplicated().any():
        raise ValueError('Lasso ranking has duplicate feature names')
    lookup = ranked.set_index('feature')
    rows = []
    for position, feature in enumerate(config.open_feats, start=1):
        match = feature if feature in lookup.index else feature + '_1'
        found = match in lookup.index
        rows.append(dict(
            feature=feature, inference_feature=feature.replace('open', evaluation_market),
            configured_order=position, lasso_feature=match if found else pd.NA,
            vanish_index=lookup.loc[match, 'vanish_index'] if found else pd.NA,
            rank=lookup.loc[match, 'rank'] if found else pd.NA,
        ))
    table = pd.DataFrame(rows)
    for column in ('rank', 'vanish_index'):
        table[column] = pd.to_numeric(table[column], errors='raise').astype('Int64')
    return table.sort_values(['rank', 'configured_order'], na_position='last')
