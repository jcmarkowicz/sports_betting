"""Build one shared odds predictor from three observations of each fight."""
import pandas as pd


MARKETS = ('open', 'close1', 'close2')
FIGHT_KEYS = ['date', 'fighter_red', 'fighter_blue']
ODDS_FEATURE = 'proba_fair_diff'
OPEN_ODDS_FEATURE = 'proba_fair_open_diff'


def stack_odds_observations(cohort, opening_features):
    """Return a stacked frame and predictor names for a single pooled model.

    Each settled fight contributes three rows with identical fight features and
    outcome. Only proba_fair_diff varies with the odds observation. odds_type is
    retained for reporting and is deliberately excluded from the predictors.
    Call separately on each split so all observations of a fight stay together.
    """
    opening_features = list(opening_features)
    if opening_features.count(OPEN_ODDS_FEATURE) != 1:
        raise ValueError('Opening features must contain proba_fair_open_diff once')
    fight_features = [name for name in opening_features if name != OPEN_ODDS_FEATURE]
    if len(set(opening_features)) != len(opening_features):
        raise ValueError('Predictor names must be unique')
    if any(name in {'odds_type', ODDS_FEATURE, 'winner', *FIGHT_KEYS}
           or any(market in name for market in MARKETS) for name in fight_features):
        raise ValueError('Additional predictors must be fight features, not market odds or metadata')
    columns = list(dict.fromkeys(FIGHT_KEYS + ['winner'] + fight_features))
    required = columns + [f'proba_fair_{market}_diff' for market in MARKETS]
    missing = set(required) - set(cohort.columns)
    if missing:
        raise ValueError(f'Missing pooled-model columns: {sorted(missing)}')
    settled = cohort.loc[cohort.winner.isin([0, 1])].copy()
    if settled.duplicated(FIGHT_KEYS).any():
        raise ValueError('Input cohort must have one row per fight before stacking odds')
    features = [ODDS_FEATURE if name == OPEN_ODDS_FEATURE else name
                for name in opening_features]
    blocks = []
    for market in MARKETS:
        block = settled[columns].copy()
        block[ODDS_FEATURE] = settled[f'proba_fair_{market}_diff']
        block['odds_type'] = market
        blocks.append(block)
    stacked = pd.concat(blocks, ignore_index=True)
    if stacked[features].isna().any().any():
        raise ValueError('Pooled predictors contain missing values')
    return stacked, features
