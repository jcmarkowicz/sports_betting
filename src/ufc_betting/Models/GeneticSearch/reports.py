"""Post-search diagnostics; none of these values enter genetic fitness."""
import numpy as np
import pandas as pd
from .workflow import binary_log_loss


def write_reports(predictions, selections, features, root, date_col, target_col,
                  market_col, odds_cols):
    metrics = []
    for period, group in [('pooled', predictions), *list(predictions.groupby('outer_period'))]:
        row = dict(period=period, fights=len(group), events=group[date_col].nunique(),
                   model_log_loss=binary_log_loss(group[target_col], group.proba_red))
        if market_col:
            row['market_log_loss'] = binary_log_loss(group[target_col], group[market_col])
            row['log_loss_improvement'] = row['market_log_loss'] - row['model_log_loss']
        metrics.append(row)
    pd.DataFrame(metrics).to_csv(root / 'metrics.csv', index=False)
    stability = []
    for feature in features:
        included, survived, positive, negative = 0, 0, 0, 0
        for selection in selections:
            if feature not in selection['features']:
                continue
            included += 1
            # One-hot columns use feature_category names in the existing encoder.
            values = [v for k, v in selection['coefficients'].items()
                      if k == feature or k.startswith(feature + '_')]
            survived += int(any(abs(v) > 1e-8 for v in values))
            positive += int(any(v > 1e-8 for v in values))
            negative += int(any(v < -1e-8 for v in values))
        stability.append(dict(feature=feature, outer_searches=len(selections),
                              included=included, survived=survived,
                              inclusion_frequency=included / len(selections),
                              survival_frequency=survived / len(selections),
                              fits_with_positive_coefficient=positive,
                              fits_with_negative_coefficient=negative))
    pd.DataFrame(stability).to_csv(root / 'feature_stability.csv', index=False)
    pd.DataFrame([dict(period=s['period'], features='|'.join(s['features']))
                  for s in selections]).to_csv(root / 'selected_combinations.csv', index=False)

    if market_col:
        edges = predictions.copy()
        red = edges.proba_red >= edges[market_col]
        edges['choice_probability'] = np.where(red, edges.proba_red, 1 - edges.proba_red)
        edges['market_probability'] = np.where(red, edges[market_col], 1 - edges[market_col])
        edges['choice_outcome'] = np.where(red, edges[target_col], 1 - edges[target_col])
        edges['edge'] = edges.choice_probability - edges.market_probability
        edges['edge_band'] = pd.cut(edges.edge, [-1e-12, .05, .10, .15, 1],
                                   labels=['0-5pp', '5-10pp', '10-15pp', '15pp+'])
        # This report concerns all positive-disagreement sides, not placed bets.
        edges = edges.loc[edges.edge > 0]
        rows = []
        for (period, band), g in edges.groupby(['outer_period', 'edge_band'], observed=True):
            rows.append(dict(period=period, edge_band=band, fights=len(g),
                             events=g[date_col].nunique(), predicted=g.choice_probability.mean(),
                             market=g.market_probability.mean(), actual=g.choice_outcome.mean(),
                             overstatement=(g.choice_probability - g.choice_outcome).mean()))
        pd.DataFrame(rows, columns=['period', 'edge_band', 'fights', 'events', 'predicted',
                                   'market', 'actual', 'overstatement']).to_csv(
                                       root / 'edge_reliability.csv', index=False)
    if odds_cols:
        bets = predictions.copy()
        p = bets.proba_red.to_numpy()
        dr, db = (bets[c].to_numpy(dtype=float) for c in odds_cols)
        red = p * dr - 1 >= (1 - p) * db - 1
        chosen_p, odds = np.where(red, p, 1 - p), np.where(red, dr, db)
        outcome = np.where(red, bets[target_col], 1 - bets[target_col])
        raw = np.minimum(.01, .25 * np.maximum(0, (chosen_p * odds - 1) / (odds - 1)))
        bets['raw_fraction'] = raw
        total = bets.groupby(date_col).raw_fraction.transform('sum').to_numpy()
        fraction = raw * np.minimum(1, .05 / np.maximum(total, 1e-15))
        bets['stake_fraction'] = fraction
        bets['return_fraction'] = fraction * np.where(outcome == 1, odds - 1, -1)
        bets['chosen_red'] = red
        bets['chosen_probability'] = chosen_p
        bets['chosen_odds'] = odds
        bets.to_csv(root / 'fixed_policy_bets.csv', index=False)
        events = bets.groupby(date_col).agg(return_fraction=('return_fraction', 'sum'),
                                           exposure=('stake_fraction', 'sum')).reset_index()
        events['log_growth'] = np.log1p(events.return_fraction)
        events['wealth_multiple'] = np.cumprod(1 + events.return_fraction)
        peaks = np.maximum(1, events.wealth_multiple.cummax())
        events['drawdown'] = 1 - events.wealth_multiple / peaks
        events.to_csv(root / 'fixed_policy_events.csv', index=False)
