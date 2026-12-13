"""Model/market comparisons on identical fights and wager accuracy summaries."""
import numpy as np
import pandas as pd


def comparison_frames(frame, market):
    red = pd.to_numeric(frame[f'dec_fair_{market}_red'], errors='coerce')
    blue = pd.to_numeric(frame[f'dec_fair_{market}_blue'], errors='coerce')
    valid = (frame.winner.isin([0, 1]) & frame.proba_red.between(0, 1)
             & np.isfinite(red) & np.isfinite(blue) & red.gt(1) & blue.gt(1))
    model = frame.loc[valid].copy()
    vegas = model.copy()
    vegas['proba_red'] = (1 / red.loc[valid]) / (1 / red.loc[valid] + 1 / blue.loc[valid])
    vegas['pred_winner'] = vegas.proba_red.ge(.5).astype(int)
    return model, vegas


def live_accuracy_table(predictions, moneylines, parlays, market):
    from ufc_betting.Models.logit.training.lr_workflow import score_predictions

    model, vegas = comparison_frames(predictions, market)
    scores = score_predictions(model)
    vegas_scores = score_predictions(vegas)
    keys = ['date', 'fighter_red', 'fighter_blue']
    bets = moneylines.loc[moneylines.winner.isin([0, 1]) & moneylines.choice_fstar.gt(0),
                          keys + ['winner', 'pred_winner']].copy()
    american = [f'{market}_{side}' for side in ('red', 'blue')]
    has_american = set(american).issubset(predictions.columns)
    prices = american if has_american else [f'dec_{market}_{side}' for side in ('red', 'blue')]
    bets = bets.merge(predictions[keys + prices], on=keys, validate='one_to_one')
    selected_price = bets[prices[0]].where(bets.pred_winner.eq(1), bets[prices[1]])
    favorite = selected_price.lt(0 if has_american else 2)
    underdog = selected_price.gt(0) if has_american else selected_price.ge(2)
    correct = bets.pred_winner.eq(bets.winner)
    tickets = parlays.groupby('date').fstar_parlay.first() if not parlays.empty else pd.Series(dtype=float)
    payout = moneylines.groupby('date').parlay_net_odds.first().reindex(tickets.index)
    payout = payout.loc[tickets.gt(0) & payout.notna() & payout.ne(0)]
    return pd.DataFrame([{
        'Model accuracy (%)': 100 * scores['accuracy'],
        'Vegas accuracy (%)': 100 * vegas_scores['accuracy'],
        'Wager accuracy (%)': 100 * correct.mean(),
        'Favorite wager accuracy (%)': 100 * correct.loc[favorite].mean(),
        'Underdog wager accuracy (%)': 100 * correct.loc[underdog].mean(),
        'Parlay accuracy (%)': 100 * payout.gt(0).mean(),
        'Brier score': scores['brier'],
        'ROC AUC': scores['roc_auc'],
    }])
