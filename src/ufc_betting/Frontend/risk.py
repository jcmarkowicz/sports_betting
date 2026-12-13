"""Build saved wager previews for independent Kelly and the selected policy."""
import numpy as np
import pandas as pd

from ufc_betting.Models.logit.reporting.fractional_kelly import allocate_fractional_kelly_card
from ufc_betting.UpcomingPicks.betting_pipeline import allocate_upcoming_bets
from .wagers import RISK_LEVELS

MONEYLINE_COLUMNS = ['Market', 'Fight', 'Choice fighter', 'American odds',
                     'Decimal odds', 'Win probability', 'Wager']
PARLAY_COLUMNS = ['Market', 'Selections', 'Decimal odds', 'Win probability', 'Wager']


def _tables(prediction, market, sides, moneyline_stakes, legs, parlay_stake, bankroll):
    red = np.asarray(sides) == 1
    choices = prediction.fighter_red.where(red, prediction.fighter_blue)
    probabilities = prediction.proba_red.where(red, 1 - prediction.proba_red)
    decimal = prediction[f'dec_{market}_red'].where(red, prediction[f'dec_{market}_blue'])
    moneylines = pd.DataFrame({'Market': market,
        'Fight': prediction.fighter_red + ' vs ' + prediction.fighter_blue,
        'Choice fighter': choices,
        'American odds': prediction[f'{market}_red'].where(red, prediction[f'{market}_blue']),
        'Decimal odds': decimal, 'Win probability': probabilities,
        'Wager': np.asarray(moneyline_stakes) * bankroll})[MONEYLINE_COLUMNS]
    tickets = []
    if len(legs) >= 2:
        tickets.append({'Market': market, 'Selections': ' + '.join(sorted(choices.iloc[legs])),
            'Decimal odds': float(decimal.iloc[legs].prod()),
            'Win probability': float(probabilities.iloc[legs].prod()),
            'Wager': float(parlay_stake * bankroll)})
    return moneylines, pd.DataFrame(tickets, columns=PARLAY_COLUMNS)


def _average(frames, columns):
    """Keep distinct selections, merging only identical bets across strategies."""
    populated = [frame for frame in frames if not frame.empty]
    if not populated:
        return pd.DataFrame(columns=columns)
    joined = pd.concat(populated, ignore_index=True)
    combined = joined.groupby([name for name in columns if name != 'Wager'],
                              as_index=False, sort=False, dropna=False).Wager.sum()
    combined['Wager'] /= 3.
    return combined[columns]


def risk_wager_tables(prediction, params, market, bankroll, multiplier):
    """Precompute all choices; the page only selects and rescales saved rows."""
    allocation = allocate_upcoming_bets(prediction, params, market)
    high = _tables(prediction, market, prediction.pred_winner.to_numpy(),
        allocation['moneyline_stakes'][0] * multiplier,
        allocation['legs'][0] if len(prediction) >= 2 else [],
        float(allocation['parlay_stakes'][0] * allocation['multiplier'][0]) * multiplier, bankroll)
    profiles = {}
    for level, fraction in [('Low', .25), ('Medium', .5)]:
        independent = allocate_fractional_kelly_card(prediction, market=market, fraction=fraction)
        profiles[level] = _tables(independent['frame'], market, independent['sides'],
            independent['moneyline_stakes'], independent['legs'], independent['parlay_stake'], bankroll)
    profiles['High'] = high
    profiles['Average'] = tuple(_average([profiles[level][part] for level in ('Low', 'Medium', 'High')], columns)
        for part, columns in enumerate((MONEYLINE_COLUMNS, PARLAY_COLUMNS)))
    tables = []
    for part, columns in enumerate((MONEYLINE_COLUMNS, PARLAY_COLUMNS)):
        populated = [profiles[level][part].assign(**{'Risk tolerance': level})
                     for level in RISK_LEVELS if not profiles[level][part].empty]
        tables.append(pd.concat(populated, ignore_index=True) if populated
                      else pd.DataFrame(columns=[*columns, 'Risk tolerance']))
    return tuple(tables)
