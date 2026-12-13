"""Independent fractional-Kelly singles/parlays and shared-bankroll attribution."""
from numbers import Real

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd


def _kelly_choices(probability, odds):
    probability, odds = np.asarray(probability, float), np.asarray(odds, float)
    if probability.ndim != 1 or not len(probability) or odds.shape != (len(probability), 2):
        raise ValueError('Supply one probability and two decimal prices per fight')
    if not np.isfinite(odds).all() or (odds <= 1).any():
        raise ValueError('Decimal prices must be finite and greater than one')
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError('Model probabilities must be finite values between zero and one')
    sides = (probability * odds[:, 0] - 1 >= (1 - probability) * odds[:, 1] - 1).astype(int)
    chosen_p = np.where(sides == 1, probability, 1 - probability)
    chosen_odds = np.where(sides == 1, odds[:, 0], odds[:, 1])
    edges = chosen_p * chosen_odds - 1
    return sides, chosen_p, chosen_odds, edges, np.clip(edges / (chosen_odds - 1), 0, 1)


def _kelly_parlay(probability, odds, edges, parlay_legs):
    eligible = np.flatnonzero(edges > 0)
    legs = eligible[np.argsort(-edges[eligible], kind='stable')][:parlay_legs]
    if len(legs) < parlay_legs:
        return np.array([], dtype=int), np.nan, np.nan, 0.
    ticket_p, ticket_odds = float(np.prod(probability[legs])), float(np.prod(odds[legs]))
    if not np.isfinite(ticket_odds):
        raise ValueError('Parlay decimal odds exceed the supported numeric range')
    stake = float(np.clip((ticket_p * ticket_odds - 1) / (ticket_odds - 1), 0, 1))
    return legs, ticket_p, ticket_odds, stake


def _fractional_weight(fraction, full_stake):
    if (not isinstance(fraction, Real) or isinstance(fraction, bool)
            or not np.isfinite(fraction) or not 0 < fraction <= 1):
        raise ValueError('Kelly fraction must be finite and in (0, 1]')
    return fraction * min(1., 1 / (fraction * full_stake)) if full_stake > 0 else fraction


def allocate_fractional_kelly_card(frame, *, market, fraction, parlay_legs=2):
    """Outcome-free allocations using exactly the independent historical rules."""
    if market not in ('open', 'close1', 'close2'):
        raise ValueError('market must be open, close1, or close2')
    if not isinstance(parlay_legs, int) or isinstance(parlay_legs, bool) or parlay_legs < 2:
        raise ValueError('parlay_legs must be an integer of at least two')
    keys = ['date', 'fighter_red', 'fighter_blue']
    data = frame.copy()
    data['date'] = pd.to_datetime(data.date, errors='raise').dt.normalize()
    if data.empty or data.date.nunique() != 1 or data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError('Supply one nonempty card with unique, nonmissing fight identities')
    data = data.sort_values(keys, kind='stable').reset_index(drop=True)
    sides, probability, odds, edges, stakes = _kelly_choices(data.proba_red,
        data[[f'dec_{market}_red', f'dec_{market}_blue']])
    legs, ticket_p, ticket_odds, ticket_stake = _kelly_parlay(probability, odds, edges, parlay_legs)
    weight = _fractional_weight(fraction, float(stakes.sum()) + ticket_stake)
    return dict(frame=data, sides=sides, moneyline_stakes=weight * stakes,
        legs=legs, parlay_stake=weight * ticket_stake,
        parlay_probability=ticket_p, parlay_decimal_odds=ticket_odds)


def simulate_fractional_kelly_with_parlays(frame, *, market, fractions, initial_bankroll=500., parlay_legs=2):
    """Size singles and one highest-positive-EV parlay per event using Kelly.

    Each side is chosen by larger expected profit. Parlay probability is the
    product of leg probabilities. Individual fractional Kelly stakes share the
    pre-event bankroll; if total stakes exceed it, scale all stakes proportionally.
    Draws/NCs refund singles and any void leg refunds the parlay. Contributions
    are actual dollar P&L from this common bankroll, not separate bankroll paths.
    No uncertainty, drawdown policy, decay, manual allocation, or refit is used.
    """
    if market not in ('open', 'close1', 'close2'):
        raise ValueError('market must be open, close1, or close2')
    fractions = tuple(fractions)
    if (not fractions or len(set(fractions)) != len(fractions)
            or any(not isinstance(value, Real) or isinstance(value, bool)
                   or not np.isfinite(value) or not 0 < value <= 1 for value in fractions)):
        raise ValueError('fractions must be unique finite values in (0, 1]')
    if not np.isfinite(initial_bankroll) or initial_bankroll <= 0:
        raise ValueError('initial_bankroll must be positive and finite')
    if not isinstance(parlay_legs, int) or isinstance(parlay_legs, bool) or parlay_legs < 2:
        raise ValueError('parlay_legs must be an integer of at least two')
    required = ['date', 'fighter_red', 'fighter_blue', 'winner', 'proba_red',
                f'dec_{market}_red', f'dec_{market}_blue']
    missing = set(required) - set(frame)
    if missing:
        raise ValueError(f'Missing fractional-Kelly columns: {sorted(missing)}')
    data = frame[required].copy()
    data['date'] = pd.to_datetime(data.date, errors='raise').dt.normalize()
    keys = ['date', 'fighter_red', 'fighter_blue']
    if data.empty or data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError('Supply nonempty predictions with unique, nonmissing fight identities')
    data = data.sort_values(keys, kind='stable').reset_index(drop=True)
    odds = data[[f'dec_{market}_red', f'dec_{market}_blue']].to_numpy(float)
    probability = data.proba_red.to_numpy(float)
    outcomes = data.winner.to_numpy(float)
    if not np.isfinite(odds).all() or (odds <= 1).any():
        raise ValueError('Decimal prices must be finite and greater than one')
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError('Model probabilities must be finite values between zero and one')
    if not np.isin(outcomes, [0, 1, 2, 3]).all():
        raise ValueError('Historical outcomes must be 0/1 or 2/3 for void fights')
    sides, chosen_p, chosen_odds, edges, full_stakes = _kelly_choices(probability, odds)
    unit_profit = np.where(np.isin(outcomes, [2, 3]), 0.,
                           np.where(sides == outcomes, chosen_odds - 1, -1.))
    events = []
    for date, group in data.groupby('date', sort=True):
        ids = group.index.to_numpy()
        local_legs, parlay_probability, parlay_odds, parlay_stake = _kelly_parlay(
            chosen_p[ids], chosen_odds[ids], edges[ids], parlay_legs)
        legs = ids[local_legs]
        parlay_profit = 0.
        parlay_settled = False
        if len(legs) == parlay_legs:
            if np.isin(outcomes[legs], [2, 3]).any():
                parlay_unit = 0.
            else:
                parlay_unit = parlay_odds - 1 if (sides[legs] == outcomes[legs]).all() else -1.
                parlay_settled = True
            parlay_profit = parlay_stake * parlay_unit
        events.append(dict(date=date, moneyline_full_stake=float(full_stakes[ids].sum()),
            moneyline_full_profit=float(np.dot(full_stakes[ids], unit_profit[ids])),
            parlay_full_stake=parlay_stake, parlay_full_profit=parlay_profit,
            moneyline_bets=int((full_stakes[ids] > 0).sum()),
            settled_moneyline_bets=int(((full_stakes[ids] > 0) & np.isin(outcomes[ids], [0, 1])).sum()),
            settled_parlay_bet=bool(parlay_stake > 0 and parlay_settled),
            parlay_probability=parlay_probability, parlay_decimal_odds=parlay_odds))
    paths = {}
    for fraction in fractions:
        bankroll = float(initial_bankroll)
        moneyline_cumulative = parlay_cumulative = 0.
        rows = []
        for event in events:
            weight = _fractional_weight(fraction, event['moneyline_full_stake'] + event['parlay_full_stake'])
            before = bankroll
            moneyline_stake = before * weight * event['moneyline_full_stake']
            parlay_stake = before * weight * event['parlay_full_stake']
            moneyline_profit = before * weight * event['moneyline_full_profit']
            parlay_profit = before * weight * event['parlay_full_profit']
            bankroll = max(0., before + moneyline_profit + parlay_profit)
            moneyline_cumulative += moneyline_profit
            parlay_cumulative += parlay_profit
            rows.append(dict(date=event['date'], bankroll_before=before, bankroll=bankroll,
                moneyline_stake=moneyline_stake, parlay_stake=parlay_stake,
                exposure_fraction=weight * (event['moneyline_full_stake'] + event['parlay_full_stake']),
                moneyline_profit=moneyline_profit, parlay_profit=parlay_profit,
                moneyline_return_fraction=weight * event['moneyline_full_profit'],
                parlay_return_fraction=weight * event['parlay_full_profit'],
                moneyline_contribution=moneyline_cumulative, parlay_contribution=parlay_cumulative,
                moneyline_bets=event['moneyline_bets'] if before > 0 else 0,
                settled_moneyline_bets=event['settled_moneyline_bets'] if before > 0 else 0,
                settled_parlay_bets=int(event['settled_parlay_bet'] and before > 0),
                planned_settled_moneyline_bets=event['settled_moneyline_bets'],
                planned_settled_parlay_bets=int(event['settled_parlay_bet']),
                parlay_bets=int(parlay_stake > 0),
                parlay_probability=event['parlay_probability'], parlay_decimal_odds=event['parlay_decimal_odds']))
        path = pd.DataFrame(rows).set_index('date')
        np.testing.assert_allclose(path.bankroll,
            initial_bankroll + path.moneyline_contribution + path.parlay_contribution, rtol=1e-12, atol=1e-9)
        paths[fraction] = path
    return paths


def plot_fractional_kelly_with_parlays(predictions, *, markets, splits, fractions, initial_bankroll=500., parlay_legs=2):
    """Plot combined dollars and the two actual cumulative profit contributions."""
    markets, splits, fractions = tuple(markets), tuple(splits), tuple(fractions)
    if not markets or not splits:
        raise ValueError('Select at least one market and split')
    paths = {split: {} for split in splits}
    for market in markets:
        fig, axes = plt.subplots(len(splits), 3, figsize=(18, 5 * len(splits)),
                                 squeeze=False, constrained_layout=True)
        for row, split in enumerate(splits):
            result = simulate_fractional_kelly_with_parlays(predictions[market][split],
                market=market, fractions=fractions, initial_bankroll=initial_bankroll,
                parlay_legs=parlay_legs)
            paths[split][market] = result
            for fraction, path in result.items():
                dates = pd.DatetimeIndex([path.index.min() - pd.Timedelta(days=1), *path.index])
                for col, (column, start) in enumerate([
                    ('bankroll', initial_bankroll), ('moneyline_contribution', 0.), ('parlay_contribution', 0.)]):
                    values = np.r_[start, path[column].to_numpy()]
                    amount = f'${abs(values[-1]):,.0f}'
                    if values[-1] < 0:
                        amount = '-' + amount
                    axes[row, col].plot(dates, values, label=f'{fraction:.0%} Kelly: {amount}', lw=1.8)
            for col, title in enumerate(['Combined bankroll', 'Moneyline profit contribution', 'Parlay profit contribution']):
                ax = axes[row, col]
                ax.axhline(initial_bankroll if col == 0 else 0., color='gray', ls='--', lw=1)
                ax.set(title=f'{split}: {market} - {title}', ylabel='Bankroll ($)' if col == 0 else 'Cumulative profit ($)',
                       xlabel='Event date')
                ax.grid(alpha=.25)
                ax.legend(fontsize=8)
                locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
                ax.xaxis.set_major_locator(locator)
                ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
                ax.tick_params(axis='x', labelsize=8)
        fig.suptitle(f'Independent fractional Kelly with {parlay_legs}-leg parlays - one shared bankroll')
        plt.show()
    return paths
