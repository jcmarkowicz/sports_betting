"""Live-only dollar comparisons and statistics, calculated during report builds."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

COLORS = ('#5DADE2', '#79D7BE', '#E8BE69', '#B294EC', '#EC94AC', '#BCD581')


def live_theme(figure):
    """Keep a slate chart surface visible against the darker Streamlit page."""
    figure.update_layout(template='none', paper_bgcolor='#131C2C', plot_bgcolor='#1C2A3D',
                         font=dict(color='#D9E4F2'), hoverlabel=dict(bgcolor='#26364C', font_color='#F1F5F9'))
    figure.update_xaxes(showgrid=True, gridcolor='rgba(148,163,184,0.14)', zeroline=False)
    figure.update_yaxes(showgrid=True, gridcolor='rgba(148,163,184,0.14)', zeroline=False)
    for annotation in figure.layout.annotations or ():
        annotation.font.color = '#D9E4F2'
        if annotation.bgcolor:
            annotation.bgcolor = '#26364C'
    return figure


def policy_path(events, moneylines, parlays):
    """Adapt a saved-policy path, retaining its exact dollar results."""
    indexed = events.copy().set_index('date').sort_index()
    path = pd.DataFrame(index=indexed.index)
    path['bankroll'] = indexed.bankroll_postevent
    path['moneyline_profit'] = indexed.event_payout_money_line
    path['parlay_profit'] = indexed.parlay_net
    path['bankroll_before'] = path.bankroll - path.moneyline_profit - path.parlay_profit
    path['moneyline_contribution'] = path.moneyline_profit.cumsum()
    path['parlay_contribution'] = path.parlay_profit.cumsum()
    singles = moneylines.choice_fstar.gt(0) & moneylines.winner.isin([0, 1])
    path['settled_moneyline_bets'] = singles.groupby(moneylines.date).sum().reindex(path.index, fill_value=0)
    path['moneyline_return_fraction'] = (moneylines.choice_fstar * moneylines.net_odds).groupby(
        moneylines.date).sum().reindex(path.index, fill_value=0.)
    if 'fstar_parlay' in parlays and not parlays.empty:
        tickets = parlays.assign(date=pd.to_datetime(parlays.date)).groupby('date').fstar_parlay.first()
        unit_profit = moneylines.groupby('date').parlay_net_odds.first()
        active = tickets.gt(0) & unit_profit.notna() & unit_profit.ne(0)
        path['settled_parlay_bets'] = active.reindex(path.index, fill_value=False).astype(int)
        path['parlay_return_fraction'] = (tickets * unit_profit).reindex(path.index, fill_value=0.).fillna(0.)
    else:
        path['settled_parlay_bets'] = 0
        path['parlay_return_fraction'] = 0.
    for component in ('moneyline', 'parlay'):
        path[f'planned_settled_{component}_bets'] = path[f'settled_{component}_bets']
        np.testing.assert_allclose(path.bankroll_before * path[f'{component}_return_fraction'],
                                   path[f'{component}_profit'], rtol=1e-10, atol=1e-8)
    path.loc[path.bankroll_before.le(0), ['settled_moneyline_bets', 'settled_parlay_bets']] = 0
    return path


def average_strategy_path(paths, initial=500.):
    """Rebalance equal thirds at each event; preserve total-bankroll attribution."""
    paths = tuple(paths)
    if len(paths) != 3:
        raise ValueError('Average requires the Low, Medium and High strategy paths')
    for path in paths[1:]:
        pd.testing.assert_index_equal(paths[0].index, path.index)
    result = pd.DataFrame(index=paths[0].index)
    for component in ('moneyline', 'parlay'):
        result[f'{component}_return_fraction'] = sum(path[f'{component}_return_fraction'] for path in paths) / 3.
        result[f'planned_settled_{component}_bets'] = sum(path[f'planned_settled_{component}_bets'] for path in paths)
    growth = 1 + result.moneyline_return_fraction + result.parlay_return_fraction
    if not np.isfinite(growth).all() or growth.lt(-1e-12).any():
        raise ValueError('Invalid blended event returns')
    result['bankroll'] = initial * growth.clip(lower=0.).cumprod()
    result['bankroll_before'] = result.bankroll.shift(fill_value=initial)
    for component in ('moneyline', 'parlay'):
        result[f'{component}_profit'] = result.bankroll_before * result[f'{component}_return_fraction']
        result[f'{component}_contribution'] = result[f'{component}_profit'].cumsum()
        result[f'settled_{component}_bets'] = result[f'planned_settled_{component}_bets'].where(
            result.bankroll_before.gt(0), 0)
    np.testing.assert_allclose(result.bankroll,
        initial + result.moneyline_contribution + result.parlay_contribution, atol=1e-8)
    return result


def active_events(path, component=None):
    ml = path.settled_moneyline_bets.gt(0)
    pl = path.settled_parlay_bets.gt(0)
    settled = ml if component == 'moneyline' else pl if component == 'parlay' else ml | pl
    return settled & path.bankroll_before.gt(0)


def profitable_rate(path, component=None):
    active = active_events(path, component)
    profit = path[f'{component}_profit'] if component else path.moneyline_profit + path.parlay_profit
    return float(100 * profit.loc[active].gt(0).mean()) if active.any() else np.nan


def bankroll_statistics(paths, initial=500., volatility_window=10):
    """Total shared bankroll only; returns and volatility exclude inactive events."""
    rows = []
    for label, path in paths.items():
        wealth = np.r_[initial, path.bankroll.to_numpy(float)]
        drawdown = 1 - wealth / np.maximum.accumulate(wealth)
        active = active_events(path)
        returns = ((path.moneyline_profit + path.parlay_profit) /
                   path.bankroll_before.where(path.bankroll_before.gt(0))).loc[active]
        recent = returns.tail(volatility_window)
        rows.append({'Strategy': label, 'Initial bankroll ($)': initial,
            'Final bankroll ($)': wealth[-1], 'Cumulative return (%)': 100 * (wealth[-1] / initial - 1),
            'Max drawdown (%)': 100 * drawdown.max(), 'Active settled events': int(active.sum()),
            'Profitable events (%)': profitable_rate(path),
            'Mean active-event return (%)': 100 * returns.mean(),
            f'Rolling volatility ({volatility_window} active events, %)': 100 * recent.std(ddof=1)})
    return pd.DataFrame(rows)


def bankroll_comparison(paths, market, initial=500.):
    """One total bankroll panel with actual parlay and moneyline P&L attribution."""
    figure = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.09,
        subplot_titles=('TOTAL Bankroll Over Time', 'Cumulative Parlay Event Profit',
                        'Cumulative Moneyline Event Profit'))
    for number, (label, path) in enumerate(paths.items()):
        dates = pd.DatetimeIndex([path.index.min() - pd.Timedelta(days=1), *path.index])
        for row, column, start, component in (
            (1, 'bankroll', initial, None), (2, 'parlay_contribution', 0., 'parlay'),
            (3, 'moneyline_contribution', 0., 'moneyline')):
            rate = profitable_rate(path, component)
            rate_text = f'{rate:.1f}%' if np.isfinite(rate) else 'N/A'
            figure.add_trace(go.Scatter(x=dates, y=np.r_[start, path[column]], name=label,
                legendgroup=label, showlegend=row == 1, mode='lines',
                line=dict(color=COLORS[number % len(COLORS)], width=2.2),
                hovertemplate=f'{label}<br>%{{x|%b %d, %Y}}<br>$%{{y:,.2f}}'
                              f'<br>Profitable active events: {rate_text}<extra></extra>'), row=row, col=1)
    for row in (1, 2, 3):
        figure.add_hline(y=initial if row == 1 else 0., line_dash='dash',
                        line_color='#70829A', line_width=1, row=row, col=1)
        figure.update_yaxes(title_text='Bankroll ($)' if row == 1 else 'Cumulative profit ($)',
                            tickprefix='$', tickformat=',.0f', row=row, col=1)
    figure.update_xaxes(title_text='Event date', row=3, col=1)
    figure.update_layout(title=dict(text=f'{market}: live bankroll comparison', x=.01,
                                   xanchor='left', y=.99, yanchor='top'), height=1100,
        margin=dict(l=65, r=30, t=120, b=65), hovermode='x unified',
        legend=dict(orientation='h', x=0, y=1.08, font_size=11))
    return live_theme(figure)
