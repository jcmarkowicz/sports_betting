"""Selectable filter curves and calendar-aligned dollar bankroll displays."""
import numpy as np
import pandas as pd
from collections import Counter


FILTERS = ('Raw', 'Flat only', 'Volatility only', 'Prior-Brier only', 'Combined')
DEFAULT_SCENARIOS = tuple((method, window, band) for method in ('EWMA', 'Rolling mean')
                          for window in (5, 10) for band in (.02, .03)) + tuple(
                              ('EWMA', 15, band) for band in (.02, .03, .04))


def curve_identity(curve):
    if curve['filter'] == 'Raw':
        return ('Raw',)
    return (curve['filter'], curve['method'], curve['window'], float(curve['band']), curve['history'])


def curve_settings(curves, *, closing=False):
    if not curves:
        raise ValueError('Select at least one bankroll curve')
    resolved, identities = [], set()
    allowed = {'filter', 'method', 'window', 'band', 'history', 'label'}
    for original in curves:
        if not isinstance(original, dict) or set(original) - allowed:
            raise ValueError(f'Each bankroll curve must use only {sorted(allowed)}')
        curve = dict(original)
        kind = curve.get('filter')
        if kind not in FILTERS:
            raise ValueError(f'Unknown filter {kind!r}; choose one of {FILTERS}')
        history = curve.get('history', 'Closing history' if closing else 'Opening history')
        if history not in ('Opening history', 'Closing history') or (not closing and history != 'Opening history'):
            raise ValueError('Choose Opening history, or Closing history for closing results')
        if kind != 'Raw':
            method, window, band = curve.get('method'), curve.get('window'), curve.get('band')
            if method not in ('EWMA', 'Rolling mean'):
                raise ValueError('Curve method must be EWMA or Rolling mean')
            if isinstance(window, bool) or not isinstance(window, int) or window < 1:
                raise ValueError('Curve window must be a positive integer')
            if band is None or not np.isfinite(band) or band < 0:
                raise ValueError('Curve band must be finite and nonnegative')
            label = f'{method} {window} +/-{band:.2f} | {kind}'
            if closing:
                label += f' | {history}'
        else:
            label = 'Raw unfiltered'
        identity = (kind, method, window, float(band), history) if kind != 'Raw' else ('Raw',)
        if identity in identities:
            raise ValueError('Bankroll curves must be unique by filter, smoothing settings and history')
        identities.add(identity)
        label = curve.get('label', label)
        if not isinstance(label, str) or not label.strip():
            raise ValueError('Bankroll curve labels must be nonempty strings')
        curve.update(label=label, history=history)
        resolved.append(curve)
    # Labels are presentation text, not curve identity. Distinguish shared labels
    # by filter so flat-only and scaled returns never overwrite one another.
    counts = Counter(curve['label'] for curve in resolved)
    used = set()
    for index, curve in enumerate(resolved):
        label = curve['label']
        if counts[label] > 1:
            label += f" | {curve['filter']}"
        candidate, suffix = label, index + 1
        while candidate in used:
            candidate = f'{label} [{suffix}]'
            suffix += 1
        curve['label'] = candidate
        used.add(candidate)
    return resolved


def merge_curve_options(manual, candidates, *, closing=False):
    """Preserve manual labels and append each additional curve definition once."""
    output, identities = [], set()
    for group in (manual, candidates):
        if not group:
            continue
        for curve in curve_settings(group, closing=closing):
            identity = curve_identity(curve)
            if identity not in identities:
                identities.add(identity)
                output.append(curve)
    return output


def select_validation_winners(events, candidates, manual, *, initial_bankroll=500.,
                              closing=False, add_winners=True):
    """Keep manual curves and add strict validation-dollar winners, never using test returns."""
    dates = events.index[events.split.eq('Validation')]
    if not len(dates):
        raise ValueError('Validation events are required to select bankroll paths')
    raw = events.return_pct.reindex(dates)
    if not np.isfinite(raw).all() or not raw.gt(-100).all():
        raise ValueError('Invalid raw validation returns')
    raw_final = float(initial_bankroll * (1 + raw / 100).cumprod().iloc[-1])
    manual_ids = {curve_identity(curve) for curve in curve_settings(manual, closing=closing)} if manual else set()
    retained = []
    for curve in candidates:
        returns = curve['returns'].reindex(dates)
        if not np.isfinite(returns).all() or not returns.gt(-100).all():
            raise ValueError('Invalid validation returns in a bankroll candidate')
        ending = float(initial_bankroll * (1 + returns / 100).cumprod().iloc[-1])
        explicit = curve_identity(curve) in manual_ids
        beats_raw = ending > raw_final
        if explicit or (add_winners and beats_raw):
            retained.append(dict(curve, validation_bankroll=ending, raw_validation_bankroll=raw_final,
                                 beats_raw_validation=beats_raw, auto_added=not explicit))
    if not retained:
        raise ValueError('No bankroll paths selected; add Raw or a manual curve')
    return retained


def smoothing_scenarios(curves=None, *, closing=False):
    """Keep standard comparisons and compute any extra scenarios requested for display."""
    scenarios = list(DEFAULT_SCENARIOS)
    if curves is not None:
        for curve in curve_settings(curves, closing=closing):
            if curve['filter'] != 'Raw':
                key = (curve['method'], curve['window'], curve['band'])
                if key not in scenarios:
                    scenarios.append(key)
    return scenarios


def calendar_bankrolls(events, curves, *, periods=('Combined', 'Validation', 'Test'), initial_bankroll=500.):
    """Compound only the supplied event returns, including zero-return skipped cards."""
    if not np.isfinite(initial_bankroll) or initial_bankroll <= 0:
        raise ValueError('Initial bankroll must be finite and positive')
    if not periods or len(set(periods)) != len(periods) or set(periods) - {'Combined', 'Validation', 'Test'}:
        raise ValueError('Periods must select Combined, Validation and/or Test without duplicates')
    if events.empty or not events.index.is_unique or not events.index.is_monotonic_increasing:
        raise ValueError('Events must be nonempty, unique and chronological')
    paths, rows = {}, []
    for period in periods:
        dates = events.index if period == 'Combined' else events.index[events.split.eq(period)]
        if not len(dates):
            raise ValueError(f'No {period} events')
        for curve in curves:
            returns = curve['returns'].reindex(dates)
            if not np.isfinite(returns).all() or not returns.gt(-100).all():
                raise ValueError('Bankroll returns must be finite and greater than -100 percent')
            keep = curve['keep'].reindex(dates)
            if keep.isna().any() or not returns.loc[~keep].eq(0).all():
                raise ValueError('Filtered-out events must have zero returns')
            wealth = (1 + returns / 100).cumprod()
            path = pd.Series(np.r_[initial_bankroll, initial_bankroll * wealth.to_numpy()],
                             index=pd.DatetimeIndex([dates.min() - pd.Timedelta(days=1), *dates]))
            assert path.iloc[-1] == initial_bankroll * wealth.iloc[-1]
            paths[period, curve['label']] = path
            rows.append(dict(period=period, strategy=curve['label'], filter=curve['filter'],
                history=curve.get('history'), smoothing=curve.get('method'), window=curve.get('window'),
                cutoff=curve.get('band'), calendar_events=len(dates), retained_events=int(keep.sum()),
                starting_bankroll=initial_bankroll, ending_bankroll=path.iloc[-1],
                net_profit=path.iloc[-1] - initial_bankroll,
                cumulative_return_pct=100 * (path.iloc[-1] / initial_bankroll - 1),
                validation_bankroll=curve.get('validation_bankroll'),
                raw_validation_bankroll=curve.get('raw_validation_bankroll'),
                beats_raw_validation=curve.get('beats_raw_validation'), auto_added=curve.get('auto_added', False)))
    return paths, pd.DataFrame(rows)


def opening_curve_returns(results, options):
    baseline = next(iter(results.values()))['events'].sort_index()
    columns = {'Flat only': 'Original', 'Volatility only': 'Volatility only',
               'Prior-Brier only': 'Prior-Brier reductions', 'Combined': 'Combined'}
    curves = []
    for settings in curve_settings(options):
        curve = dict(settings)
        if curve['filter'] == 'Raw':
            curve.update(returns=baseline.return_pct, keep=pd.Series(True, index=baseline.index))
        else:
            key = curve['method'], curve['window'], curve['band']
            if key not in results:
                raise ValueError(f'Curve scenario {key} was not computed; pass analysis to report_bankrolls')
            result = results[key]
            pd.testing.assert_series_equal(result['events'].return_pct.sort_index(), baseline.return_pct)
            curve.update(returns=result['filtered'][columns[curve['filter']]].reindex(baseline.index, fill_value=0),
                         keep=result['events'].opening_keep.reindex(baseline.index))
        curves.append(curve)
    return baseline, curves


def closing_curve_returns(results, options, market):
    candidates = [result for key, result in results.items() if key[0] == market]
    if not candidates:
        raise ValueError(f'No comparison results for {market}')
    baseline = candidates[0]['events'].sort_index()
    columns = {'Flat only': 'Flat filter only', 'Volatility only': 'Volatility only',
               'Prior-Brier only': 'Prior-Brier only', 'Combined': 'Combined'}
    curves = []
    for settings in curve_settings(options, closing=True):
        curve = dict(settings)
        if curve['filter'] == 'Raw':
            curve.update(returns=candidates[0]['returns']['Raw unfiltered'].reindex(baseline.index),
                         keep=pd.Series(True, index=baseline.index), history=None)
        else:
            key = market, curve['history'], curve['method'], curve['window'], curve['band']
            if key not in results:
                raise ValueError(f'Curve scenario {key} was not computed; pass analysis to report_bankrolls')
            result = results[key]
            pd.testing.assert_series_equal(result['events'].return_pct.sort_index(), baseline.return_pct)
            curve.update(returns=result['returns'][columns[curve['filter']]].reindex(baseline.index),
                         keep=result['keep'].reindex(baseline.index))
        curves.append(curve)
    return baseline, curves


def plot_bankroll_curves(paths, *, title, periods, initial_bankroll):
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import StrMethodFormatter
    labels = list(dict.fromkeys(label for _, label in paths))
    many = len(labels) > 10
    panel_height = max(4.2, .15 * len(labels) + 1.) if many else 4.2
    fig, axes = plt.subplots(len(periods), 1, figsize=(19 if many else 15, panel_height * len(periods)),
                             squeeze=False, constrained_layout=True)
    indices = {label: index for index, label in enumerate(label for label in labels if label != 'Raw unfiltered')}
    for ax, period in zip(axes.flat, periods):
        for (part, label), path in paths.items():
            if part != period:
                continue
            style = {'color': 'gray', 'linestyle': '--'} if label == 'Raw unfiltered' else {}
            if many and label != 'Raw unfiltered':
                index = indices[label]
                style = dict(color=plt.get_cmap('tab20')((index % 20) / 19),
                             linestyle=('-', '--', '-.', ':')[(index // 20) % 4])
            ax.plot(path.index, path, label=f'{label}: ${path.iloc[-1]:,.2f}', linewidth=1.6, **style)
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.set_yscale('linear')
        ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
        ax.axhline(initial_bankroll, color='black', linestyle=':', linewidth=.8)
        ax.set(title=(f'{period}: continuous bankroll' if period == 'Combined' else
                      f'{period}: separate starting bankroll'), ylabel='Bankroll ($)', xlabel='Event date')
        if many:
            ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(1.01, 1))
        else:
            ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(title, fontsize=14)
    plt.show()
    return fig
