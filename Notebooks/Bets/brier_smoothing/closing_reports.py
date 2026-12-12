"""Shared closing reports; each function corresponds to a notebook section."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from dataclasses import replace

from .analysis import metrics, score_fights, event_period
from .statistics import block_pearson_ci
from .bankrolls import (
    smoothing_scenarios, calendar_bankrolls, plot_bankroll_curves, closing_curve_returns, curve_settings,
    merge_curve_options, select_validation_winners,
)

DETAIL = ('EWMA', 5, .02)
strategies = ['Flat filter only', 'Volatility only', 'Prior-Brier only', 'Combined']
factors = {'Volatility only': 'vol_multiplier', 'Prior-Brier only': 'brier_multiplier', 'Combined': 'combined_multiplier'}

def apply_sources(source_results, market, gate_source, scaler_source, key):
    target = source_results[market, *key]
    gate = source_results[gate_source, *key]
    scaler = source_results[scaler_source, *key]
    events = target['events']
    pd.testing.assert_index_equal(events.index, gate['events'].index)
    pd.testing.assert_index_equal(events.index, scaler['all_scalers'].index)
    keep = gate['events'].trend.ne('Flat')
    out = pd.DataFrame(index=events.index)
    out['Raw unfiltered'] = events.return_pct
    out['Flat filter only'] = events.return_pct.where(keep, 0.0)
    for label, factor in factors.items():
        multiplier = scaler['all_scalers'][factor]
        assert multiplier.between(0, 1).all()
        assert (events.stake_fraction * multiplier).le(1 + 1e-10).all()
        out[label] = (events.return_pct * multiplier).where(keep, 0.0)
    return dict(returns=out, keep=keep, events=events, source=gate, scaler=scaler)

def run_sweep(analysis, *, bankroll_curves=None, display_period='Validation'):
    """Compare opening and closing histories across smoothing scenarios."""
    analysis = replace(analysis)
    source_results = {}
    comparison_results = {}
    sweep_rows = []
    strategies = ['Flat filter only', 'Volatility only', 'Prior-Brier only', 'Combined']
    factors = {'Volatility only': 'vol_multiplier', 'Prior-Brier only': 'brier_multiplier', 'Combined': 'combined_multiplier'}
    for method, window, cutoff in smoothing_scenarios(bankroll_curves, closing=True):
        analysis.smooth_method = method
        analysis.smooth_span = window
        analysis.flat_band = analysis.opening_flat_band = cutoff
        key = (method, window, cutoff)
        for market in ['open', 'close1', 'close2']:
            source_results[market, *key] = analysis.analyze_closing(market)
        for market in ['close1', 'close2']:
            for source, label in [('open', 'Opening history'), (market, 'Closing history')]:
                result = apply_sources(source_results, market, source, source, key)
                comparison_results[market, label, *key] = result
                for period in ['Combined', 'Validation', 'Test']:
                    mask = result['keep'] & (True if period == 'Combined' else result['events'].split.eq(period))
                    for strategy in strategies:
                        sweep_rows.append(dict(market=market, history=label, smoothing=method, window=window, cutoff=cutoff, period=period, strategy=strategy, **metrics(result['returns'].loc[mask, strategy])))
    smoothing_metrics = pd.DataFrame(sweep_rows)
    event_period(next(iter(source_results.values()))['events'], display_period)
    print(f'{display_period.upper()} RESULTS: EWMA 5 +/-0.02')
    print(smoothing_metrics.loc[smoothing_metrics.smoothing.eq('EWMA') & smoothing_metrics.window.eq(5) &
          smoothing_metrics.cutoff.eq(.02) & smoothing_metrics.period.eq(display_period)].to_string(index=False))
    return source_results, comparison_results, smoothing_metrics

def plot_smoothing_comparison(source_results, smoothing_metrics, detail=DETAIL, *, period='Validation'):
    """Plot closing scenario risk and growth for validation only by default."""
    keys = list(dict.fromkeys(key[1:] for key in source_results if key[0] == 'close1'))
    for market in ['close1', 'close2']:
        for strategy in strategies:
            fig, axes = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
            raw_events = event_period(source_results[market, *detail]['events'], period)
            if raw_events.empty:
                raise ValueError(f'No {period} events to compare')
            raw = metrics(raw_events.return_pct)
            for ax, metric, title in zip(axes.flat, ['geometric_growth_pct', 'average_return_pct', 'volatility_pp', 'max_drawdown_pct'], ['Geometric growth/event (%)', 'Average return (%)', 'Return volatility (pp)', 'Maximum drawdown (%)']):
                for offset, label in [(-0.18, 'Opening history'), (0.18, 'Closing history')]:
                    values = [smoothing_metrics.loc[(smoothing_metrics.market == market) & (smoothing_metrics.history == label) & (smoothing_metrics.smoothing == m) & (smoothing_metrics.window == w) & (smoothing_metrics.cutoff == c) & (smoothing_metrics.period == period) & (smoothing_metrics.strategy == strategy), metric].iloc[0] for m, w, c in keys]
                    ax.bar(np.arange(len(keys)) + offset, values, 0.35, label=label)
                ax.axhline(raw[metric], color='gray', ls='--', label='Raw unfiltered')
                ax.set_xticks(range(len(keys)), [f'{m} {w}\n+/-{c}' for m, w, c in keys], fontsize=7)
                ax.set_title(title)
                ax.legend(fontsize=8)
                ax.grid(axis='y', alpha=0.2)
            fig.suptitle(f'{market}: {strategy} | {period}')
            plt.show()

def report_crossed_sources(source_results, comparison_results, detail=DETAIL):
    """Compare independent gate and stake-scaling sources."""
    cross_rows = []
    for market in ['close1', 'close2']:
        for gate in ['open', market]:
            for scaler in ['open', market]:
                result = apply_sources(source_results, market, gate, scaler, detail)
                for strategy in strategies:
                    cross_rows.append(dict(market=market, gate=gate, scalers=scaler, strategy=strategy, **metrics(result['returns'].loc[result['keep'], strategy])))
        a = comparison_results[market, 'Opening history', *detail]['keep']
        b = comparison_results[market, 'Closing history', *detail]['keep']
        print(market, dict(both=int((a & b).sum()), opening_only=int((a & ~b).sum()), closing_only=int((~a & b).sum()), neither=int((~a & ~b).sum())))
    cross_metrics = pd.DataFrame(cross_rows)
    print(cross_metrics.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    for market in ['close1', 'close2']:
        part = cross_metrics.loc[(cross_metrics.market == market) & (cross_metrics.strategy == 'Combined')]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for ax, col in zip(axes, ['geometric_growth_pct', 'max_drawdown_pct', 'average_return_pct']):
            bars = ax.bar(np.arange(4), part[col])
            ax.bar_label(bars, fmt='%.2f')
            ax.set_xticks(range(4), [f'Gate: {r.gate}\nScalers: {r.scalers}' for r in part.itertuples()], fontsize=8)
            ax.set_title(col.replace('_', ' '))
            ax.grid(axis='y', alpha=0.2)
        fig.suptitle(f'{market}: combined strategy, crossed sources')
        plt.show()
    return cross_metrics

def report_bankrolls(comparison_results, detail=DETAIL, *, curves=None,
                     periods=('Combined', 'Validation', 'Test'), initial_bankroll=500.,
                     markets=('close1', 'close2'), return_paths=False, analysis=None, add_validation_winners=True):
    """Compare exactly the selected closing curves, including mixed history sources."""
    if not markets or len(set(markets)) != len(markets) or set(markets) - {'close1', 'close2'}:
        raise ValueError('Choose close1 and/or close2 without duplicates')
    if curves is None:
        curves = [{'filter': 'Raw'}] + [
            dict(filter=kind, method=detail[0], window=detail[1], band=detail[2], history=history)
            for history in ('Opening history', 'Closing history')
            for kind in ('Flat only', 'Volatility only', 'Prior-Brier only', 'Combined')]
    paths, summaries = {}, []
    results = dict(comparison_results)
    sources = {}
    for market in markets:
        if analysis is not None:
            for curve in curve_settings(curves, closing=True):
                if curve['filter'] == 'Raw':
                    continue
                scenario = curve['method'], curve['window'], curve['band']
                key = market, curve['history'], *scenario
                if key in results:
                    continue
                settings = replace(analysis, smooth_method=scenario[0], smooth_span=scenario[1],
                                   flat_band=scenario[2], opening_flat_band=scenario[2])
                gate = 'open' if curve['history'] == 'Opening history' else market
                for source in dict.fromkeys((market, gate)):
                    source_key = source, *scenario
                    if source_key not in sources:
                        sources[source_key] = settings.analyze_closing(source)
                results[key] = apply_sources(sources, market, gate, gate, scenario)
        candidates = [dict(filter=kind, method=method, window=window, band=band, history=history)
                      for saved_market, history, method, window, band in results if saved_market == market
                      for kind in ('Flat only', 'Volatility only', 'Prior-Brier only', 'Combined')]
        options = merge_curve_options(curves, candidates if add_validation_winners else [], closing=True)
        events, resolved = closing_curve_returns(results, options, market)
        resolved = select_validation_winners(events, resolved, curves, initial_bankroll=initial_bankroll,
                                              closing=True, add_winners=add_validation_winners)
        market_paths, summary = calendar_bankrolls(events, resolved, periods=periods, initial_bankroll=initial_bankroll)
        paths.update({(market, *key): path for key, path in market_paths.items()})
        summaries.append(summary.assign(market=market))
        print(f'{market}: automatically added {sum(curve["auto_added"] for curve in resolved)} validation winners; '
              f'raw validation bankroll: ${resolved[0]["raw_validation_bankroll"]:,.2f}')
        plot_bankroll_curves(market_paths, title=f'{market}: manual curves + validation winners' if add_validation_winners else f'{market}: selected filter bankrolls',
                             periods=periods, initial_bankroll=initial_bankroll)
    summary = pd.concat(summaries, ignore_index=True)
    print(summary.to_string(index=False, float_format=lambda value: f'{value:,.2f}'))
    return (paths, summary) if return_paths else summary


def report_event_groups(comparison_results, detail=DETAIL):
    """Summarize returns and accuracy by pre-event regime and trend."""
    accuracy_rows = []
    mean_rows = []
    for market in ['close1', 'close2']:
        for source in ['Opening history', 'Closing history']:
            result = comparison_results[market, source, *detail]
            data = result['source']['events'][['regime', 'trend']].join(result['events'].return_pct)
            for regime, part in data.groupby('regime'):
                mean_rows.append(dict(market=market, history=source, regime=regime, **metrics(part.return_pct)))
        for trend in ['Flat', 'Uptrend', 'Downtrend']:
            fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey='col', constrained_layout=True)
            for source_idx, source in enumerate(['Opening history', 'Closing history']):
                result = comparison_results[market, source, *detail]
                data = result['source']['events'][['regime', 'trend']].join(result['events'].return_pct)
                for row, regime in enumerate(['Above mean', 'At/below mean']):
                    part = data.loc[data.regime.eq(regime) & data.trend.eq(trend)]
                    wins = int(part.return_pct.gt(0).sum())
                    count = len(part)
                    accuracy = 100 * wins / count if count else np.nan
                    accuracy_rows.append(dict(market=market, history=source, regime=regime, trend=trend, events=count, wins=wins, losses=int(part.return_pct.lt(0).sum()), zeros=int(part.return_pct.eq(0).sum()), accuracy_pct=accuracy))
                    for j, (outcome, mask) in enumerate([('Losing', part.return_pct.lt(0)), ('Winning', part.return_pct.gt(0))]):
                        values = part.loc[mask, 'return_pct']
                        ax = axes[row, source_idx * 2 + j]
                        if len(values):
                            boxes = ax.boxplot([values], patch_artist=True, showfliers=False)
                            boxes['boxes'][0].set_facecolor('mistyrose' if j == 0 else 'honeydew')
                            ax.scatter(1 + np.random.default_rng(42).uniform(-0.1, 0.1, len(values)), values, s=18, alpha=0.7, color='tab:red' if j == 0 else 'tab:green')
                        else:
                            ax.text(0.5, 0.5, 'No events', transform=ax.transAxes, ha='center')
                        ax.set(title=f'{source} | {regime}\n{outcome}: n={len(values)}; accuracy={wins}/{count} ({accuracy:.1f}%)', ylabel='Raw closing return (%)')
                        ax.set_xticks([])
                        ax.axhline(0, color='gray', lw=0.7)
                        ax.grid(axis='y', alpha=0.2)
            fig.suptitle(f'{market}: {trend} event distributions | EWMA-5 +/-0.02')
            plt.show()
    accuracy_summary = pd.DataFrame(accuracy_rows)
    mean_group_summary = pd.DataFrame(mean_rows)
    for (market, source), count in accuracy_summary.groupby(['market', 'history']).events.sum().items():
        assert count == len(comparison_results[market, source, *detail]['events'])
    print(accuracy_summary.to_string(index=False))
    for market in ['close1', 'close2']:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        for ax, col, title in zip(axes, ['average_return_pct', 'volatility_pp', 'geometric_growth_pct'], ['Mean event return (%)', 'Return volatility (pp)', 'Geometric growth/event (%)']):
            for offset, source in [(-0.18, 'Opening history'), (0.18, 'Closing history')]:
                values = mean_group_summary.loc[(mean_group_summary.market == market) & (mean_group_summary.history == source)].set_index('regime').reindex(['Above mean', 'At/below mean'])[col]
                bars = ax.bar(np.arange(2) + offset, values, 0.35, label=source)
                ax.bar_label(bars, fmt='%.2f', fontsize=8)
            ax.set_xticks([0, 1], ['Above mean', 'At/below mean'])
            ax.set_title(title)
            ax.legend(fontsize=8)
            ax.margins(y=0.2)
        fig.suptitle(f'{market}: unscaled returns, flats included')
        plt.show()
    return accuracy_summary, mean_group_summary

def plot_brier_history(analysis, source_results, detail=DETAIL):
    """Plot train, validation, and test Brier histories."""
    import matplotlib.dates as mdates
    train_end = pd.to_datetime(pd.read_csv(analysis.predictions / 'train' / 'open' / analysis.probability_model / 'train_with_open.csv').date).max()
    for market in ['close1', 'close2']:
        fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True, constrained_layout=True)
        for source, color in [('open', 'tab:blue'), (market, 'tab:orange')]:
            result = source_results[source, *detail]
            for stage, style in [('Train', '-'), ('Validation', '-'), ('Test', '--')]:
                history = result['histories']['Test' if stage == 'Test' else 'Validation']
                ends = history.groupby('date').rolling_advantage.last()
                points = ends.loc[ends.index <= train_end] if stage == 'Train' else ends.reindex(result['events'].index[result['events'].split.eq(stage)])
                axes[0].plot(points.index, points, color=color, ls=style, label=f'{source}: {stage}')
            history = pd.read_csv(analysis.predictions / f'trainval/{analysis.model_for_market(source)}/{analysis.probability_model}/train_with_{source}.csv')
            history['date'] = pd.to_datetime(history.date)
            order = ['date'] + (['bout_position'] if 'bout_position' in history else []) + ['fighter_red', 'fighter_blue']
            history = score_fights(history.sort_values(order, kind='stable'), source)
            for measure in ['vegas_actual', 'vegas_expected', 'excess']:
                history['rolling_' + measure] = history[measure].rolling(100, min_periods=100).mean()
            axes[1].plot(history.date, history.rolling_vegas_actual, color=color, label=f'{source}: actual')
            axes[1].plot(history.date, history.rolling_vegas_expected, color=color, ls='--', label=f'{source}: expected p(1-p)')
            axes[2].plot(history.date, history.rolling_excess, color=color, label=source)
        dates = source_results[market, *detail]['events']
        for ax in axes:
            ax.axvline(dates.index[dates.split.eq('Validation')].min(), color='gray', ls='--', label='Validation starts')
            ax.axvline(dates.index[dates.split.eq('Test')].min(), color='black', ls=':', label='Test / model refit')
            ax.legend(fontsize=8)
            ax.grid(alpha=0.2)
        axes[0].set(title='100-fight rolling Brier advantage: train, validation, test', ylabel='Vegas minus model Brier')
        axes[0].axhline(0, color='gray', lw=0.7)
        axes[1].set(title='Train + validation: actual versus expected Vegas Brier', ylabel='Brier score')
        axes[2].set(title='Train + validation: actual minus expected Vegas Brier', ylabel='Excess Brier', xlabel='Date')
        axes[2].axhline(0, color='gray', lw=0.7)
        fig.suptitle(f'{market} versus opening Brier history')
        plt.show()

def report_vegas_accuracy(analysis):
    """Plot trailing favorite accuracy and return its fight history."""
    vegas_accuracy_history = {}
    vegas_accuracy_summary = []
    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True, constrained_layout=True)
    for ax, market in zip(axes, ['close1', 'close2']):
        parts = []
        for period, fit, split in [('Train', 'train', 'train'), ('Validation', 'train', 'val'), ('Test', 'trainval', 'test')]:
            part = pd.read_csv(analysis.predictions / f'{fit}/{analysis.model_for_market(market)}/{analysis.probability_model}/{split}_with_{market}.csv')
            part['date'] = pd.to_datetime(part.date).dt.normalize()
            part['period'] = period
            parts.append(part)
        fights = pd.concat(parts, ignore_index=True).sort_values('date', kind='stable')
        assert not fights.duplicated(['date', 'fighter_red', 'fighter_blue']).any()
        red = pd.to_numeric(fights[f'dec_{market}_red'], errors='coerce')
        blue = pd.to_numeric(fights[f'dec_{market}_blue'], errors='coerce')
        outcome = pd.to_numeric(fights.winner, errors='coerce')
        eligible = outcome.isin([0, 1]) & np.isfinite(red) & np.isfinite(blue) & red.gt(1) & blue.gt(1) & red.ne(blue)
        boundaries = fights.groupby('period').date.min()
        fights = fights.loc[eligible].copy()
        fights['vegas_correct'] = red.loc[eligible].lt(blue.loc[eligible]).astype(int).eq(outcome.loc[eligible]).astype(float)
        fights['rolling_accuracy_pct'] = 100 * fights.vegas_correct.rolling(100, min_periods=100).mean()
        vegas_accuracy_history[market] = fights
        endpoints = fights.groupby('date', sort=True).tail(1)
        for period, color in [('Train', 'tab:blue'), ('Validation', 'tab:orange'), ('Test', 'tab:green')]:
            points = endpoints.loc[endpoints.period.eq(period)]
            ax.plot(points.date, points.rolling_accuracy_pct, color=color, label=period)
            sample = fights.loc[fights.period.eq(period)]
            vegas_accuracy_summary.append(dict(market=market, period=period, fights=len(sample), accuracy_pct=100 * sample.vegas_correct.mean()))
        ax.axvline(boundaries['Validation'], color='gray', ls='--', label='Validation starts')
        ax.axvline(boundaries['Test'], color='black', ls=':', label='Test starts')
        ax.set(title=f'{market}: 100-fight rolling Vegas accuracy', ylabel='Favorite win rate (%)', ylim=(0, 100))
        ax.grid(alpha=0.2)
        ax.legend(loc='best')
    axes[-1].set_xlabel('Event date')
    plt.show()
    vegas_accuracy_summary = pd.DataFrame(vegas_accuracy_summary)
    return vegas_accuracy_history, vegas_accuracy_summary

def report_accuracy_correlations(analysis, vegas_accuracy_history):
    """Correlate prior favorite accuracy with current event returns."""
    from scipy.stats import pearsonr, spearmanr
    accuracy_return_samples = {}
    accuracy_return_correlations = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    for row, market in enumerate(['close1', 'close2']):
        parts = []
        for period, prefix in [('Validation', 'train_val'), ('Test', 'trainval_test')]:
            saved = analysis.strategy_moneylines(market, 'train' if period == 'Validation' else 'trainval', 'val' if period == 'Validation' else 'test')
            event = saved.groupby('date')[['bankroll_postevent', 'event_payout_money_line', 'parlay_net']].first()
            profit = event.event_payout_money_line + event.parlay_net
            event['return_pct'] = 100 * profit / (event.bankroll_postevent - profit)
            event['period'] = period
            parts.append(event[['return_pct', 'period']].reset_index())
        returns = pd.concat(parts, ignore_index=True).sort_values('date')
        history = vegas_accuracy_history[market].groupby('date', sort=True).tail(1)
        history = history[['date', 'rolling_accuracy_pct']].rename(columns={'date': 'source_date'})
        paired = pd.merge_asof(returns, history.sort_values('source_date'), left_on='date', right_on='source_date', direction='backward', allow_exact_matches=False)
        paired = paired.dropna(subset=['rolling_accuracy_pct', 'return_pct'])
        assert (paired.source_date < paired.date).all()
        accuracy_return_samples[market] = paired
        for col, period in enumerate(['Validation', 'Test', 'Combined']):
            sample = paired if period == 'Combined' else paired.loc[paired.period.eq(period)]
            x, y = (sample.rolling_accuracy_pct, sample.return_pct)
            r = pearsonr(x, y).statistic
            rho = spearmanr(x, y).statistic
            low, high = block_pearson_ci(x, y)
            accuracy_return_correlations.append(dict(market=market, period=period, events=len(sample), pearson_r=r, ci_low=low, ci_high=high, spearman_rho=rho))
            ax = axes[row, col]
            ax.scatter(x, y, alpha=0.7, s=25)
            grid = np.linspace(x.min(), x.max(), 100)
            ax.plot(grid, np.polyval(np.polyfit(x, y, 1), grid), color='tab:red')
            ax.axhline(0, color='gray', lw=0.7)
            ax.set(title=f'{market}: {period} (n={len(sample)})\nr={r:.3f}; 95% CI [{low:.3f}, {high:.3f}]', xlabel='Pre-event 100-fight Vegas accuracy (%)', ylabel='Current event return (%)')
            ax.grid(alpha=0.2)
    plt.show()
    accuracy_return_correlations = pd.DataFrame(accuracy_return_correlations)
    print(accuracy_return_correlations.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    return accuracy_return_samples, accuracy_return_correlations

def report_event_correlations(source_results, detail=DETAIL):
    """Compare prior and contemporaneous event Brier correlations."""
    from scipy.stats import pearsonr, spearmanr
    correlation_rows = []
    for market in ['close1', 'close2']:
        target = source_results[market, *detail]['events']
        returns = target.loc[target.split.eq('Validation'), 'return_pct']
        fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharey=True, constrained_layout=True)
        for row, source in enumerate(['open', market]):
            history = source_results[source, *detail]['histories']['Validation']
            scores = history.groupby('date')[['vegas_actual', 'advantage']].mean()
            specs = [('Prior actual Vegas Brier (0-fight)', scores.vegas_actual.shift(1)), ('Prior-event advantage', scores.advantage.shift(1)), ('Same-event advantage', scores.advantage)]
            for ax, (label, values) in zip(axes[row], specs):
                sample = pd.DataFrame({'x': values.reindex(returns.index), 'y': returns}).dropna()
                assert len(sample) == len(returns)
                r = pearsonr(sample.x, sample.y).statistic
                rho = spearmanr(sample.x, sample.y).statistic
                lo, hi = block_pearson_ci(sample.x, sample.y)
                correlation_rows.append(dict(market=market, history=source, feature=label, n=len(sample), r=r, ci_low=lo, ci_high=hi, spearman=rho))
                ax.scatter(sample.x, sample.y, s=22, alpha=0.65)
                grid = np.linspace(sample.x.min(), sample.x.max(), 100)
                ax.plot(grid, np.polyval(np.polyfit(sample.x, sample.y, 1), grid), color='tab:red')
                ax.set(title=f'{source}: {label}\nr={r:.3f} [{lo:.3f}, {hi:.3f}]', xlabel='Brier score / advantage', ylabel='Current closing event return (%)')
                ax.grid(alpha=0.2)
        fig.suptitle(f'{market}: event-only correlations, validation')
        plt.show()
    correlation_summary = pd.DataFrame(correlation_rows)
    print(correlation_summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return correlation_summary

