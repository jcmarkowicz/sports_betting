"""Shared opening reports; each function corresponds to a notebook section."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
from dataclasses import replace

from .analysis import metrics, score_fights, event_period
from .statistics import block_pearson_ci
from .bankrolls import (
    smoothing_scenarios, calendar_bankrolls, plot_bankroll_curves, opening_curve_returns, curve_settings,
    merge_curve_options, select_validation_winners,
)

def run_sweep(analysis, target_market="open", *, bankroll_curves=None, display_period='Validation'):
    """Evaluate opening trend and scaling scenarios."""
    analysis = replace(analysis)
    smoothing_results = {}
    smoothing_metric_rows = []
    smoothing_count_rows = []
    for method, window, cutoff in smoothing_scenarios(bankroll_curves):
        analysis.smooth_method = method
        analysis.smooth_span = window
        analysis.opening_flat_band = cutoff
        analysis.flat_band = cutoff
        result = analysis.analyze_closing(target_market)
        key = (method, window, cutoff)
        smoothing_results[key] = result
        event = result['events']
        active = result['filtered']
        assert active.opening_prior_slope.abs().gt(cutoff).all()
        assert (active.source_date < active.index).all()
        shown_events, shown_active = event_period(event, display_period), event_period(active, display_period)
        smoothing_count_rows.append(dict(smoothing=method, window=window, cutoff=cutoff, period=display_period,
            total_events=len(shown_events), retained_events=len(shown_active), excluded_flat=len(shown_events) - len(shown_active),
            uptrend_events=int(shown_active.trend.eq('Uptrend').sum()), downtrend_events=int(shown_active.trend.eq('Downtrend').sum())))
        for period, part in [('Combined', active), *list(active.groupby('split', sort=False))]:
            for strategy in ['Original', 'Prior-Brier reductions', 'Volatility only', 'Combined']:
                smoothing_metric_rows.append(dict(smoothing=method, window=window, cutoff=cutoff, period=period, strategy='Flat filter only' if strategy == 'Original' else strategy, **metrics(part[strategy])))
    smoothing_counts = pd.DataFrame(smoothing_count_rows)
    smoothing_metrics = pd.DataFrame(smoothing_metric_rows)
    raw_events = next(iter(smoothing_results.values()))['events']
    shown_raw = event_period(raw_events, display_period)
    raw_metrics = metrics(shown_raw.return_pct)
    print(f'{display_period.upper()} EVENT COUNTS:')
    print(smoothing_counts.to_string(index=False))
    print(f'\n{display_period.upper()} UNFILTERED BASELINE ({len(shown_raw)} events):')
    print(pd.Series(raw_metrics).to_string())
    print(f'\n{display_period.upper()} RESULTS:')
    print(smoothing_metrics.loc[smoothing_metrics.period.eq(display_period)].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return smoothing_results, smoothing_counts, smoothing_metrics, raw_events, raw_metrics

def plot_smoothing_comparison(smoothing_results, smoothing_metrics, raw_events, raw_metrics, *, period='Validation'):
    """Plot scenario performance within validation by default, including the raw baseline."""
    raw_events = event_period(raw_events, period)
    if raw_events.empty:
        raise ValueError(f'No {period} events to compare')
    raw_metrics = metrics(raw_events.return_pct)
    scenario_keys = list(smoothing_results)
    scenario_labels = [f'{method} {window}\n+/-{cutoff:.2f}' for method, window, cutoff in scenario_keys]
    strategies = ['Flat filter only', 'Prior-Brier reductions', 'Volatility only', 'Combined']
    fig, axes = plt.subplots(2, 2, figsize=(19, 11), constrained_layout=True)
    for ax, column, title in zip(axes.flat, ['geometric_growth_pct', 'average_return_pct', 'volatility_pp', 'max_drawdown_pct'], ['Geometric growth per included event (%)', 'Average event return (%)', 'Event return volatility (percentage points)', 'Maximum drawdown (%)']):
        for offset, strategy in zip([-0.3, -0.1, 0.1, 0.3], strategies):
            values = []
            for method, window, cutoff in scenario_keys:
                row = smoothing_metrics.loc[(smoothing_metrics.smoothing == method) & (smoothing_metrics.window == window) & (smoothing_metrics.cutoff == cutoff) & (smoothing_metrics.period == period) & (smoothing_metrics.strategy == strategy)].iloc[0]
                values.append(row[column])
            ax.bar(np.arange(len(scenario_keys)) + offset, values, width=0.19, label=strategy)
        ax.axhline(raw_metrics[column], color='gray', ls='--', label='Raw unfiltered baseline')
        ax.set_xticks(np.arange(len(scenario_keys)), scenario_labels, fontsize=8)
        ax.set(title=title)
        ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(f'{period} only: smoothing performance' if period != 'Combined' else 'Validation + test: smoothing performance')
    plt.show()
    fig, axes = plt.subplots(2, 2, figsize=(17, 10), sharex=True, constrained_layout=True)
    for ax, strategy in zip(axes.flat, strategies):
        for key, result in smoothing_results.items():
            method, window, cutoff = key
            col = 'Original' if strategy == 'Flat filter only' else strategy
            r = event_period(result['filtered'], period)[col].reindex(raw_events.index, fill_value=0)
            assert r.loc[~result['events'].reindex(raw_events.index).opening_keep].eq(0).all()
            ax.plot(r.index, (1 + r / 100).cumprod(), label=f'{method} {window}, +/-{cutoff:.2f}')
        ax.set_yscale('log')
        ax.set(title=strategy, ylabel='Wealth from 1 unit', xlabel='Event date')
        if period == 'Combined' and raw_events.split.eq('Test').any():
            ax.axvline(raw_events.loc[raw_events.split.eq('Test')].index.min(), color='gray', ls=':')
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    fig.suptitle(f'{period} only: wealth paths' if period != 'Combined' else 'Validation + test: wealth paths')
    plt.show()
    print(f'Displayed period: {period}. All period summaries remain available in smoothing_metrics.')

def report_scaling_effects(smoothing_results):
    """Audit volatility multipliers and summarize scaling effects."""
    vol_scaling_case = smoothing_results['EWMA', 5, 0.02]
    vol_scaling_events = vol_scaling_case['events'].sort_index()
    vol_scaling_audit = vol_scaling_case['filtered'].sort_index().copy()
    records = []
    for date, row in vol_scaling_audit.iterrows():
        prior = vol_scaling_events.loc[vol_scaling_events.index < date]
        target = prior.loc[prior.regime.eq('Above mean') & prior.trend.ne('Flat')].tail(10)
        comparison = prior.loc[prior.regime.eq(row.regime)].tail(10)
        assert (target.index < date).all() and (comparison.index < date).all()
        target_sd = target.return_pct.std(ddof=1) if len(target) == 10 else np.nan
        comparison_sd = comparison.return_pct.std(ddof=1) if len(comparison) == 10 else np.nan
        ready = np.isfinite(target_sd) and np.isfinite(comparison_sd)
        multiplier = min(1.0, target_sd / comparison_sd) if ready and comparison_sd > 1e-12 else 1.0
        records.append(dict(date=date, target_vol=target_sd, comparison_vol=comparison_sd, ready=ready, reconstructed_multiplier=multiplier))
    vol_scaling_audit = vol_scaling_audit.join(pd.DataFrame(records).set_index('date'))
    np.testing.assert_allclose(vol_scaling_audit.reconstructed_multiplier, vol_scaling_audit.vol_multiplier)
    pd.testing.assert_index_equal(vol_scaling_audit.index, vol_scaling_events.loc[vol_scaling_events.trend.ne('Flat')].index)
    vol_scaling_audit['return_change_pp'] = vol_scaling_audit['Volatility only'] - vol_scaling_audit.return_pct
    vol_scaling_audit['loss_avoided_pp'] = vol_scaling_audit.return_change_pp.clip(lower=0)
    vol_scaling_audit['profit_forgone_pp'] = -vol_scaling_audit.return_change_pp.clip(upper=0)
    vol_scaling_audit['log_growth_change'] = np.log1p(vol_scaling_audit['Volatility only'] / 100) - np.log1p(vol_scaling_audit.return_pct / 100)
    vol_scaling_audit['reduced'] = vol_scaling_audit.vol_multiplier.lt(1 - 1e-12)
    v = vol_scaling_audit
    test_marker = vol_scaling_events.index[vol_scaling_events.split.eq('Test')].min()
    print('EWMA-5, +/-0.02: fixed above-mean non-flat target; volatility only')
    print(pd.DataFrame([dict(strategy=label, **metrics(v[col])) for label, col in [('Flat filter only', 'return_pct'), ('Volatility only', 'Volatility only')]]).to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print(f'Reduced stakes: {v.reduced.sum()} of {len(v)} events; insufficient history: {(~v.ready).sum()}')
    print(f'Final scaled/raw wealth ratio: {np.exp(v.log_growth_change.sum()):.4f}')
    fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, sharey=True, constrained_layout=True)
    for ax, column, label in zip(axes, ['Volatility only', 'Prior-Brier reductions', 'Combined'], ['Volatility only', 'Prior-Brier reductions only', 'Combined: prior-Brier reductions + volatility']):
        effect = v[column] - v.return_pct
        assert np.isfinite(effect).all()
        ax.bar(v.index, effect, width=4, color=np.where(effect >= 0, 'tab:green', 'tab:red'))
        ax.axhline(0, color='black', lw=0.7)
        ax.set(title=label, ylabel='Scaled minus raw return (pp)')
        ax.axvline(test_marker, color='gray', ls=':')
        ax.grid(alpha=0.2)
    axes[-1].set_xlabel('Event date')
    fig.suptitle(f'Effect per event: positive = loss avoided; negative = profit forgone\nEWMA-5, +/-0.02 | Same {len(v)} non-flat events', fontsize=14)
    plt.show()
    vol_scaling_group_effects = v.groupby(['regime', 'trend'], sort=True).agg(events=('return_pct', 'size'), reduced_events=('reduced', 'sum'), mean_multiplier=('vol_multiplier', 'mean'), losses_avoided_pp=('loss_avoided_pp', 'sum'), profits_forgone_pp=('profit_forgone_pp', 'sum'), log_wealth_effect=('log_growth_change', 'sum'))
    print('Realized scaling effects by pre-event group:')
    print(vol_scaling_group_effects.to_string(float_format=lambda x: f'{x:.4f}'))
    boxplot_events = vol_scaling_events.copy()
    groups = [(regime, trend) for trend in ['Flat', 'Uptrend', 'Downtrend'] for regime in ['Above mean', 'At/below mean']]
    accuracy_rows = []
    distribution_rows = []
    for row_idx, (regime, trend) in enumerate(groups):
        if row_idx % 2 == 0:
            fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey='col', constrained_layout=True)
        group = boxplot_events.loc[boxplot_events.regime.eq(regime) & boxplot_events.trend.eq(trend)]
        wins = int(group.return_pct.gt(0).sum())
        losses = int(group.return_pct.lt(0).sum())
        zeros = int(group.return_pct.eq(0).sum())
        accuracy = 100 * wins / len(group)
        accuracy_rows.append(dict(regime=regime, trend=trend, events=len(group), winning_events=wins, losing_events=losses, zero_return_events=zeros, event_accuracy_pct=accuracy))
        for col_idx, (outcome, mask) in enumerate([('Losing', group.return_pct.lt(0)), ('Winning', group.return_pct.gt(0))]):
            part = group.loc[mask]
            ax = axes[row_idx % 2, col_idx]
            ax.set(title=f'{regime} | {trend} | {outcome}: n={len(part)}\nGroup event accuracy: {wins}/{len(group)} = {accuracy:.1f}%', ylabel='Raw event return (%)', xticks=[1], xticklabels=['Unscaled returns'])
            ax.axhline(0, color='black', lw=0.7)
            ax.grid(axis='y', alpha=0.2)
            if part.empty:
                ax.text(0.5, 0.5, 'No events', transform=ax.transAxes, ha='center')
                continue
            box = ax.boxplot([part.return_pct.to_numpy()], positions=[1], widths=0.4, patch_artist=True, showfliers=False)
            box['boxes'][0].set_facecolor('mistyrose' if outcome == 'Losing' else 'honeydew')
            jitter = np.random.default_rng(42 + row_idx * 2 + col_idx).uniform(-0.1, 0.1, len(part))
            ax.scatter(1 + jitter, part.return_pct, s=20, color='tab:red' if outcome == 'Losing' else 'tab:green', zorder=3, alpha=0.7)
            ax.set_xticks([1], ['Unscaled returns'])
            ax.set_xlim(0.6, 1.4)
            distribution_rows.append(dict(regime=regime, trend=trend, outcome=outcome, events=len(part), raw_mean_pct=part.return_pct.mean(), raw_median_pct=part.return_pct.median(), raw_p10_pct=part.return_pct.quantile(0.1), raw_p90_pct=part.return_pct.quantile(0.9)))
        if row_idx % 2 == 1:
            fig.suptitle(f'{trend} event returns: above and at/below mean\nEWMA-5, +/-0.02 | Validation + test | Unscaled returns', fontsize=14)
            plt.show()
    vol_scaling_distributions = pd.DataFrame(distribution_rows)
    raw_filtered_event_accuracy = pd.DataFrame(accuracy_rows)
    print('Event accuracy = positive raw-return events / all events in each group:')
    print(raw_filtered_event_accuracy.to_string(index=False, float_format=lambda x: f'{x:.2f}'))
    print('Raw return distributions (zero returns excluded from winner/loser panels only):')
    print(vol_scaling_distributions.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    tradeoff_rows = []
    for label, part in [('All retained events', v), *[(f'{a} / {b}', v.loc[v.regime.eq(a) & v.trend.eq(b)]) for a, b in vol_scaling_group_effects.index]]:
        raw = metrics(part.return_pct)
        scaled = metrics(part['Volatility only'])
        tradeoff_rows.append(dict(group=label, events=len(part), raw_geometric_growth_pct=raw['geometric_growth_pct'], scaled_geometric_growth_pct=scaled['geometric_growth_pct'], raw_mdd_pct=raw['max_drawdown_pct'], scaled_mdd_pct=scaled['max_drawdown_pct'], raw_worst_pct=raw['worst_event_pct'], scaled_worst_pct=scaled['worst_event_pct'], losses_avoided_pp=part.loss_avoided_pp.sum(), profits_forgone_pp=part.profit_forgone_pp.sum(), log_wealth_effect=part.log_growth_change.sum()))
    vol_scaling_tradeoff = pd.DataFrame(tradeoff_rows)
    print('Risk/growth tradeoff (group MDD compounds only that group in chronological order):')
    print(vol_scaling_tradeoff.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    assert sum(vol_scaling_distributions.events) + boxplot_events.return_pct.eq(0).sum() == len(boxplot_events)
    assert raw_filtered_event_accuracy.events.sum() == len(boxplot_events)
    return vol_scaling_audit, vol_scaling_group_effects, vol_scaling_distributions, raw_filtered_event_accuracy, vol_scaling_tradeoff

def report_brier_history(analysis, smoothing_results, target_market="open"):
    """Summarize event regimes and plot Brier histories."""
    import matplotlib.dates as mdates
    copied_case = smoothing_results['EWMA', 5, 0.02]
    copied_events = copied_case['events']
    copied_mean_summary = pd.DataFrame([dict(regime=regime, events=len(part), mean_return_pct=part.return_pct.mean(), std_return_pp=part.return_pct.std(ddof=1), geometric_return_per_event_pct=100 * np.expm1(np.log1p(part.return_pct / 100).mean())) for regime, part in copied_events.groupby('regime')]).set_index('regime').reindex(['Above mean', 'At/below mean'])
    assert copied_mean_summary.events.sum() == len(copied_events)
    print('Original unscaled validation + test returns; flat events included:')
    print(copied_mean_summary.to_string(float_format=lambda x: f'{x:.4f}'))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, col, title, ylabel in zip(axes, ['mean_return_pct', 'std_return_pp', 'geometric_return_per_event_pct'], ['Mean event return', 'Event return volatility', 'Geometric growth per event'], ['Return (%)', 'Standard deviation (pp)', 'Geometric return (%)']):
        values = copied_mean_summary[col]
        bars = ax.bar(values.index, values, color=['tab:green', 'tab:orange'])
        ax.bar_label(bars, fmt='%.2f')
        ax.axhline(0, color='gray', lw=0.6)
        ax.set(title=title, ylabel=ylabel)
        ax.margins(y=0.2)
    fig.suptitle('Validation + test: above versus at/below historical mean (flat events included)')
    plt.show()
    vegas_history = pd.read_csv(analysis.predictions / 'trainval' / analysis.model_for_market(target_market) / analysis.probability_model / f'train_with_{target_market}.csv')
    vegas_history['date'] = pd.to_datetime(vegas_history.date)
    order = ['date'] + (['bout_position'] if 'bout_position' in vegas_history else []) + ['fighter_red', 'fighter_blue']
    vegas_history = score_fights(vegas_history.sort_values(order, kind='stable').reset_index(drop=True), target_market)
    for column in ['vegas_actual', 'vegas_expected', 'excess']:
        vegas_history['rolling_' + column] = vegas_history[column].rolling(100, min_periods=100).mean()
    np.testing.assert_allclose(vegas_history.rolling_excess, vegas_history.rolling_vegas_actual - vegas_history.rolling_vegas_expected, atol=1e-14, equal_nan=True)
    train_end = pd.to_datetime(pd.read_csv(analysis.predictions / 'train' / 'open' / analysis.probability_model / 'train_with_open.csv').date).max()
    validation_start = copied_events.index[copied_events.split.eq('Validation')].min()
    test_start = copied_events.index[copied_events.split.eq('Test')].min()
    training_mean = copied_case['histories']['Validation'].loc[copied_case['histories']['Validation'].date.le(train_end), 'rolling_advantage'].mean()
    fig, axes = plt.subplots(3, 1, figsize=(15, 12), sharex=True, constrained_layout=True)
    for stage, color in [('Train', 'tab:blue'), ('Validation', 'tab:orange'), ('Test', 'tab:green')]:
        history = copied_case['histories']['Test' if stage == 'Test' else 'Validation']
        endpoints = history.groupby('date').rolling_advantage.last()
        points = endpoints.loc[endpoints.index <= train_end] if stage == 'Train' else endpoints.reindex(copied_events.index[copied_events.split.eq(stage)])
        axes[0].plot(points.index, points, color=color, label=stage, lw=1.4)
    axes[0].hlines(training_mean, validation_start, copied_events.index.max(), colors='black', linestyles='--', label='Training mean')
    axes[0].axhline(0, color='gray', lw=0.6)
    axes[0].set(title='100-fight rolling Brier advantage: train, validation, and test', ylabel='Vegas Brier minus model Brier')
    axes[1].plot(vegas_history.date, vegas_history.rolling_vegas_actual, color='tab:orange', label='Actual Vegas Brier')
    axes[1].plot(vegas_history.date, vegas_history.rolling_vegas_expected, color='tab:blue', ls='--', label='Expected Brier if probabilities are correct: p(1-p)')
    axes[1].set(title='open Vegas: train + validation actual versus expected Brier (100 fights)', ylabel='Rolling Brier score')
    axes[2].plot(vegas_history.date, vegas_history.rolling_excess, color='tab:purple', label='Actual minus expected Brier')
    axes[2].fill_between(vegas_history.date, 0, vegas_history.rolling_excess, where=vegas_history.rolling_excess.ge(0), color='tab:red', alpha=0.15)
    axes[2].fill_between(vegas_history.date, 0, vegas_history.rolling_excess, where=vegas_history.rolling_excess.lt(0), color='tab:green', alpha=0.15)
    axes[2].axhline(0, color='gray', ls='--', lw=1)
    axes[2].set(title='open Vegas excess Brier: train + validation (100 fights)', ylabel='Actual minus expected', xlabel='Date')
    for ax in axes:
        ax.axvline(validation_start, color='tab:orange', ls='--', lw=0.8, label='Validation starts')
        ax.axvline(test_start, color='tab:green', ls=':', lw=0.8, label='Test starts / model refit')
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    plt.show()
    return copied_mean_summary, vegas_history

def report_event_correlations(analysis, smoothing_results):
    """Compare prior and contemporaneous event Brier correlations."""
    from scipy.stats import pearsonr, spearmanr
    correlation_case = smoothing_results['EWMA', 5, 0.02]
    correlation_history = correlation_case['histories']['Validation']
    correlation_returns = correlation_case['events'].loc[lambda x: x.split.eq('Validation'), 'return_pct']
    event_scores = correlation_history.groupby('date')[['vegas_actual', 'advantage']].mean()
    event_score_dates = pd.Series(event_scores.index, index=event_scores.index)
    assert (event_score_dates.shift(1).reindex(correlation_returns.index) < correlation_returns.index).all()
    correlation_specs = [('Prior actual Vegas Brier: 0-fight window', event_scores.vegas_actual.shift(1), 'Previous event actual Vegas Brier'), ('Prior-event advantage: event only', event_scores.advantage.shift(1), 'Previous event Vegas Brier minus model Brier'), ('Same-event advantage: event only', event_scores.advantage, 'Current event Vegas Brier minus model Brier')]
    event_only_correlation_pairs = {}
    event_only_correlation_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True, constrained_layout=True)
    for ax, (label, predictor, xlabel) in zip(axes, correlation_specs):
        sample = pd.DataFrame({'brier': predictor.reindex(correlation_returns.index), 'return_pct': correlation_returns}).dropna()
        assert len(sample) == len(correlation_returns)
        event_only_correlation_pairs[label] = sample
        r = pearsonr(sample.brier, sample.return_pct).statistic
        rho = spearmanr(sample.brier, sample.return_pct).statistic
        lo, hi = block_pearson_ci(sample.brier, sample.return_pct)
        event_only_correlation_rows.append(dict(comparison=label, events=len(sample), pearson_r=r, ci_low=lo, ci_high=hi, spearman_r=rho))
        ax.scatter(sample.brier, sample.return_pct, alpha=0.65, s=25)
        slope, intercept = np.polyfit(sample.brier, sample.return_pct, 1)
        grid = np.linspace(sample.brier.min(), sample.brier.max(), 100)
        ax.plot(grid, intercept + slope * grid, color='tab:red')
        ax.axhline(0, color='gray', ls='--', lw=0.8)
        ax.set(title=f'{label}\nr={r:.3f}; 95% CI [{lo:.3f}, {hi:.3f}]\nSpearman={rho:.3f}; n={len(sample)}', xlabel=xlabel, ylabel='Current event bankroll return (%)')
        ax.grid(alpha=0.2)
    fig.suptitle(f'open {analysis.probability_model}: validation event returns, unscaled and including flat events')
    plt.show()
    event_only_correlations = pd.DataFrame(event_only_correlation_rows)
    print(event_only_correlations.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    return event_only_correlation_pairs, event_only_correlations

def report_bankrolls(smoothing_results, *, curves=None, periods=('Combined', 'Validation', 'Test'), initial_bankroll=500., analysis=None,
                     add_validation_winners=True):
    """Display exactly the selected opening curves using their original gated returns."""
    if curves is None:
        curves = [{'filter': 'Raw', 'label': 'Raw unfiltered'}] + [
            dict(filter=kind, method='EWMA', window=5, band=.02, label=label)
            for kind, label in [('Flat only', 'Remove flat only'), ('Volatility only', 'Volatility only'),
                                ('Prior-Brier only', 'Prior-Brier only'), ('Combined', 'Combined')]]
    results = dict(smoothing_results)
    if analysis is not None:
        for curve in curve_settings(curves):
            if curve['filter'] == 'Raw':
                continue
            key = curve['method'], curve['window'], curve['band']
            if key not in results:
                settings = replace(analysis, smooth_method=key[0], smooth_span=key[1],
                                   flat_band=key[2], opening_flat_band=key[2])
                results[key] = settings.analyze_closing('open')
    candidates = [dict(filter=kind, method=method, window=window, band=band)
                  for method, window, band in results for kind in ('Flat only', 'Volatility only', 'Prior-Brier only', 'Combined')]
    options = merge_curve_options(curves, candidates if add_validation_winners else [])
    events, resolved = opening_curve_returns(results, options)
    resolved = select_validation_winners(events, resolved, curves, initial_bankroll=initial_bankroll,
                                          add_winners=add_validation_winners)
    paths, summary = calendar_bankrolls(events, resolved, periods=periods, initial_bankroll=initial_bankroll)
    print(f'Automatically added {sum(curve["auto_added"] for curve in resolved)} validation winners; '
          f'raw validation bankroll: ${resolved[0]["raw_validation_bankroll"]:,.2f}')
    plot_bankroll_curves(paths, title='Opening: manual curves + validation winners' if add_validation_winners else 'Opening: selected filter bankrolls',
                         periods=periods, initial_bankroll=initial_bankroll)
    print(summary.to_string(index=False, float_format=lambda value: f'{value:,.2f}'))
    return paths, summary

