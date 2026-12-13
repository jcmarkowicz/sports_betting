"""Offline report exporters built from frozen predictions and saved searches."""
from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
import io
import pickle
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .registry import MARKETS, read_json


class Export:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.items = []

    def table(self, frame, title, *, market=None, group=None, **metadata):
        if isinstance(frame, pd.Series):
            frame = frame.rename('value').to_frame()
        if frame.index.name is not None or isinstance(frame.index, pd.MultiIndex):
            frame = frame.reset_index()
        return self.save(frame, title, 'csv', market=market, group=group, **metadata)

    def save(self, value, title, kind, **metadata):
        suffix = dict(image='png', csv='csv', plotly='json')[kind]
        path = self.directory / f'{len(self.items):03d}.{suffix}'
        if kind == 'image':
            value.savefig(path, dpi=110, bbox_inches='tight')
            plt.close(value)
        elif kind == 'csv':
            value.to_csv(path, index=False)
        else:
            # Plotly's path writer uses the Windows system code page; pages and
            # Linux deployments must receive the same UTF-8 JSON bytes.
            path.write_text(value.to_json(), encoding='utf-8')
        self.items.append(dict(kind=kind, title=title, path=str(path), **metadata))
        return path

    @contextmanager
    def capture(self, title, **metadata):
        """Reuse notebook plotting functions without executing a notebook/kernel."""
        def show(*args, **kwargs):
            for number in list(plt.get_fignums()):
                figure = plt.figure(number)
                label = figure._suptitle.get_text() if figure._suptitle else title
                self.save(figure, label, 'image', **metadata)
        with patch.object(plt, 'show', show), redirect_stdout(io.StringIO()):
            yield
        show()


def prediction_path(bundle, model, fit, split, market):
    return bundle / 'predictions' / fit / model['training_market'] / model['probability_model'] / f'{split}_with_{market}.csv'


def build_training(bundle, model, directory):
    from ufc_betting.Models.logit.training.lr_workflow import score_predictions, parlay_accuracy_metrics
    from ufc_betting.Results.inference_reports import calibration_figure, inference_coefficients
    from ufc_betting.Models.logit.reporting.visual_functions import plot_model_metrics
    from sklearn.calibration import calibration_curve
    export = Export(directory)
    for fit, split, title in [('train', 'train', 'Training — train fit (in-sample)'),
                             ('train', 'val', 'Validation — train fit'),
                             ('trainval', 'train', 'Training + validation — combined fit (in-sample)'),
                             ('trainval', 'test', 'Held-out test — combined fit')]:
        rows, curves = [], []
        for market in model['markets']:
            frame = pd.read_csv(prediction_path(bundle, model, fit, split, market))
            from .metrics import comparison_frames
            decided, vegas = comparison_frames(frame, market)
            for source, comparison in [('Model', decided), ('Vegas', vegas)]:
                scores = score_predictions(comparison)
                scores.update(parlay_accuracy_metrics(comparison, market))
                rows.append(dict(model=model['id'], source=source, odds=market, fit=fit, split=split,
                    **{key: scores[key] for key in ('accuracy', 'parlay_accuracy_pct', 'f1', 'brier',
                         'log_loss', 'roc_auc', 'n_scored', 'n_void_or_missing')},
                    expected_calibration_error=scores['ece']))
                actual, predicted = calibration_curve(comparison.winner, comparison.proba_red, n_bins=10)
                curves.append((f'{source} | {market}', predicted, actual, len(comparison)))
            with export.capture(title, market=market, group=title):
                plot_model_metrics(decided.winner, decided.proba_red.ge(.5), decided.proba_red,
                                   suptitle=f'{title} | {model["id"]} | {market}')
        export.save(calibration_figure(curves, title), 'Calibration', 'image', group=title)
        export.table(pd.DataFrame(rows), 'Accuracy and probability metrics', group=title)
    for fit in ('train', 'trainval'):
        path = bundle / 'models' / fit / model['training_market'] / 'model_se.pkl'
        # Coefficients are model-specific; nonparametric models need no placeholder table.
        if model['model_type'] == 'logit' and path.exists():
            export.table(inference_coefficients(path), f'Inference coefficients — {fit} fit', group='Model fits')
        metadata = bundle / 'models' / fit / model['training_market'] / 'model_se_metadata.json'
        if metadata.is_file():
            value = read_json(metadata)
            export.table(pd.DataFrame([dict(fit=fit, **{key: value.get(key) for key in
                ('selection_alpha', 'training_rows', 'training_first_date', 'training_last_date', 'created_at_utc')},
                input_features=len(value['input_features']), coefficient_terms=len(value['coefficient_terms']))]),
                f'Model metadata — {fit}', group='Model fits')
    return export.items


def raw_simulation(bundle, model, market, fit='train', split='val'):
    from ufc_betting.Results.test_simulation import simulate_saved_predictions
    return simulate_saved_predictions(market, initial_bankroll=500, use_decay=market != 'open',
        model_type=model['training_market'], split=split,
        predictions_path=prediction_path(bundle, model, fit, split, market), params_dir=bundle / 'kelly')[:2]


def build_backtests(bundle, model, directory):
    from ufc_betting.BettingStrategy.backtesting.plots import (
        plot_backtest, plot_bankroll_distributions, plot_event_accuracy_distributions)
    export = Export(directory)
    for market in model['markets']:
        moneylines, parlays = raw_simulation(bundle, model, market)
        for name, function in [
            ('Bankroll and cumulative profit — raw validation', lambda: plot_backtest(moneylines, 500, show=False)[0]),
            ('Event bankroll returns and growth — raw validation', lambda: plot_bankroll_distributions(moneylines, show=False)[0]),
            ('Event accuracy and bankroll exposure — raw validation', lambda: plot_event_accuracy_distributions(moneylines, parlays, odds_type=market, show=False)[0]),
        ]:
            export.save(function(), name, 'image', market=market)
        # Save underlying data for audits and future plotting without another simulation.
        export.table(moneylines, 'Raw moneyline results', market=market, hidden=True)
        export.table(parlays, 'Raw parlay results', market=market, hidden=True)
    return export.items


def flatten_parameters(value, prefix=''):
    rows = []
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict):
            rows += flatten_parameters(item, name)
        elif item is not None:
            rows.append(dict(Parameter=name, Value=str(item)))
    return rows


def build_strategy(bundle, model, directory):
    from ufc_betting.BettingStrategy.workflows.run_kelly_search import plot_search_results
    export = Export(directory)
    for market in model['markets']:
        result = pickle.loads((bundle / 'kelly/search_results' / f'{market}_search_results.pkl').read_bytes())
        export.table(pd.DataFrame(flatten_parameters(read_json(bundle / 'kelly' / f'{market}.json'))),
                     'Saved Kelly parameters', market=market)
        for title, figure in plot_search_results(result, show=False)[market].items():
            export.save(figure, title.replace('_', ' ').title(), 'image', market=market)
        study = result['studies']['full_validation']
        export.table(study.trials_dataframe(), 'Saved optimization trials', market=market, hidden=True)
        export.table(result['objective_breakdown'], 'Search objective components', market=market)
        rates = read_json(bundle / 'kelly' / f'{market}.json').get('decay_rates')
        if rates:
            shifts = np.linspace(-1, 1, 150)
            fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
            for label, down, up in [('Moneyline', 'k_down', 'k_up'), ('Parlay', 'k_parlay_down', 'k_parlay_up')]:
                ax.plot(shifts, np.exp(-rates.get(down, rates['k_down']) * np.maximum(-shifts, 0)
                                      - rates.get(up, rates['k_up']) * np.maximum(shifts, 0)), label=label)
            ax.set(xlabel='Log(current/open decimal odds)', ylabel='Opening policy weight', title=f'{market}: saved fitted decay')
            ax.legend()
            export.save(fig, 'Fitted decay', 'image', market=market)
    return export.items


def make_analysis(bundle, model):
    from Notebooks.Bets.brier_smoothing.analysis import BrierAnalysis
    return BrierAnalysis(predictions=bundle / 'predictions', params_root=bundle / 'kelly',
                         params_layout='flat', probability_model=model['probability_model'], model_family='open_models')


def configured_case(analysis, curve):
    return replace(analysis, smooth_method=curve['method'], smooth_span=curve['window'],
                   opening_flat_band=curve['band'], flat_band=curve['band'])


def filter_returns(analysis, market, curve):
    """Use precisely the notebook calculation and gate; skipped dates stay at zero."""
    if curve['filter'] == 'Raw':
        target = analysis.analyze_closing(market)
        return target['events'], target['events'].return_pct, pd.Series(1., index=target['events'].index)
    case = configured_case(analysis, curve)
    target = case.analyze_closing(market)
    source = case.analyze_closing('open')
    events = target['events']
    pd.testing.assert_index_equal(events.index, source['events'].index)
    keep = source['events'].opening_keep
    scalar = pd.Series(1., index=events.index)
    if curve['filter'] in ('Volatility only', 'Combined'):
        scalar *= source['all_scalers'].vol_multiplier
    if curve['filter'] in ('Prior-Brier only', 'Combined'):
        scalar *= source['all_scalers'].brier_multiplier
    scalar = scalar.where(keep, 0.)
    return events, events.return_pct * scalar, scalar


def build_scaling(bundle, model, directory):
    from Notebooks.Bets.brier_smoothing import opening_reports, closing_reports
    export = Export(directory)
    analysis = make_analysis(bundle, model)
    filters = read_json(bundle / 'filters.json')
    # Same notebook report families, saved once. Full sweeps include all filter types.
    with export.capture('Opening event scaling', market='open'):
        opening = opening_reports.run_sweep(analysis)
        opening_reports.plot_smoothing_comparison(*[opening[i] for i in (0, 2, 3, 4)], period='Validation')
        audits = opening_reports.report_scaling_effects(opening[0])
        history = opening_reports.report_brier_history(analysis, opening[0])
        correlations = opening_reports.report_event_correlations(analysis, opening[0])
        curves = [{k: v for k, v in curve.items() if k != 'id'} for curve in filters['open']]
        _, bankrolls = opening_reports.report_bankrolls(opening[0], curves=curves, analysis=analysis)
    export.table(opening[2], 'Smoothing metrics — all filters and periods', market='open')
    export.table(bankrolls, 'Bankroll summary', market='open')
    for name, value in [('Filter event accuracy', audits[3]), ('Event correlations', correlations[1])]:
        export.table(value, name, market='open')
    with export.capture('Closing smoothing comparison', market='closing'):
        sources, comparisons, metrics = closing_reports.run_sweep(analysis)
        closing_reports.plot_smoothing_comparison(sources, metrics, period='Validation')
    # Tag comparison images with the market given in the figure title.
    for item in export.items:
        if item.get('market') == 'closing':
            item['market'] = 'close1' if item['title'].startswith('close1') else 'close2'
    for market in ('close1', 'close2'):
        with export.capture(f'{market} filter bankrolls', market=market):
            curves = [{k: v for k, v in curve.items() if k != 'id'} for curve in filters[market]]
            _, summary = closing_reports.report_bankrolls(comparisons, curves=curves, analysis=analysis,
                markets=(market,), return_paths=True)
        export.table(metrics.loc[metrics.market.eq(market)], 'Smoothing metrics — all filters and periods', market=market)
        export.table(summary, 'Bankroll summary', market=market)
    with export.capture('Closing history diagnostics', market='closing'):
        cross = closing_reports.report_crossed_sources(sources, comparisons)
        groups = closing_reports.report_event_groups(comparisons)
        closing_reports.plot_brier_history(analysis, sources)
        vegas_history, vegas_summary = closing_reports.report_vegas_accuracy(analysis)
        accuracy = closing_reports.report_accuracy_correlations(analysis, vegas_history)
        corr = closing_reports.report_event_correlations(sources)
    for item in export.items:
        if item.get('market') == 'closing':
            item['market'] = 'close1' if 'close1' in item['title'].lower() else 'close2' if 'close2' in item['title'].lower() else None
    for name, frame in [('Crossed sources', cross), ('Event accuracy', groups[0]),
                        ('Mean-group summary', groups[1]), ('Vegas accuracy', vegas_summary),
                        ('Accuracy-return correlations', accuracy[1]), ('Event correlations', corr)]:
        if isinstance(frame, pd.DataFrame):
            for market in ('close1', 'close2'):
                subset = frame.loc[frame.market.eq(market)] if 'market' in frame else frame
                export.table(subset, name, market=market)
    return export.items


def build_vegas(bundle, model, directory):
    from ufc_betting.Results.vegas_accuracy import load_accuracy_data, plot_accuracy, plot_accuracy_regression
    export = Export(directory)
    for market in model['markets']:
        data, coverage = load_accuracy_data(prediction_path(bundle, model, 'train', 'val', market), market)
        figure, trend = plot_accuracy(data, 'val', market, model_type=model['training_market'])
        export.save(figure, 'Event accuracy, F1 and Brier scores', 'image', market=market)
        fit, coefficients, figure = plot_accuracy_regression(data, 'val', market)
        export.save(figure, 'Model accuracy vs Vegas accuracy regression', 'image', market=market)
        export.table(coefficients, 'Regression summary', market=market)
        export.table(pd.DataFrame([coverage]), 'Prediction coverage', market=market)
    return export.items
