"""Explicit-build live and upcoming reports from bundled models and local data.

Never scrape, train, publish CSVs to the betting pipeline, or send notifications.
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ufc_betting.config import settings, config
from .registry import read_json
from .reports import Export, make_analysis, configured_case, prediction_path

KEYS = ['date', 'fighter_red', 'fighter_blue']


def live_feature_source():
    """Prefer the feature snapshot just written by Results Tracking, including CI."""
    if config.test_feats_file.is_file():
        return config.test_feats_file
    candidates = list(settings.all_feats_dir.glob('entire_odds_stats_*.csv'))
    return max(candidates, key=lambda path: path.name) if candidates else None


def dynamic_inputs(section):
    files = [settings.ml_history_file]
    if section == 'upcoming':
        files += list(settings.event_features_dir.glob('upcoming_odds_stats_*.csv'))
        files += [settings.stats_history_file, settings.non_merged_stats_file]
    else:
        source = live_feature_source()
        if source is not None:
            files.append(source)
    return [p for p in files if p.is_file()]


def infer(bundle, model, frame, market):
    import joblib
    from ufc_betting.Models.logit.training.lr_workflow import run_inference
    root = bundle / 'models' / model['live_fit'] / model['training_market']
    transformers = [joblib.load(root / name) for name in ('scaler.pkl', 'encoder.pkl')]
    required = [name for transformer in transformers if transformer is not None
                for name in transformer.feature_names_in_]
    if model['training_market'] == 'open' and market != 'open':
        required = [name.replace('proba_fair_open_diff', f'proba_fair_{market}_diff') for name in required]
    required += [f'dec_{market}_{side}' for side in ('red', 'blue')]
    frame = frame.dropna(subset=required).copy()
    if frame.empty:
        return frame
    return run_inference(frame, model_path=root / 'model.pkl', model_se_path=root / 'model_se.pkl',
        scaler_path=root / 'scaler.pkl', encoder_path=root / 'encoder.pkl',
        model_type=model['training_market'], odds_type=market, probability_model=model['probability_model'])


def simulate_frame(bundle, frame, market):
    from ufc_betting.BettingStrategy.inputs.frozen_predictions import read_frozen_predictions
    from ufc_betting.BettingStrategy.inputs.kelly_sim_input import KellySimInput
    from ufc_betting.BettingStrategy.backtesting.engine import simulate_kelly
    from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
    params = BettingParams.load(bundle / 'kelly' / f'{market}.json')
    frame = read_frozen_predictions(frame)
    packet = KellySimInput.from_predictions(frame, params, market, 500, calc_parlay=True,
        opening_data=frame if market != 'open' else None)
    data, kwargs = packet.to_simulation_args()
    moneylines, parlays = simulate_kelly(data, **kwargs)
    # The simulator's bankroll_pct_change is percent; overlay helpers require a fraction.
    # Reconstruct from dollar accounting to avoid any units inference.
    profit = moneylines.event_payout_money_line + moneylines.parlay_net
    before = moneylines.bankroll_postevent - profit
    moneylines['bankroll_pct_change'] = profit / before
    return moneylines, parlays


def dated(frame):
    frame = frame.copy()
    frame['date'] = pd.to_datetime(frame.date).dt.normalize()
    return frame


def tracked_predictions(bundle, model, market):
    """Use this bundle's predictions; infer only newly tracked dates locally."""
    tracking = dated(pd.read_csv(settings.ml_history_file))
    tracking = tracking.loc[tracking.date < pd.Timestamp(datetime.now(ZoneInfo('America/New_York')).date())]
    metadata = read_json(bundle / 'predictions/metadata.json')
    tracking = tracking.loc[tracking.date.ge(pd.Timestamp(metadata['test_start']))]
    saved = dated(pd.read_csv(prediction_path(bundle, model, 'trainval', 'test', market), float_precision='round_trip'))
    # The last 100 fights depend on within-card order. Preserve the exact saved
    # prediction order used by the notebooks, rather than the legacy tracking order.
    prediction = saved.merge(tracking[KEYS].drop_duplicates(), on=KEYS, how='inner', validate='one_to_one', sort=False)
    new = tracking.loc[tracking.date.gt(saved.date.max()), KEYS].drop_duplicates()
    path = live_feature_source()
    if len(new) and path is not None:
        source = dated(pd.read_csv(path))
        source = new.merge(source, on=KEYS, how='inner')
        if source.duplicated(KEYS).any():
            # Identical copies can be collapsed; conflicting rows require explicit repair.
            source = source.drop_duplicates()
            if source.duplicated(KEYS).any():
                raise ValueError('Conflicting historical feature rows for live inference')
        additional = infer(bundle, model, source, market)
        prediction = pd.concat([prediction, additional], ignore_index=True)
    prediction = prediction.sort_values('date', kind='stable').reset_index(drop=True)
    return prediction, len(tracking.drop_duplicates(KEYS))


def source_history(bundle, model, curve, *, current=None, current_events=None):
    """Opening-history state matching the notebook's trainval test normalization."""
    from ufc_betting.BettingStrategy.policies import (
        ScalingConfig, calculate_brier_scores, calculate_event_history, fit_trend_scale, calculate_event_trends)
    configuration = ScalingConfig(smoothing='rolling' if curve['method'] == 'Rolling mean' else 'ewma',
        smoothing_events=curve['window'], flat_cutoff=curve['band'])
    warm = dated(pd.read_csv(prediction_path(bundle, model, 'trainval', 'train', 'open')))
    heldout = dated(pd.read_csv(prediction_path(bundle, model, 'trainval', 'test', 'open')))
    frames = [warm, heldout] + ([] if current is None else [dated(current)])
    fights = pd.concat(frames, ignore_index=True).drop_duplicates(KEYS, keep='last').sort_values('date', kind='stable')
    history = calculate_event_history(calculate_brier_scores(fights, odds_type='open', config=configuration), config=configuration)
    train = pd.read_csv(prediction_path(bundle, model, 'train', 'train', 'open'), usecols=['date'])
    scale = fit_trend_scale(history, training_end=pd.to_datetime(train.date).max())
    analysis = configured_case(make_analysis(bundle, model), curve)
    past = analysis.analyze_closing('open')['events'].copy()
    if current_events is not None:
        event = current_events.drop_duplicates('date').set_index('date').sort_index()
        featured = calculate_event_trends(pd.DataFrame({'return_pct':100*event.bankroll_pct_change}),
            history, trend_scale=scale, config=configuration)
        past = pd.concat([past, featured]).loc[lambda x: ~x.index.duplicated(keep='last')].sort_index()
    past['date'] = past.index
    return configuration, history, scale, past


def multipliers(dates, curve, state):
    from ufc_betting.BettingStrategy.policies import calculate_event_trends, apply_event_filters
    if curve['filter'] == 'Raw':
        return pd.Series(1., index=dates)
    configuration, history, scale, past = state
    featured = calculate_event_trends(pd.DataFrame(index=dates), history,
        trend_scale=scale, config=configuration)
    strategies = {'Flat only':'flat_only', 'Combined':'combined',
                  'Volatility only':'volatility_only', 'Prior-Brier only':'prior_brier_only'}
    if not featured.trend_ready.all():
        raise ValueError('Opening history does not provide a ready pre-event trend')
    applied = apply_event_filters(featured, past, strategy=strategies[curve['filter']], config=configuration)
    return applied.stake_multiplier


def build_live(bundle, model, directory):
    from ufc_betting.Results.live_scaling import reconstruct_scaled_events
    from ufc_betting.Results.live_plotly import to_plotly
    from ufc_betting.Results.live_bankroll import (
        live_theme, policy_path, bankroll_comparison, bankroll_statistics)
    from ufc_betting.Models.logit.reporting.fractional_kelly import simulate_fractional_kelly_with_parlays
    from ufc_betting.Results.inference_reports import calibration_figure
    from ufc_betting.BettingStrategy.backtesting.plots import (
        plot_bankroll_distributions, plot_event_accuracy_distributions)
    from sklearn.calibration import calibration_curve
    from .metrics import live_accuracy_table
    export = Export(directory)
    def convert(figure):
        try:
            return live_theme(to_plotly(figure))
        finally:
            plt.close(figure)
    filters = read_json(bundle / 'filters.json')
    opening, _ = tracked_predictions(bundle, model, 'open')
    open_ml, _ = simulate_frame(bundle, opening, 'open')
    for market in model['markets']:
        predictions, tracked = tracked_predictions(bundle, model, market)
        moneylines, parlays = simulate_frame(bundle, predictions, market)
        export.table(predictions, 'Recalculated tracked-fight predictions', market=market, hidden=True)
        coverage = dict(tracked_fights=tracked, eligible_predictions=len(predictions),
            excluded_missing_inputs=tracked-len(predictions), first_date=str(predictions.date.min().date()),
            last_date=str(predictions.date.max().date()), fit=model['live_fit'])
        decided = predictions.loc[predictions.winner.isin([0, 1])]
        q = 1/decided[f'dec_fair_{market}_red']
        curves = []
        for label, probability in [('Model', decided.proba_red), ('Vegas', q)]:
            actual, mean = calibration_curve(decided.winner, probability, n_bins=10)
            curves.append((label, mean, actual, len(decided)))
        export.save(convert(calibration_figure(curves, f'{market}: tracked-fight calibration')),
                    'Prediction calibration', 'plotly', market=market)
        independent = simulate_fractional_kelly_with_parlays(predictions, market=market,
            fractions=(.25, .5), initial_bankroll=500.)
        raw_events = moneylines.groupby('date', sort=True).first().reset_index()
        paths = {'Raw (saved controls, no filter)': policy_path(raw_events, moneylines, parlays),
                 '25% Kelly (independent)': independent[.25],
                 '50% Kelly (independent)': independent[.5]}
        details = []
        for curve in filters[market]:
            state = None if curve['filter'] == 'Raw' else source_history(bundle, model, curve,
                current=opening, current_events=open_ml)
            dates = pd.DatetimeIndex(sorted(moneylines.date.unique()))
            scalar = multipliers(dates, curve, state)
            events = reconstruct_scaled_events(raw_events, scalar, 500.)
            chosen_ml, chosen_pl = moneylines.copy(), parlays.copy()
            chosen_ml['choice_fstar'] *= chosen_ml.date.map(scalar)
            if 'fstar_parlay' in chosen_pl:
                chosen_pl['fstar_parlay'] *= pd.to_datetime(chosen_pl.date).map(scalar)
            selected = policy_path(events, chosen_ml, chosen_pl)
            if curve['id'] == model['markets'][market]['best_filter']:
                paths['Selected filter (saved policy)'] = selected
            metadata = dict(market=market, pair=curve['id'],
                            filter_label=f'Saved policy | {curve["label"]}')
            export.table(live_accuracy_table(predictions, chosen_ml, chosen_pl, market),
                         'Live prediction accuracy', coverage=coverage, **metadata)
            export.table(events, 'Compounded live event results', hidden=True, **metadata)
            details.append((events, chosen_ml, chosen_pl, metadata))
        export.save(bankroll_comparison(paths, market), 'Bankroll and cumulative results',
                    'plotly', market=market)
        export.table(bankroll_statistics(paths), 'Total bankroll statistics', market=market,
            caption='All paths start at $500. Raw uses the saved, searched betting controls '
                'with no event filter. Independent 25% and 50% Kelly use model probabilities '
                'and execution odds without those controls. For these independent paths, '
                'one two-leg parlay uses the two positive-EV singles with the largest edges; '
                'leg probabilities are multiplied. If total stakes exceed available cash, they '
                'are reduced proportionally. The selected filter retains its saved policy. '
                'Profitable-event rates exclude events with no wagers or only refunded wagers; '
                'settled break-even events count. Rolling volatility is the sample standard '
                'deviation of the latest 10 active-event total returns (fewer during warmup).')
        for label, path in paths.items():
            export.table(path, f'Live comparison path | {label}', market=market, hidden=True)
        for events, chosen_ml, chosen_pl, metadata in details:
            export.save(convert(plot_bankroll_distributions(events, show=False)[0]),
                'Bankroll return distributions', 'plotly', **metadata)
            export.save(convert(plot_event_accuracy_distributions(chosen_ml, chosen_pl,
                odds_type=market, show=False)[0]), 'Event accuracy distributions', 'plotly', **metadata)
    return export.items


def build_upcoming(bundle, model, directory):
    from ufc_betting.UpcomingPicks.betting_pipeline import allocate_upcoming_bets
    from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
    export = Export(directory)
    filters = read_json(bundle / 'filters.json')
    today = pd.Timestamp(datetime.now(ZoneInfo('America/New_York')).date())
    bankroll = float(model['upcoming_bankroll'])
    live, _ = tracked_predictions(bundle, model, 'open')
    live_ml, _ = simulate_frame(bundle, live, 'open')
    states = {}
    # Include all configured filters in state preparation, but apply the selected pair.
    for market, spec in model['markets'].items():
        curve = next(c for c in filters[market] if c['id'] == spec['best_filter'])
        states[market] = None if curve['filter'] == 'Raw' else source_history(bundle, model, curve,
            current=live, current_events=live_ml)
    upcoming = []
    for path in sorted(settings.event_features_dir.glob('upcoming_odds_stats_*.csv')):
        frame = dated(pd.read_csv(path))
        if not frame.empty and frame.date.nunique() == 1 and frame.date.iloc[0] >= today:
            upcoming.append(frame)
    required = read_json(bundle / 'models' / model['live_fit'] / model['training_market'] /
                         'model_se_metadata.json')['input_features']
    if any(set(required) - set(frame) for frame in upcoming):
        upcoming = enrich_upcoming(upcoming)
    all_singles, all_tickets, groups = [], [], []
    for frame in upcoming:
        date = frame.date.iloc[0]
        singles, tickets = [], []
        for market, spec in model['markets'].items():
            prediction = infer(bundle, model, frame, market)
            curve = next(c for c in filters[market] if c['id'] == spec['best_filter'])
            if prediction.empty:
                # Report the unavailable stage, rather than inventing closing quotes.
                continue
            scalar = float(multipliers(pd.DatetimeIndex([date]), curve, states[market]).iloc[0])
            params = BettingParams.load(bundle / spec['kelly'])
            allocation = allocate_upcoming_bets(prediction, params, market)
            sides = prediction.pred_winner.eq(1)
            rows = pd.DataFrame({
                'Market':market, 'Fight':prediction.fighter_red + ' vs ' + prediction.fighter_blue,
                'Choice fighter':prediction.fighter_red.where(sides, prediction.fighter_blue),
                'American odds':prediction[f'{market}_red'].where(sides, prediction[f'{market}_blue']),
                'Decimal odds':prediction[f'dec_{market}_red'].where(sides, prediction[f'dec_{market}_blue']),
                'Win probability':prediction.proba_red.where(sides, 1-prediction.proba_red),
                'Wager':allocation['moneyline_stakes'][0] * bankroll * scalar,
            })
            singles.append(rows)
            if len(prediction) >= 2:
                legs = prediction.iloc[allocation['legs'][0]]
                picks = legs.fighter_red.where(legs.pred_winner.eq(1), legs.fighter_blue)
                decimal = legs[f'dec_{market}_red'].where(legs.pred_winner.eq(1), legs[f'dec_{market}_blue']).prod()
                tickets.append(dict(Market=market, Selections=' + '.join(picks),
                    **{'Decimal odds':decimal, 'Win probability':legs.prob_winner.prod(),
                       'Wager':float(allocation['parlay_stakes'][0] * allocation['multiplier'][0]) * bankroll * scalar}))
        group = date.date().isoformat()
        groups.append(group)
        all_singles.extend(part.assign(**{'Event date': group}) for part in singles)
        if tickets:
            all_tickets.append(pd.DataFrame(tickets).assign(**{'Event date': group}))
    single_columns = ['Event date', 'Market', 'Fight', 'Choice fighter', 'American odds',
                      'Decimal odds', 'Win probability', 'Wager']
    parlay_columns = ['Event date', 'Market', 'Selections', 'Decimal odds', 'Win probability', 'Wager']
    export.table(pd.concat(all_singles, ignore_index=True)[single_columns] if all_singles else pd.DataFrame(columns=single_columns),
                 'Moneyline Wagers', groups=groups, group_column='Event date')
    export.table(pd.concat(all_tickets, ignore_index=True)[parlay_columns] if all_tickets else pd.DataFrame(columns=parlay_columns),
                 'Parlay Wagers', groups=groups, group_column='Event date')
    return export.items


def enrich_upcoming(frames):
    """Build missing calendar rates locally; no pipeline script or scraper imports."""
    from ufc_betting.DataPipeline.dataframes.stats import StatsRepository
    from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.fight_time_feats import single_event_features
    from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.rolling_stats import apply_rolling_stats
    from ufc_betting.DataPipeline.FeatureEngineering.features_pipeline import FeatureEngineering
    raw = StatsRepository(settings.stats_history_file, settings.non_merged_stats_file).load_combined()
    historical = single_event_features(raw)
    preserve = ['date', 'fighter_red', 'fighter_blue', 'weight_class', 'event_location',
        'title_fight', 'bout_position', 'event_name', 'event_type', 'fight_url',
        *[f'{attribute}_{side}' for attribute in ('age', 'height', 'reach') for side in ('red', 'blue')]]
    targets = pd.concat([frame.reindex(columns=preserve) for frame in frames], ignore_index=True)
    original_keys = targets[KEYS].copy()
    # Feature CSVs carry cleaned lowercase names; raw statistical histories keep
    # UFCStats capitalization. Resolve target identities before looking up history.
    cleaner = FeatureEngineering().clean_col
    names = pd.concat([historical.fighter_red, historical.fighter_blue]).dropna().drop_duplicates()
    lookup = dict(zip(cleaner(names), names))
    for column in ('fighter_red', 'fighter_blue'):
        targets[column] = cleaner(targets[column]).map(lookup).fillna(targets[column])
    targets['winner'] = np.nan
    targets['fight_minutes'] = np.nan
    wanted = pd.MultiIndex.from_frame(targets[KEYS])
    historical = historical.loc[~pd.MultiIndex.from_frame(historical[KEYS]).isin(wanted)]
    expanded = apply_rolling_stats(pd.concat([historical, targets], ignore_index=True))
    expanded = expanded.loc[pd.MultiIndex.from_frame(expanded[KEYS]).isin(wanted)]
    fresh = targets[KEYS].merge(expanded, on=KEYS, how='left', validate='one_to_one')
    fresh[KEYS] = original_keys.to_numpy()
    results = []
    protected = set(preserve) | {'winner', 'winner_name', 'method'}
    for frame in frames:
        aligned = frame[KEYS].merge(fresh, on=KEYS, how='left', validate='one_to_one')
        columns = [name for name in fresh if name not in protected]
        result = pd.concat([frame.reset_index(drop=True).drop(columns=frame.columns.intersection(columns)),
                            aligned[columns].reset_index(drop=True)], axis=1)
        results.append(result)
    return results
