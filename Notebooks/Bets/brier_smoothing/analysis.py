"""Shared Brier scoring, simulation, and causal event filters.

Each BrierAnalysis owns its configuration and simulation cache. Importing this
module performs no simulations or filesystem writes.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ufc_betting.Results.test_simulation import simulate_saved_predictions

KEYS = ['date', 'fighter_red', 'fighter_blue']

def event_period(frame, period='Validation'):
    """Select the evaluation period without mixing its performance with other splits."""
    if period not in ('Validation', 'Test', 'Combined'):
        raise ValueError('Period must be Validation, Test or Combined')
    return frame if period == 'Combined' else frame.loc[frame.split.eq(period)]

def score_fights(frame, market):
    """Score settled, valid-odds fights in stable event-date order."""
    frame = frame.copy()
    frame['date'] = pd.to_datetime(frame.date).dt.normalize()
    p = pd.to_numeric(frame.proba_red, errors='coerce')
    r = pd.to_numeric(frame[f'dec_{market}_red'], errors='coerce')
    b = pd.to_numeric(frame[f'dec_{market}_blue'], errors='coerce')
    valid = frame.winner.isin([0, 1]) & p.between(0, 1) & np.isfinite(r) & np.isfinite(b) & r.gt(1) & b.gt(1)
    q = 1 / r / (1 / r + 1 / b)
    frame = frame.loc[valid].copy()
    frame['vegas_actual'] = (q.loc[valid] - frame.winner) ** 2
    frame['vegas_expected'] = q.loc[valid] * (1 - q.loc[valid])
    frame['model_brier'] = (p.loc[valid] - frame.winner) ** 2
    frame['excess'] = frame.vegas_actual - frame.vegas_expected
    frame['advantage'] = frame.vegas_actual - frame.model_brier
    return frame.sort_values('date', kind='stable').reset_index(drop=True)

def metrics(returns):
    """Summarize event returns supplied as percentages, including drawdown."""
    r = np.asarray(returns, float) / 100
    assert np.isfinite(r).all() and (r > -1).all()
    wealth = np.r_[1.0, np.cumprod(1 + r)]
    return dict(events=len(r), geometric_growth_pct=100 * np.expm1(np.log1p(r).mean()), average_return_pct=100 * r.mean(), volatility_pp=100 * r.std(ddof=1), worst_event_pct=100 * r.min(), max_drawdown_pct=-100 * (wealth / np.maximum.accumulate(wealth) - 1).min(), final_wealth=wealth[-1])

@dataclass
class BrierAnalysis:
    """Analysis settings shared by opening and closing reports.

    Paths are explicit so callers can use another prediction/policy dataset.
    Scenario sweeps copy these settings and share only the simulation cache;
    smoothing changes never trigger unnecessary resimulations.
    """

    predictions: Path
    params_root: Path
    probability_model: str = 'inference'
    model_family: str = 'open_models'
    window_fights: int = 100
    flat_band: float = .02
    smooth_span: int = 5
    smooth_method: str = 'EWMA'
    slope_events: int = 5
    vol_events: int = 10
    brier_min_events: int = 20
    brier_ridge: float = 10.
    opening_flat_band: float = .03
    params_layout: str = 'families'
    _simulation_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self):
        self.predictions = Path(self.predictions)
        self.params_root = Path(self.params_root)
        if self.probability_model not in {'inference', 'regularized'}:
            raise ValueError(f'Unknown probability model: {self.probability_model}')
        if self.model_family not in {'open_models', 'market_models'}:
            raise ValueError(f'Unknown model family: {self.model_family}')
        if self.params_layout not in {'families', 'flat'}:
            raise ValueError('params_layout must be families or flat')

    def model_for_market(self, market):
        return 'open' if self.model_family == 'open_models' else market

    def strategy_moneylines(self, market, fit, split, model_type=None):
        """Simulate the selected saved policy; return a copy with datetime dates."""
        model_type = self.model_for_market(market) if model_type is None else model_type
        directory = (self.params_root if self.params_layout == 'flat' else
                     self.params_root / ('open_models' if market == 'open' or model_type == 'open' else 'market_models'))
        policy = directory / f'{market}.json'
        prediction = self.predictions / fit / model_type / self.probability_model / f'{split}_with_{market}.csv'
        if not policy.is_file():
            raise FileNotFoundError(f'Missing search results: {policy}. Run run_search.py first; no legacy parameters are substituted.')
        key = (str(policy), policy.stat().st_mtime_ns, str(prediction), prediction.stat().st_mtime_ns)
        if key not in self._simulation_cache:
            self._simulation_cache[key] = simulate_saved_predictions(market, initial_bankroll=500, split=split, model_type=model_type, predictions_path=prediction, params_dir=directory, use_decay=market != 'open')[0]
        moneylines = self._simulation_cache[key].copy()
        moneylines['date'] = pd.to_datetime(moneylines['date']).dt.normalize()
        return moneylines

    def opening_event_filter(self):
        """Build the opening gate using only information before each event."""
        rows = []
        train_end = pd.to_datetime(pd.read_csv(self.predictions / 'train' / 'open' / self.probability_model / 'train_with_open.csv').date).max()
        for label, fit, split, prefix in [('Validation', 'train', 'val', 'train_val'), ('Test', 'trainval', 'test', 'trainval_test')]:
            root = self.predictions / fit / 'open' / self.probability_model
            warm = score_fights(pd.read_csv(root / 'train_with_open.csv'), 'open')
            pred = pd.read_csv(root / f'{split}_with_open.csv', parse_dates=['date'])
            saved = self.strategy_moneylines('open', fit, split)
            current = score_fights(saved[KEYS].merge(pred, on=KEYS, validate='one_to_one', sort=False), 'open')
            history = pd.concat([warm, current], ignore_index=True).sort_values('date', kind='stable')
            history['rolling'] = history.advantage.rolling(self.window_fights, min_periods=self.window_fights).mean()
            ends = history.groupby('date')['rolling'].last().dropna()
            smoothed = ends.ewm(span=self.smooth_span, adjust=False).mean() if self.smooth_method == 'EWMA' else ends.rolling(self.smooth_span, min_periods=self.smooth_span).mean()
            t = np.arange(self.slope_events, dtype=float)
            t -= t.mean()
            slopes = smoothed.rolling(self.slope_events).apply(lambda v: np.dot(t, v) / np.dot(t, t), raw=True)
            sd = smoothed.loc[smoothed.index <= train_end].std(ddof=1)
            dates = pd.DatetimeIndex(sorted(saved.date.unique()))
            part = pd.DataFrame({'opening_prior_slope': slopes.shift(1).reindex(dates) / sd, 'opening_source_date': pd.Series(ends.index, index=ends.index).shift(1).reindex(dates)})
            assert part.notna().all().all() and (part.opening_source_date < part.index).all()
            part['opening_keep'] = part.opening_prior_slope.abs().gt(self.opening_flat_band)
            rows.append(part)
        result = pd.concat(rows).sort_index()
        assert result.index.is_unique and result.opening_keep.any()
        return result

    def analyze_closing(self, market, model_type=None):
        """Return histories, event features, filtered returns, and stake scalers.

        Despite the historical name, this supports opening and closing markets.
        Validation uses train-only predictions; test uses the trainval refit.
        Trend features and scaling decisions use strictly earlier events.
        """
        model_type = self.model_for_market(market) if model_type is None else model_type
        band = self.opening_flat_band if market == 'open' else self.flat_band
        histories = {}
        parts = []
        train_end = pd.to_datetime(pd.read_csv(self.predictions / 'train' / 'open' / self.probability_model / 'train_with_open.csv').date).max()
        for label, fit, split, prefix in [('Validation', 'train', 'val', 'train_val'), ('Test', 'trainval', 'test', 'trainval_test')]:
            root = self.predictions / fit / model_type / self.probability_model
            pred = pd.read_csv(root / f'{split}_with_{market}.csv', parse_dates=['date'])
            warm = score_fights(pd.read_csv(root / f'train_with_{market}.csv'), market)
            saved = self.strategy_moneylines(market, fit, split, model_type)
            if 'probability_model' not in pred.columns:
                raise ValueError(f'Missing probability_model metadata in {root}; use verified Logit exports')
            assert pred['probability_model'].eq(self.probability_model).all()
            saved['date'] = saved.date.dt.normalize()
            pred['date'] = pred.date.dt.normalize()
            check = saved.merge(pred[KEYS + ['proba_red']], on=KEYS, how='outer', validate='one_to_one', indicator=True, suffixes=('', '_reference'))
            assert check['_merge'].eq('both').all()
            saved_p = check.proba_red if 'proba_red' in saved else check.choice_proba.where(check.pred_winner.eq(1), 1 - check.choice_proba)
            reference = check.proba_red_reference if 'proba_red' in saved else check.proba_red
            np.testing.assert_allclose(saved_p, reference, atol=1e-10)
            current = score_fights(saved[KEYS].merge(pred, on=KEYS, validate='one_to_one', sort=False), market)
            assert warm.date.max() < current.date.min()
            history = pd.concat([warm, current], ignore_index=True).sort_values('date', kind='stable').reset_index(drop=True)
            for col in ['vegas_actual', 'vegas_expected', 'excess', 'advantage']:
                history['rolling_' + col] = history[col].rolling(self.window_fights, min_periods=self.window_fights).mean()
            histories[label] = history
            endpoints = history.groupby('date').rolling_advantage.last().dropna()
            event_brier = history.groupby('date').vegas_actual.mean()
            smooth = endpoints.ewm(span=self.smooth_span, adjust=False).mean() if self.smooth_method == 'EWMA' else endpoints.rolling(self.smooth_span, min_periods=self.smooth_span).mean()
            t = np.arange(self.slope_events, dtype=float)
            t -= t.mean()
            slope = smooth.rolling(self.slope_events).apply(lambda v: np.dot(t, v) / np.dot(t, t), raw=True)
            sd = smooth.loc[smooth.index <= train_end].std(ddof=1)
            assert sd > 0
            cols = ['bankroll_postevent', 'event_payout_money_line', 'parlay_net', 'event_total_fstar']
            assert saved.groupby('date')[cols].nunique(dropna=False).le(1).all().all()
            event = saved.groupby('date')[cols].first().sort_index()
            profit = event.event_payout_money_line + event.parlay_net
            start = event.bankroll_postevent - profit
            assert start.gt(0).all()
            np.testing.assert_allclose(start.iloc[1:], event.bankroll_postevent.iloc[:-1], rtol=1e-08, atol=1e-08)
            part = pd.DataFrame(index=event.index)
            part['return_pct'] = 100 * profit / start
            part['stake_fraction'] = event.event_total_fstar
            assert part.stake_fraction.between(0, 1 + 1e-10).all()
            part['prior_advantage'] = endpoints.shift(1).reindex(part.index)
            # Shift before aligning to avoid using an event's own outcomes.
            part['prior_brier'] = event_brier.shift(1).reindex(part.index)
            part['slope'] = slope.shift(1).reindex(part.index) / sd
            part['source_date'] = pd.Series(endpoints.index, index=endpoints.index).shift(1).reindex(part.index)
            part['five_year_mean'] = [endpoints.loc[(endpoints.index >= date - pd.DateOffset(years=5)) & (endpoints.index < date)].mean() for date in part.index]
            part['regime'] = np.where(part.prior_advantage > part.five_year_mean, 'Above mean', 'At/below mean')
            part['trend'] = np.select([part.slope > band, part.slope < -band], ['Uptrend', 'Downtrend'], default='Flat')
            part['split'] = label
            assert part.notna().all().all() and (part.source_date < part.index).all()
            part['opening_prior_slope'] = part['slope']
            parts.append(part)
        all_events = pd.concat(parts).sort_index()
        assert all_events.index.is_unique
        all_events['opening_keep'] = all_events.trend.ne('Flat')
        active = all_events.loc[all_events.opening_keep].copy()
        decisions = []
        for date, row in all_events.iterrows():
            # Preserve all prior events for volatility, including flat events.
            past = all_events.loc[all_events.index < date]
            target = past.loc[past.regime.eq('Above mean') & past.trend.ne('Flat')].tail(self.vol_events)
            own = past.loc[past.regime.eq(row.regime)].tail(self.vol_events)
            vol = 1.0
            if len(target) == self.vol_events and len(own) == self.vol_events:
                denom = own.return_pct.std(ddof=1)
                vol = min(1.0, target.return_pct.std(ddof=1) / denom) if denom > 1e-12 else 1.0
            training = active.loc[active.index < date]
            # Brier scaling is trained only on earlier retained events.
            brier = 1.0
            prediction = baseline = np.nan
            if len(training) >= self.brier_min_events:
                x = training.prior_brier.to_numpy()
                y = training.return_pct.to_numpy()
                baseline = y.mean()
                prediction = baseline
                if x.std() > 1e-12:
                    z = (x - x.mean()) / x.std()
                    coef = max(0.0, np.dot(z, y - baseline) / (np.dot(z, z) + self.brier_ridge))
                    prediction = baseline + coef * (row.prior_brier - x.mean()) / x.std()
                brier = float(np.clip(prediction / baseline, 0, 1)) if baseline > 1e-12 else float(prediction > 0)
            decisions.append(dict(date=date, vol_multiplier=vol, brier_multiplier=brier, combined_multiplier=vol * brier, predicted_return_pct=prediction, baseline_return_pct=baseline))
        all_scalers = pd.DataFrame(decisions).set_index('date')
        active = active.join(all_scalers)
        local_scalers = active[['vol_multiplier', 'brier_multiplier', 'combined_multiplier']].copy()
        for variant, factor in [('Volatility only', 'vol_multiplier'), ('Prior-Brier reductions', 'brier_multiplier'), ('Combined', 'combined_multiplier')]:
            assert active[factor].between(0, 1).all()
            assert (active[factor] * active.stake_fraction <= 1 + 1e-10).all()
            active[variant] = active.return_pct * active[factor]
        active['Original'] = active.return_pct
        records = []
        for split, part in [('Combined period', active), *list(active.groupby('split', sort=False))]:
            for variant in ['Original', 'Prior-Brier reductions', 'Volatility only', 'Combined']:
                records.append(dict(market=market, split=split, strategy=variant, **metrics(part[variant])))
        summary = pd.DataFrame(records)
        return dict(events=all_events, filtered=active, metrics=summary, histories=histories, local_scalers=local_scalers, all_scalers=all_scalers)

