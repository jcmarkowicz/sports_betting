"""Shared setup for saved-run opening and closing filter-result notebooks.

Imports do not simulate, train models, or write files. The existing report
modules retain the filter calculations and the matching dollar-bankroll plots.
"""
from pathlib import Path

import pandas as pd

from Notebooks.Bets.brier_smoothing import BrierAnalysis
from Notebooks.Bets.brier_smoothing import opening_reports, closing_reports
from ufc_betting.BettingStrategy.policies.betting_params import BettingParams


def create_analysis(*, predictions_root, params_dir, probability_model='inference',
                    model_family='open_models', markets=('open', 'close1', 'close2'),
                    window_fights=100):
    """Check an explicit saved run and return its cached filter-analysis object.

    open_models uses the opening model for every execution market. market_models
    uses each market's separately fitted model. Validation uses train/val and test
    uses trainval/test, with the matching training predictions for warm-up.
    Policies come directly from params_dir/<market>.json; no fallback is used.
    """
    analysis = BrierAnalysis(
        predictions=Path(predictions_root).expanduser().resolve(),
        params_root=Path(params_dir).expanduser().resolve(), params_layout='flat',
        probability_model=probability_model, model_family=model_family,
        window_fights=window_fights,
    )
    markets = tuple(markets)
    if not markets or len(set(markets)) != len(markets) or not set(markets) <= {'open', 'close1', 'close2'}:
        raise ValueError('Select unique open, close1, and/or close2 markets')
    print('Predictions:', analysis.predictions)
    print('Kelly policies:', analysis.params_root)
    print('Probability model:', probability_model, '| Model family:', model_family)
    for market in markets:
        policy_path = analysis.params_root / f'{market}.json'
        if not policy_path.is_file():
            raise FileNotFoundError(f'Missing saved Kelly policy: {policy_path}')
        policy = BettingParams.load(policy_path)
        if market != 'open' and (policy.decay_rates is None or policy.opening_params is None):
            raise ValueError(f'{policy_path} needs closing decay_rates and opening_params')
        model = analysis.model_for_market(market)
        histories = {}
        for fit, split in [('train', 'train'), ('train', 'val'), ('trainval', 'train'), ('trainval', 'test')]:
            path = analysis.predictions / fit / model / probability_model / f'{split}_with_{market}.csv'
            if not path.is_file():
                raise FileNotFoundError(f'Missing saved {model}-model predictions: {path}')
            frame = pd.read_csv(path, usecols=['date', 'fighter_red', 'fighter_blue', 'probability_model'])
            if frame.empty or not frame.probability_model.eq(probability_model).all():
                raise ValueError(f'Empty predictions or wrong probability model: {path}')
            frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.normalize()
            if frame[['date', 'fighter_red', 'fighter_blue']].isna().any().any() or frame.duplicated(
                    ['date', 'fighter_red', 'fighter_blue']).any():
                raise ValueError(f'Missing or duplicate fight identities: {path}')
            histories[fit, split] = frame.date
        for fit, split in [('train', 'val'), ('trainval', 'test')]:
            warm, current = histories[fit, 'train'], histories[fit, split]
            if warm.max() >= current.min():
                raise ValueError(f'{fit}/{model}: training warm-up overlaps {split} predictions')
            if not warm.ge(current.min() - pd.DateOffset(years=5)).any():
                raise ValueError(f'{fit}/{model}: training prediction history ends at {warm.max().date()}, '
                                 f'leaving no five-year warm-up before {split}. Restore its full training predictions.')
        print(f'{market}: {model} model | validation=train/val | test=trainval/test')
    return analysis


__all__ = ['create_analysis', 'opening_reports', 'closing_reports']
