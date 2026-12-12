"""Route Kelly reports to matching predictions, policies, and evaluation splits."""
from dataclasses import dataclass
from pathlib import Path

from ufc_betting.config import settings


@dataclass(frozen=True)
class KellyReport:
    probability_model: str
    model_family: str
    split: str
    initial_bankroll: float = 500
    data_dir: Path = settings.data_dir

    def __post_init__(self):
        if self.probability_model not in ('inference', 'regularized'):
            raise ValueError('Unknown probability model')
        if self.model_family not in ('open_models', 'market_models'):
            raise ValueError('Unknown model family')
        if self.split not in ('train', 'val', 'test'):
            raise ValueError('Kelly reports support train, val or test')
        if self.initial_bankroll <= 0:
            raise ValueError('Initial bankroll must be positive')
        object.__setattr__(self, 'data_dir', Path(self.data_dir))

    @property
    def fit_mode(self):
        return 'trainval' if self.split == 'test' else 'train'

    @property
    def predictions_root(self):
        return settings.reports_dir / 'model_predictions' / 'logit'

    @property
    def output_dir(self):
        return (settings.reports_dir / 'backtest_results' / 'logit' /
                self.probability_model / self.model_family)

    def model_for_market(self, market):
        if market not in ('open', 'close1', 'close2'):
            raise ValueError('Unknown odds market')
        return 'open' if self.model_family == 'open_models' else market

    def params_for_market(self, market):
        self.model_for_market(market)
        family = 'open_models' if market == 'open' else self.model_family
        return self.data_dir / 'kelly_params' / self.probability_model / family

    def prediction_path(self, market):
        return (self.predictions_root / self.fit_mode / self.model_for_market(market) /
                self.probability_model / f'{self.split}_with_{market}.csv')


def run_results(report, *, output_dir=None, show_probability_diagnostics=None,
                markets=('open', 'close1', 'close2'), predictions_root=None,
                params_dir=None, predictions=None, betting_params=None):
    """Plot requested markets and return moneyline/parlay frames.

    Custom prediction and parameter roots support isolated experiment reports.
    Defaults preserve the standard three-market report routes.
    """
    markets = tuple(markets)
    if not markets or len(set(markets)) != len(markets):
        raise ValueError('Provide at least one unique market')
    for market in markets:
        report.model_for_market(market)
    if predictions is not None:
        if any(value is not None for value in (output_dir, predictions_root, params_dir)):
            raise ValueError('In-memory reports do not accept file input/output directories')
        if betting_params is None:
            raise ValueError('Supply betting_params for in-memory reports')
        return run_in_memory_results(report, predictions, betting_params, markets,
                                     show_probability_diagnostics)
    if betting_params is not None:
        raise ValueError('Supply predictions with in-memory betting_params')
    from Notebooks.Bets.plot_comparison_results import plot_comparison_results

    results = {}
    for market in markets:
        results[market] = plot_comparison_results(
            fit_mode=report.fit_mode,
            model_type=report.model_for_market(market),
            probability_model=report.probability_model,
            split=report.split,
            odds_type=market,
            initial_bankroll=report.initial_bankroll,
            predictions_root=report.predictions_root if predictions_root is None else predictions_root,
            params_dir=report.params_for_market(market) if params_dir is None else params_dir,
            output_dir=report.output_dir if output_dir is None else output_dir,
            show_probability_diagnostics=show_probability_diagnostics,
        )
    return results


def run_in_memory_results(report, predictions, betting_params, markets,
                          show_probability_diagnostics=False):
    """Use the standard report plots without loading or saving artifacts.

    predictions and betting_params are mappings keyed by execution market.
    Returns the same {market: (moneylines, parlays)} shape as saved reports.
    """
    from ufc_betting.BettingStrategy.inputs.frozen_predictions import read_frozen_predictions
    from ufc_betting.BettingStrategy.inputs.kelly_sim_input import KellySimInput
    from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
    from ufc_betting.BettingStrategy.backtesting.engine import simulate_kelly
    from ufc_betting.BettingStrategy.backtesting.plots import (
        plot_backtest, plot_bankroll_distributions, plot_event_accuracy_distributions,
    )
    results = {}
    for market in markets:
        frame = read_frozen_predictions(predictions[market])
        policy = BettingParams.from_value(betting_params[market])
        opening = None
        if policy.decay_rates is not None:
            if market == 'open' or policy.opening_params is None:
                raise ValueError('Closing decay needs a closing market and opening_params')
            opening = frame[['date', 'fighter_red', 'fighter_blue', 'dec_open_red', 'dec_open_blue']].copy()
        inputs = KellySimInput.from_predictions(
            frame, policy, market, initial_bankroll=report.initial_bankroll,
            calc_parlay=True, opening_data=opening,
        )
        data, kwargs = inputs.to_simulation_args()
        moneylines, parlays = simulate_kelly(data, **kwargs)
        plot_backtest(moneylines, init_bankroll=report.initial_bankroll, path=None)
        plot_bankroll_distributions(moneylines, parlays)
        plot_event_accuracy_distributions(moneylines, parlays, odds_type=market)
        if show_probability_diagnostics:
            from ufc_betting.Results.comparison_calibration import plot_comparison_calibration
            plot_comparison_calibration(moneylines, odds_type=market, period_label=report.split)
        results[market] = (moneylines, parlays)
    return results
