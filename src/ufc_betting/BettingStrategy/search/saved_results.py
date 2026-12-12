"""Load trusted Kelly search pickles, including pre-reorganization artifacts."""
from pathlib import Path
import pickle


_LEGACY_MODULES = {
    'ufc_betting.Models.RiskManagement.bayesian_search': 'ufc_betting.BettingStrategy.search.kelly.bayesian_search',
    'ufc_betting.Models.RiskManagement.delayed_bayesian_search': 'ufc_betting.BettingStrategy.search.kelly.delayed_bayesian_search',
    'ufc_betting.Models.RiskManagement.exponential_decay_search': 'ufc_betting.BettingStrategy.search.decay.exponential_decay_search',
    'ufc_betting.Models.RiskManagement.parlay_decay_search': 'ufc_betting.BettingStrategy.search.decay.parlay_decay_search',
    'ufc_betting.Models.RiskManagement.compounded_sensitivity': 'ufc_betting.BettingStrategy.scenario_analysis.compounded_sensitivity',
    'ufc_betting.Models.RiskManagement.event_odds_sensitivity': 'ufc_betting.BettingStrategy.scenario_analysis.event_odds_sensitivity',
    'ufc_betting.Models.RiskManagement.model_switch_evaluation': 'ufc_betting.BettingStrategy.scenario_analysis.model_switch_evaluation',
    'ufc_betting.Models.RiskManagement.odds_sensitivity': 'ufc_betting.BettingStrategy.scenario_analysis.odds_sensitivity',
    'ufc_betting.Models.RiskManagement.opening_ev_targets': 'ufc_betting.BettingStrategy.scenario_analysis.opening_ev_targets',
    'ufc_betting.Models.RiskManagement.parameter_crossover': 'ufc_betting.BettingStrategy.scenario_analysis.parameter_crossover',
    'ufc_betting.Models.RiskManagement.parlay_switch_evaluation': 'ufc_betting.BettingStrategy.scenario_analysis.parlay_switch_evaluation',
    'ufc_betting.Models.RiskManagement.parlay_switch_sensitivity': 'ufc_betting.BettingStrategy.scenario_analysis.parlay_switch_sensitivity',
    'ufc_betting.Models.RiskManagement.target_ev_bankroll': 'ufc_betting.BettingStrategy.scenario_analysis.target_ev_bankroll',
    'ufc_betting.Models.RiskManagement.uneven_odds_sensitivity': 'ufc_betting.BettingStrategy.scenario_analysis.uneven_odds_sensitivity',
    'ufc_betting.Models.RiskManagement.historical_ev_plots': 'ufc_betting.Models.LineMovement.historical_ev_plots',
    'ufc_betting.Models.RiskManagement.intermediate_ev_plots': 'ufc_betting.Models.LineMovement.intermediate_ev_plots',
    'ufc_betting.Models.RiskManagement.intermediate_odds_plots': 'ufc_betting.Models.LineMovement.intermediate_odds_plots',
    'ufc_betting.Models.RiskManagement.lead_time_backtest': 'ufc_betting.Models.LineMovement.lead_time_backtest',
    'ufc_betting.Models.RiskManagement.lead_time_comparison': 'ufc_betting.Models.LineMovement.lead_time_comparison',
    'ufc_betting.Models.RiskManagement.line_movement_kelly': 'ufc_betting.Models.LineMovement.line_movement_kelly',
    'ufc_betting.Models.RiskManagement.six_day_odds_ev': 'ufc_betting.Models.LineMovement.six_day_odds_ev',
    'ufc_betting.Models.RiskManagement.odds_classification': 'ufc_betting.Models.LineMovement.odds_classification',
    'ufc_betting.Models.RiskManagement.open_model_close1_input': 'ufc_betting.BettingStrategy.inputs.open_model_close1_input',
    'ufc_betting.Models.RiskManagement.delayed_walk_forward_logit': 'ufc_betting.Models.logit.training.delayed_walk_forward_logit',
    'ufc_betting.Models.RiskManagement.validation_bayesian_search_logit': 'ufc_betting.BettingStrategy.workflows.validation_bayesian_search_logit',
    'ufc_betting.BettingStrategy.betting_params': 'ufc_betting.BettingStrategy.policies.betting_params',
    'ufc_betting.BettingStrategy.Backtest.kelly_sim_input': 'ufc_betting.BettingStrategy.inputs.kelly_sim_input',
    'ufc_betting.BettingStrategy.MonteCarlo.compact_paths': 'ufc_betting.BettingStrategy.paths.compact_paths',
    'ufc_betting.BettingStrategy.Scaling.event_scaling': 'ufc_betting.BettingStrategy.policies.event_scaling',
    'ufc_betting.Search.kelly_params.frozen_betting': 'ufc_betting.BettingStrategy.search.kelly.frozen_betting',
    'ufc_betting.Search.decay_params.exponential_decay': 'ufc_betting.BettingStrategy.search.decay.exponential_decay',
    'ufc_betting.Search.decay_params.parlay_decay': 'ufc_betting.BettingStrategy.search.decay.parlay_decay',
}


class _SearchResultUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        return super().find_class(_LEGACY_MODULES.get(module, module), name)


def load_search_results(path):
    """Read a trusted, uncompressed search-results .pkl without rewriting it.

    Pickles can execute code; only load artifacts from a trusted source.
    Old object locations are mapped to their current modules at load time.
    """
    with Path(path).open('rb') as stream:
        return _SearchResultUnpickler(stream).load()
