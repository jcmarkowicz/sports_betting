"""Saved Kelly search artifacts survive package reorganization."""
from pathlib import Path
import pickle
import tempfile
import unittest

from ufc_betting.BettingStrategy.inputs.kelly_sim_input import KellySimInput
from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
from ufc_betting.BettingStrategy.search.saved_results import load_search_results


class SearchResultCompatibilityTests(unittest.TestCase):
    def test_relocated_risk_search_classes_load_from_old_pickles(self):
        from ufc_betting.BettingStrategy.search.kelly.bayesian_search import TwoStageSearchResult
        from ufc_betting.BettingStrategy.search.decay.exponential_decay_search import MoneylineDecaySearch

        payload = [TwoStageSearchResult, MoneylineDecaySearch]
        current = pickle.dumps(payload, protocol=0)
        legacy = current.replace(
            b'ufc_betting.BettingStrategy.search.kelly.bayesian_search',
            b'ufc_betting.Models.RiskManagement.bayesian_search',
        ).replace(
            b'ufc_betting.BettingStrategy.search.decay.exponential_decay_search',
            b'ufc_betting.Models.RiskManagement.exponential_decay_search',
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'legacy.pkl'
            path.write_bytes(legacy)
            self.assertEqual(load_search_results(path), payload)
            self.assertEqual(path.read_bytes(), legacy)

    def test_current_and_legacy_class_locations(self):
        payload = {'betting_params': BettingParams(), 'input_class': KellySimInput}
        current = pickle.dumps(payload, protocol=0)
        legacy = current.replace(
            b'ufc_betting.BettingStrategy.policies.betting_params',
            b'ufc_betting.BettingStrategy.betting_params',
        ).replace(
            b'ufc_betting.BettingStrategy.inputs.kelly_sim_input',
            b'ufc_betting.BettingStrategy.Backtest.kelly_sim_input',
        )
        with tempfile.TemporaryDirectory() as directory:
            for name, data in [('current', current), ('legacy', legacy)]:
                with self.subTest(name=name):
                    path = Path(directory) / f'{name}.pkl'
                    path.write_bytes(data)
                    loaded = load_search_results(path)
                    self.assertEqual(loaded['betting_params'], payload['betting_params'])
                    self.assertIs(loaded['input_class'], KellySimInput)
                    self.assertEqual(path.read_bytes(), data)
