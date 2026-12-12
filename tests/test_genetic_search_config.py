"""Configuration imports, Run File support, and check-only execution."""
import io
from contextlib import redirect_stdout
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from ufc_betting.Models.FeatureSelection.GeneticSearch import configured_search as runner
from ufc_betting.Models.FeatureSelection.GeneticSearch import search_config


class GeneticSearchConfigTests(unittest.TestCase):
    def inputs(self, root):
        values = {name: value for name, value in vars(search_config).items() if name.isupper()}
        values.update(TRAIN_INPUT_PATH=root/'train.csv', VALIDATION_INPUT_PATH=root/'val.csv',
            FULL_FEATURES_PATH=root/'full.csv', RANKED_FEATURES_PATH=root/'ranked.csv', OUTPUT_DIR=root/'results')
        frame = pd.DataFrame(dict(date=['2015-01-01', '2024-05-04', '2024-05-11', '2026-02-07'],
            fighter_red=['a', 'b', 'c', 'd'], fighter_blue='blue', winner=[0, 1, 0, 1],
            proba_fair_open_diff=[.1]*4, proba_fair_close1_diff=[.2]*4,
            proba_fair_close2_diff=[.3]*4, x=[1.]*4,
            dec_open_red=2., dec_open_blue=2., dec_close1_red=2., dec_close1_blue=2.,
            dec_close2_red=2., dec_close2_blue=2.))
        frame.iloc[:2].to_csv(values['TRAIN_INPUT_PATH'], index=False)
        frame.iloc[2:].to_csv(values['VALIDATION_INPUT_PATH'], index=False)
        frame.to_csv(values['FULL_FEATURES_PATH'], index=False)
        pd.DataFrame(dict(feature=['x', 'proba_fair_close1_diff', 'unused'],
                          vanish_index=[1, 1, 0])).to_csv(values['RANKED_FEATURES_PATH'], index=False)
        return SimpleNamespace(**values)

    def test_importing_config_does_not_read_data_or_run_search(self):
        with patch.object(pd, 'read_csv', side_effect=AssertionError('Unexpected dataset read')), \
             patch.object(runner, 'run_workflow') as search:
            scope = runpy.run_path(search_config.__file__, run_name='config_import_check')
        self.assertIn('SEARCH_CONFIG', scope)
        search.assert_not_called()

    def test_check_only_loads_inputs_without_fitting_or_creating_output_directory(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.object(runner, 'run_workflow') as search:
            cfg = self.inputs(Path(tmp))
            summary = runner.run_configured_search(cfg, check_only=True)
            self.assertEqual(summary['optional_features'], ['x'])
            self.assertEqual(summary['input_rows'], 4)
            self.assertTrue(summary['periods'])
            self.assertFalse(cfg.OUTPUT_DIR.exists())
            search.assert_not_called()

    def test_runner_passes_current_config_to_search(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.object(runner, 'run_workflow', return_value='result') as search:
            cfg = self.inputs(Path(tmp))
            self.assertEqual(runner.run_configured_search(cfg), 'result')
            kwargs = search.call_args.kwargs
            self.assertIs(kwargs['cfg'], cfg.SEARCH_CONFIG)
            self.assertEqual(kwargs['output_dir'], cfg.OUTPUT_DIR)
            self.assertEqual(kwargs['optional_features'], ['x'])
            self.assertEqual(kwargs['mandatory_features'], ['proba_fair_open_diff'])
            self.assertEqual(kwargs['offered_odds_cols'],
                             tuple(f'dec_{cfg.EVALUATION_MARKET}_{side}' for side in ('red', 'blue')))

    def test_running_config_file_uses_its_own_settings_and_accepts_check(self):
        with patch.object(sys, 'argv', [search_config.__file__, '--check']), \
             patch.object(runner, 'run_configured_search') as run:
            runpy.run_path(search_config.__file__, run_name='__main__')
        run.assert_called_once()
        self.assertTrue(run.call_args.kwargs['check_only'])
        self.assertEqual(Path(run.call_args.args[0].__file__).resolve(), Path(search_config.__file__).resolve())

    def test_package_entry_point_delegates_to_config(self):
        path = Path(search_config.__file__).with_name('__main__.py')
        with patch.object(search_config, 'main') as main:
            runpy.run_path(str(path), run_name='__main__')
        main.assert_called_once_with(None)


if __name__ == '__main__':
    unittest.main()
