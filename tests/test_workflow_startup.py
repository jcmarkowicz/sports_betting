"""Both CI startup checks are read-only and tolerate regenerated build metadata."""
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import pandas as pd

from ufc_betting.DataPipeline.dataset_workers.workflow_smoke import smoke


class WorkflowStartupTests(unittest.TestCase):
    def test_generated_install_metadata_is_untracked_and_ignored(self):
        project=Path(__file__).resolve().parents[1]
        tracked=subprocess.run(['git','ls-files','--','src/ufc_betting.egg-info'],
                               cwd=project,capture_output=True,text=True,check=True)
        self.assertEqual(tracked.stdout,'')
        ignored=subprocess.run(['git','check-ignore','--no-index','src/ufc_betting.egg-info/SOURCES.txt'],
                               cwd=project,capture_output=True)
        self.assertEqual(ignored.returncode,0)

    def test_both_startup_checks_avoid_scraping_or_publication(self):
        for name in ('scraping','results'):
            with self.subTest(workflow=name), \
                 patch('ufc_betting.DataPipeline.dataset_workers.workflow_smoke.PublicationBatch') as publication, \
                 patch('ufc_betting.DataPipeline.dataset_workers.workflow_smoke.check_models') as models, \
                 patch('ufc_betting.DataPipeline.dataframes.stats.StatsRepository.load_combined',return_value=pd.DataFrame({'x':[1]})), \
                 patch('ufc_betting.DataPipeline.dataframes.odds.OddsRepository.load_combined',return_value=pd.DataFrame({'x':[1]})), \
                 patch('ufc_betting.DataPipeline.dataframes.moneylines.MoneylineDataFrame.from_history_file'), \
                 patch('ufc_betting.DataPipeline.dataframes.parlays.ParlayDataFrame.from_history_file'), \
                 patch('selenium.webdriver.Chrome') as browser:
                result=smoke(name)
            self.assertEqual(result['workflow'],name)
            models.assert_called_once()
            browser.assert_not_called()
            publication.return_value.__enter__.return_value.publish.assert_not_called()

    def test_dirty_checkout_stops_before_model_loading(self):
        with patch('ufc_betting.DataPipeline.dataset_workers.workflow_smoke.PublicationBatch') as publication, \
             patch('ufc_betting.DataPipeline.dataset_workers.workflow_smoke.check_models') as models:
            publication.return_value.__enter__.side_effect=RuntimeError('dirty checkout')
            with self.assertRaisesRegex(RuntimeError,'dirty checkout'):
                smoke('results')
        models.assert_not_called()

    def test_browser_probe_closes_without_navigating(self):
        with patch('ufc_betting.DataPipeline.dataset_workers.workflow_smoke.PublicationBatch'), \
             patch('ufc_betting.DataPipeline.dataset_workers.workflow_smoke.check_models'), \
             patch('ufc_betting.DataPipeline.dataframes.stats.StatsRepository.load_combined',return_value=pd.DataFrame({'x':[1]})), \
             patch('ufc_betting.DataPipeline.dataframes.odds.OddsRepository.load_combined',return_value=pd.DataFrame({'x':[1]})), \
             patch('selenium.webdriver.Chrome') as factory:
            factory.return_value.capabilities={'browserVersion':'smoke-browser'}
            result=smoke('scraping',check_browser=True)
        self.assertEqual(result['chrome'],'smoke-browser')
        factory.return_value.get.assert_not_called()
        factory.return_value.quit.assert_called_once()

    def test_workflows_run_smoke_after_one_install_and_before_scraping(self):
        root=Path(__file__).resolve().parents[1]
        for filename,mode,entry in [
            ('run_script.yml','scraping','python -m ufc_betting.DataPipeline.dataset_workers.build_datasets_github'),
            ('run_results_tracking.yml','results','python -m ufc_betting.Results.results_tracking')]:
            text=(root/'.github/workflows'/filename).read_text()
            self.assertLess(text.index('pip install -r requirements.txt'),text.index(f'workflow_smoke {mode}'))
            self.assertLess(text.index(f'workflow_smoke {mode}'),text.index(entry))
            self.assertNotIn('python -m pip install -e .',text)


if __name__ == '__main__':
    unittest.main()
