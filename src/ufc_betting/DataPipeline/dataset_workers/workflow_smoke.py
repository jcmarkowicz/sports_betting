"""Read-only startup smoke tests shared by both GitHub workflows.

No event navigation, scraping, training, email, result updates or publication.
The optional browser check opens and closes an empty headless Chrome session.
"""
import argparse
import importlib
import json
from importlib.metadata import version

from ufc_betting.config import settings
from ufc_betting.DataPipeline.utils.github_utils import PublicationBatch
from ufc_betting.UpcomingPicks.generate_bets import check_models


def smoke(workflow, *, check_browser=False):
    entries = {
        'scraping': 'ufc_betting.DataPipeline.dataset_workers.build_datasets_github',
        'results': 'ufc_betting.Results.results_tracking',
    }
    if workflow not in entries:
        raise ValueError('workflow must be scraping or results')
    # Keep the safety guard: startup must identify dirty paths before expensive
    # work, rather than resetting/discarding files or weakening publication checks.
    with PublicationBatch():
        pass
    dependencies = {name: version(name) for name in
                    ('numpy', 'pandas', 'scikit-learn', 'statsmodels', 'selenium', 'plotly')}
    print('[smoke] dependencies:', json.dumps(dependencies), flush=True)
    importlib.import_module(entries[workflow])
    if workflow == 'scraping':
        importlib.import_module('ufc_betting.Frontend.build_reports')
        importlib.import_module('ufc_betting.Frontend.refresh_upcoming')
    check_models()
    from ufc_betting.DataPipeline.dataframes.stats import StatsRepository
    from ufc_betting.DataPipeline.dataframes.odds import OddsRepository
    stats = StatsRepository(settings.stats_history_file, settings.non_merged_stats_file).load_combined()
    odds = OddsRepository(settings.odds_history_file, settings.non_merged_odds_file).load_combined()
    if stats.empty or odds.empty:
        raise ValueError('Workflow startup requires nonempty saved statistics and odds history')
    if workflow == 'results':
        from ufc_betting.DataPipeline.dataframes.moneylines import MoneylineDataFrame
        from ufc_betting.DataPipeline.dataframes.parlays import ParlayDataFrame
        MoneylineDataFrame.from_history_file(settings.ml_history_file)
        ParlayDataFrame.from_history_file(settings.parlay_history_file)
    report = dict(workflow=workflow, dependencies=dependencies,
                  historical_stats=len(stats), historical_odds=len(odds))
    if check_browser:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        options = Options()
        for flag in ('--headless=new', '--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'):
            options.add_argument(flag)
        driver = webdriver.Chrome(options=options)
        try:
            report['chrome'] = driver.capabilities.get('browserVersion')
        finally:
            driver.quit()
    print(f'[smoke] {workflow} startup passed:', json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=('scraping', 'results'))
    parser.add_argument('--check-browser', action='store_true')
    args = parser.parse_args()
    smoke(args.workflow, check_browser=args.check_browser)
