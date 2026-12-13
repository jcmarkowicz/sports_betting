"""Real inference, settlement, plots and Git publication in a disposable repository.

Only the network/feature input boundary is replaced with two saved event cards.
The full-history feature build is covered by the separate isolated replay.
"""
from contextlib import ExitStack, contextmanager, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd

import ufc_betting.config as configuration
from ufc_betting.Frontend import registry  # Resolve read-only bundles before patching output paths.
from ufc_betting.Results import results_tracking
from ufc_betting.Frontend.report_storage import read_table, asset_bytes


PROJECT = Path(__file__).resolve().parents[1]
FIXTURE = PROJECT / 'tests/fixtures/results_tracking/events.csv'


@contextmanager
def environment_value(name, value):
    # Change only our two output variables. Replacing os.environ wholesale can
    # unset unrelated empty Git config values on Python 3.11/Windows.
    original = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if original is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = original


class ResultsWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / 'checkout'
        self.root.mkdir()
        self.remote = self.root.parent / 'remote.git'
        self.recovery = self.root.parent / 'recovery.zip'
        old_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, old_cwd)
        self.git('init', '--bare', str(self.remote))
        self.git('init', '-b', 'main')
        self.git('config', 'user.name', 'Workflow test')
        self.git('config', 'user.email', 'test@example.invalid')
        # Read real pinned models/predictions; keep every generated report local.
        shutil.copytree(PROJECT / 'frontend_models', self.root / 'frontend_models',
                        ignore=shutil.ignore_patterns('reports', 'lasso', 'last_build.json'))
        self.old_report = self.root / 'frontend_models/genetic_search_001/reports/live/0123456789abcdef/old.csv'
        self.old_report.parent.mkdir(parents=True)
        self.old_report.write_text('obsolete report\n')
        (self.root / '.gitignore').write_bytes((PROJECT / '.gitignore').read_bytes())
        self.expired = self.root / 'Data/bets/parlays/parlay_all_2026-02-21.csv'
        self.expired.parent.mkdir(parents=True)
        self.expired.write_text('old upcoming wager\n')
        self.future = self.expired.with_name('parlay_all_2099-01-01.csv')
        self.future.write_text('retain future wagers\n')
        self.git('add', '.')
        self.git('commit', '-m', 'Initial data and production ignore rules')
        self.git('remote', 'add', 'origin', str(self.remote))
        self.git('push', 'origin', 'main')
        self.base = self.git('rev-parse', 'HEAD')
        features = pd.read_csv(FIXTURE, parse_dates=['date'])
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(configuration, 'PROJECT_ROOT', self.root))
        stack.enter_context(patch.object(configuration.config, 'test_feats_file',
                                       self.root / 'Data/test_data/test_data.csv'))
        stack.enter_context(environment_value('SPORTS_BETTING_DATA_DIR', str(self.root / 'Data')))
        stack.enter_context(environment_value('RESULTS_PUBLICATION_RECOVERY', str(self.recovery)))
        stack.enter_context(patch.object(results_tracking, 'get_missing_stats',
                                        return_value=(pd.DataFrame(), pd.DataFrame(), features)))
        stack.enter_context(patch('matplotlib.pyplot.show'))
        self.console = io.StringIO()
        stack.enter_context(redirect_stdout(self.console))

    def git(self, *args):
        result = subprocess.run(['git', *args], capture_output=True, text=True)
        if result.returncode:
            self.fail(f'git {args}: {result.stdout}{result.stderr}')
        return result.stdout.strip()

    def remote_head(self):
        return self.git('--git-dir', str(self.remote), 'rev-parse', 'main')

    def test_complete_results_reports_publication_and_repeat_run(self):
        results_tracking.main()
        self.assertNotEqual(self.remote_head(), self.base)
        self.assertEqual(self.remote_head(), self.git('rev-parse', 'HEAD'))
        self.assertEqual(self.git('status', '--porcelain', '--untracked-files=no'), '')
        self.assertFalse(self.expired.exists())
        self.assertFalse(self.old_report.exists())
        self.assertEqual(self.git('ls-files', '--', self.old_report.relative_to(self.root).as_posix()), '')
        self.assertEqual(self.future.read_text(), 'retain future wagers\n')

        settings = configuration.settings
        ml = pd.read_csv(settings.ml_history_file, parse_dates=['date'])
        pl = pd.read_csv(settings.parlay_history_file, parse_dates=['date'])
        balances = pd.read_csv(settings.bankroll_returns_file)
        self.assertEqual(len(ml), 27)
        self.assertEqual(len(balances), 2)
        self.assertFalse(ml.duplicated(['date', 'fighter_red', 'fighter_blue']).any())
        for market in ('open', 'close1', 'close2'):
            singles = (ml[f'net_stake_{market}'].abs() * ml[f'net_odds_{market}']).groupby(ml.date).sum()
            tickets = pl.groupby('date').first()
            fractions = singles.add(tickets[f'net_stake_{market}'].abs() * tickets[f'net_odds_{market}'],
                                    fill_value=0).reindex(pd.to_datetime(balances.date)).fillna(0)
            np.testing.assert_allclose(balances[f'bankroll_{market}'], 500 * (1 + fractions).cumprod())
        plots = [settings.bankroll_returns_plot_file] + [
            settings.data_dir / 'images/plot_pngs' / f'live_{market}_{suffix}.png'
            for market in ('open', 'close1', 'close2')
            for suffix in ('backtest', 'bankroll_distributions', 'event_accuracy')
        ]
        for path in plots:
            self.assertGreater(path.stat().st_size, 0)
            self.assertTrue(self.git('ls-files', '--', path.relative_to(self.root).as_posix()))
        for name in ('prediction_accuracies.csv', 'bet_types.csv'):
            self.assertGreater((settings.betting_results_dir / name).stat().st_size, 0)
        bundle = self.root / 'frontend_models/genetic_search_001'
        live = json.loads((bundle / 'reports/index.json').read_text())['sections']['live']
        for item in live['items']:
            self.assertTrue(self.git('ls-files', '--', (bundle / item['path']).relative_to(self.root).as_posix()))
            if item['title'] == 'Live prediction accuracy':
                accuracy = read_table(bundle / item['path'], item.get('member'))
                self.assertIn('Underdog wager accuracy (%)', accuracy)
                self.assertNotIn('tracked_fights', accuracy)
                self.assertEqual(item['coverage']['last_date'], '2026-02-28')
        for market in ('open', 'close1', 'close2'):
            items = [item for item in live['items'] if item.get('market') == market]
            position = next(i for i, item in enumerate(items) if item['title'] == 'Bankroll and cumulative results')
            plot, summary = items[position:position + 2]
            self.assertEqual(summary['title'], 'Total bankroll statistics')
            chart = json.loads(asset_bytes(bundle / plot['path'], plot['member']))
            statistics = read_table(bundle / summary['path'], summary['member'])
            self.assertEqual(len(chart['data']), 15)
            self.assertEqual(len(statistics), 5)
            self.assertEqual(statistics.Strategy.tolist(), [
                'Raw (saved controls, no filter)', '25% Kelly (independent)',
                '50% Kelly (independent)', 'Selected filter (saved policy)', 'Average (equal-weight blend)'])
            raw = next(item for item in items if item['title'] == 'Compounded live event results'
                       and item.get('pair') == 'raw')
            raw_events = read_table(bundle / raw['path'], raw['member'])
            comparison = next(item for item in items
                if item['title'] == 'Live comparison path | Raw (saved controls, no filter)')
            raw_path = read_table(bundle / comparison['path'], comparison['member'])
            np.testing.assert_allclose(raw_path.bankroll, raw_events.bankroll_postevent)
            np.testing.assert_allclose(raw_path.moneyline_profit, raw_events.event_payout_money_line)
            np.testing.assert_allclose(raw_path.parlay_profit, raw_events.parlay_net)
            self.assertEqual(chart['layout']['plot_bgcolor'], '#1C2A3D')
            self.assertFalse(any('milestone' in annotation['text'].lower()
                                 for annotation in chart['layout']['annotations']))
            # Plotly may store numeric vectors in its binary-array representation.
            from ufc_betting.Frontend.plotly_reports import load_plotly_report
            import base64
            figure = load_plotly_report(json.dumps(chart))
            for row, trace in zip(statistics.itertuples(index=False, name=None), figure.data[::3]):
                values = trace.y
                if isinstance(values, dict):
                    values = np.frombuffer(base64.b64decode(values['bdata']), dtype=values['dtype'])
                self.assertAlmostEqual(row[2], float(values[-1]))

        published = self.git('rev-parse', 'HEAD')
        table_hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in settings.betting_results_dir.glob('*.csv')}
        results_tracking.main()
        self.assertEqual(self.git('rev-parse', 'HEAD'), published)
        self.assertEqual(self.remote_head(), published)
        self.assertEqual(table_hashes, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                       for path in settings.betting_results_dir.glob('*.csv')})

    def test_report_failure_preserves_results_without_publishing(self):
        with patch.object(results_tracking, 'plot_returns', side_effect=RuntimeError('report failed')):
            with self.assertRaisesRegex(RuntimeError, 'report failed'):
                results_tracking.main()
        self.assertEqual(self.remote_head(), self.base)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.base)
        self.assertEqual(self.git('diff', '--cached', '--name-only'), '')
        with zipfile.ZipFile(self.recovery) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            self.assertFalse(manifest['computation_complete'])
            for name in ('moneyline_results.csv', 'parlay_results.csv', 'bankroll_returns.csv'):
                self.assertIn('files/Data/bets/betting_results/' + name, archive.namelist())
            self.assertIn('Data/bets/parlays/parlay_all_2026-02-21.csv', manifest['deleted'])

    def test_live_refresh_failure_prevents_partial_publication(self):
        with patch.object(results_tracking, 'refresh_live', side_effect=RuntimeError('live build failed')):
            with self.assertRaisesRegex(RuntimeError, 'live build failed'):
                results_tracking.main()
        self.assertEqual(self.remote_head(), self.base)
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.base)
        self.assertEqual(self.git('diff', '--cached', '--name-only'), '')
        with zipfile.ZipFile(self.recovery) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            self.assertFalse(manifest['computation_complete'])
            self.assertIn('files/Data/bets/betting_results/moneyline_results.csv', archive.namelist())


if __name__ == '__main__':
    unittest.main()
