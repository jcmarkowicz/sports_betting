"""Run each page with Streamlit's native test runner and record diagnostics."""
import json
import sys
import argparse
from unittest.mock import patch
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'StreamlitPages'))
from streamlit.testing.v1 import AppTest
from ufc_betting.diagnostics import diagnostic_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-monte-carlo', action='store_true')
    parser.add_argument('--simulate-stale-renderer', action='store_true',
                        help='Retain an incompatible old renderer import, as on a hot Cloud deployment')
    args = parser.parse_args()
    if args.simulate_stale_renderer:
        stale = ModuleType('bundle_reports')
        def fail_if_reused(*args, **kwargs):
            raise AssertionError('Page reused the cached, incompatible report renderer')
        stale.render_page = stale.registry = stale.csv = fail_if_reused
        sys.modules['bundle_reports'] = stale
    records = []
    for page in sorted((ROOT / 'StreamlitPages/pages').glob('*.py')):
        if page.name == '__init__.py':
            continue
        if page.name == 'Backtest_MonteCarlo.py' and not args.include_monte_carlo:
            continue
        with patch('ufc_betting.Frontend.build_reports.build', side_effect=AssertionError('Page attempted a report build')), \
             patch('ufc_betting.Results.test_simulation.simulate_saved_predictions', side_effect=AssertionError('Page attempted a simulation')), \
             patch('ufc_betting.Models.logit.training.lr_workflow.run_inference', side_effect=AssertionError('Page attempted inference')):
            app = AppTest.from_file(str(page), default_timeout=180).run()
        record = dict(page=page.name, exceptions=[str(e.message) for e in app.exception],
                      errors=[str(e.value) for e in app.error],
                      warnings=[str(e.value) for e in app.warning],
                      info=[str(e.value) for e in app.info])
        record['tables'] = len(app.dataframe)
        if page.name == 'Live_Results.py' and app.checkbox:
            before = len(app.get('plotly_chart'))
            app.checkbox[0].check().run()
            record['comparison_exceptions'] = [str(e.message) for e in app.exception]
            record['comparison_charts'] = len(app.get('plotly_chart'))
            record['default_charts'] = before
        if page.name == 'Upcoming_Picks.py' and app.selectbox:
            record['risk_default'] = app.selectbox[0].value
            record['risk_choices'] = []
            for level in ('Low', 'Medium', 'High', 'Average'):
                with patch('ufc_betting.Frontend.build_reports.build', side_effect=AssertionError('Page attempted a report build')), \
                     patch('ufc_betting.Models.logit.training.lr_workflow.run_inference', side_effect=AssertionError('Page attempted inference')), \
                     patch('ufc_betting.UpcomingPicks.betting_pipeline.allocate_upcoming_bets', side_effect=AssertionError('Page attempted allocation')):
                    app.selectbox[0].select(level).run()
                record['risk_choices'].append(dict(level=level, tables=len(app.dataframe),
                    exceptions=[str(e.message) for e in app.exception], errors=[str(e.value) for e in app.error],
                    info=[str(e.value) for e in app.info]))
        records.append(record)
        print(json.dumps(record), flush=True)
    destination = diagnostic_path('frontend', 'page_verification.json')
    destination.write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'Diagnostics saved to {destination}', flush=True)
    assert all(not r['exceptions'] and not r['errors'] and not r.get('comparison_exceptions')
               and all(not choice['exceptions'] and not choice['errors'] and not choice['info']
                       for choice in r.get('risk_choices', []))
               for r in records), 'Page failures recorded in report'


if __name__ == '__main__':
    main()
