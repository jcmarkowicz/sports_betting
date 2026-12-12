"""Saved Plotly 6 charts remain readable after Plotly 7 removes template traces."""
import json
from pathlib import Path
import unittest

import plotly.io as pio

from ufc_betting.Frontend.plotly_reports import load_plotly_report


class PlotlyReportCompatibilityTests(unittest.TestCase):
    def test_incompatible_theme_is_removed_before_validation(self):
        chart = dict(data=[dict(type='scatter', x=[1, 2], y=[500, 750], name='Bankroll')],
            layout=dict(title=dict(text='Validation bankroll'),
                template=dict(data=dict(removed_template_trace=[dict(type='removed_template_trace')]))))
        serialized = json.dumps(chart)
        with self.assertRaises(ValueError):
            pio.from_json(serialized)
        figure = load_plotly_report(serialized)
        self.assertEqual(list(figure.data[0].y), [500, 750])
        self.assertEqual(figure.layout.title.text, 'Validation bankroll')

    def test_chart_without_saved_template_loads(self):
        figure = load_plotly_report(json.dumps(dict(data=[dict(type='bar', x=['Open'], y=[.7])])))
        self.assertEqual(figure.data[0].type, 'bar')

    def test_actual_invalid_chart_fields_still_raise(self):
        with self.assertRaises(ValueError):
            load_plotly_report(json.dumps(dict(data=[dict(type='scatter', invalid_field=12)])))

    def test_all_current_live_charts_keep_their_data_and_layout(self):
        bundle = Path(__file__).resolve().parents[1] / 'frontend_models/genetic_search_001'
        index = json.loads((bundle / 'reports/index.json').read_text(encoding='utf-8'))
        count = 0
        for item in index['sections']['live']['items']:
            if item['kind'] != 'plotly':
                continue
            with self.subTest(path=item['path']):
                serialized = (bundle / item['path']).read_text(encoding='utf-8')
                original = json.loads(serialized)
                restored = json.loads(load_plotly_report(serialized).to_json())
                self.assertEqual(original['data'], restored['data'])
                for name, value in original['layout'].items():
                    if name != 'template':
                        self.assertEqual(value, restored['layout'][name])
                count += 1
        self.assertEqual(count, 21)


if __name__ == '__main__':
    unittest.main()
