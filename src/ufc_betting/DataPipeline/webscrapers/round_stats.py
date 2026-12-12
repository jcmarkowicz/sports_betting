"""Round-one extraction shared by the Selenium scraper and historical backfill."""
from bs4 import BeautifulSoup

from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.round_stats import ROUND_RAW_COLUMNS


def parse_first_round(html):
    soup = BeautifulSoup(html, 'html.parser')
    # Round tables use different tbody classes from the two totals tables.
    tables = [table for table in soup.select('table')
              if table.select_one('thead.b-fight-details__table-head_rnd') is not None
              or 'Round 1' in table.get_text(' ', strip=True)]
    result = dict.fromkeys(ROUND_RAW_COLUMNS)
    # UFCStats: totals, per-round totals, significant totals, per-round significant.
    for index, fields in ((0, {1: 'kd', 2: 'sig_str', 4: 'total_strikes', 5: 'td',
                              7: 'sub_att', 8: 'rev', 9: 'ctrl'}),
                           (1, {3: 'head', 4: 'body', 5: 'leg', 6: 'distance',
                                7: 'clinch', 8: 'ground'})):
        if len(tables) <= index:
            continue
        row = next((r for r in tables[index].select('tr') if r.select('td')), None)
        if row is None:
            continue
        columns = row.select('td')
        for position, field in fields.items():
            if len(columns) <= position:
                continue
            values = [p.get_text(' ', strip=True) for p in columns[position].select('p')]
            if len(values) != 2:
                values = list(columns[position].stripped_strings)
            if len(values) == 2:
                for color, value in zip(('red', 'blue'), values):
                    result[f'{field}_rd1_{color}'] = None if value in ('--', '---', '') else value
    return result
