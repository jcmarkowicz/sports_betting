"""Import first-round stats from mma-ai's competitions CSV, matching both fighters.

Usage: python -m ufc_betting.DataPipeline.dataset_workers.backfill_first_round
       --competitions path/to/competitions.csv [--apply]
Downloads require --download. Default output is a separate enriched raw CSV.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import unicodedata
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlretrieve

import pandas as pd

from ufc_betting.config import settings
from ufc_betting.DataPipeline.dataframes.stats import StatsRepository
from ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.round_stats import ROUND_RAW_COLUMNS
from ufc_betting.DataPipeline.webscrapers.round_stats import parse_first_round

SOURCE = 'https://raw.githubusercontent.com/DanMcInerney/mma-ai/main/data/raw/ufcstats/competitions.csv'
MAPPING = {'KD': 'kd', 'Sig_str': 'sig_str', 'Total_str': 'total_strikes', 'Td': 'td',
           'Sub_att': 'sub_att', 'Rev': 'rev', 'Ctrl': 'ctrl', 'Head': 'head', 'Body': 'body',
           'Leg': 'leg', 'Distance': 'distance', 'Clinch': 'clinch', 'Ground': 'ground'}


def normalized(value):
    value = unicodedata.normalize('NFKD', str(value)).encode('ascii', 'ignore').decode().lower()
    return re.sub('[^a-z0-9]', '', value)


def enrich_rounds(stats, competitions):
    """Require exact normalized date + both names, handling reversed corners."""
    required = {'event_date', 'player1', 'player2'} | {
        f'{p}_rd1_{name}' for p in ('p1', 'p2') for name in MAPPING}
    missing = required - set(competitions)
    if missing:
        raise ValueError(f'Competitions CSV is missing {sorted(missing)}')
    lookup = {}
    for row in competitions.to_dict('records'):
        date = pd.Timestamp(row['event_date']).normalize()
        for first, second in (('p1', 'p2'), ('p2', 'p1')):
            player1 = row['player1' if first == 'p1' else 'player2']
            player2 = row['player2' if second == 'p2' else 'player1']
            key = (date, normalized(player1), normalized(player2))
            values = {f'{target}_rd1_{color}': row[f'{player}_rd1_{source}']
                      for color, player in (('red', first), ('blue', second))
                      for source, target in MAPPING.items()}
            lookup.setdefault(key, []).append((values, row))
    result = stats.copy()
    for col in ROUND_RAW_COLUMNS:
        if col not in result:
            result[col] = pd.Series(index=result.index, dtype=object)
        else:
            result[col] = result[col].astype(object)
    matched = 0
    for index, row in result.iterrows():
        key = (pd.Timestamp(row.event_date).normalize(), normalized(row.fighter_red), normalized(row.fighter_blue))
        candidates = lookup.get(key, [])
        # Duration disambiguates tournament rematches on the same date and
        # rejects stale/mismatched source records before copying observations.
        for local, remote in (('round', 'round'), ('fight_time', 'time')):
            if local in row and remote in competitions:
                candidates = [(values, source) for values, source in candidates
                              if str(row[local]).strip() == str(source[remote]).strip()]
        if len(candidates) > 1:
            raise ValueError(f'Ambiguous competitions identity: {key}')
        if candidates:
            matched += 1
            for col, value in candidates[0][0].items():
                # Existing local observations win; placeholders count as missing.
                existing = result.at[index, col]
                if pd.isna(existing) or str(existing).strip() in ('', '--', '---'):
                    result.at[index, col] = value
    return result, matched


def fetch_missing_rounds(stats, cache_dir, browser=False):
    """Fetch only missing multi-round fights using the saved UFCStats fight URL.

    Bouts ending in round one already have complete round-one stats in totals.
    Failed requests are reported and remain missing; successes are cached.
    """
    import requests
    from selenium.common.exceptions import WebDriverException
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    result = stats.copy()
    for column in ROUND_RAW_COLUMNS:
        result[column] = result[column].astype(object)
    missing = result[list(ROUND_RAW_COLUMNS)].replace({'--': pd.NA, '---': pd.NA}).isna().any(axis=1)
    selected = result.loc[missing & (pd.to_numeric(result['round']) > 1)]

    driver = None
    if browser:
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options
        options = Options()
        options.add_argument('--headless=new')
        options.add_argument('--disable-gpu')
        driver = webdriver.Chrome(options=options)
        driver.set_page_load_timeout(30)

    def fetch(item):
        index, row = item
        url = row.fight_url
        # Saved input URLs must actually refer to a UFCStats fight.
        if not re.fullmatch(r'https?://(?:www\.)?ufcstats\.com/fight-details/[a-f0-9]+', url):
            return index, {}, 'Invalid UFCStats fight URL'
        cache = cache_dir / (url.rsplit('/', 1)[-1] + '.json')
        if cache.exists():
            return index, json.loads(cache.read_text()), None
        try:
            if driver is not None:
                from selenium.webdriver.common.by import By
                from selenium.webdriver.support.ui import WebDriverWait
                from selenium.webdriver.support import expected_conditions as EC
                driver.get(url.replace('http:', 'https:'))
                WebDriverWait(driver, 15).until(EC.presence_of_element_located((By.CSS_SELECTOR, 'table')))
                html = driver.page_source
            else:
                response = requests.get(url.replace('http:', 'https:'), timeout=25)
                response.raise_for_status()
                html = response.text
                if 'Checking your browser' in html:
                    return index, {}, 'JavaScript rendering required; use --browser'
            values = parse_first_round(html)
            if all(value is None for value in values.values()):
                return index, {}, 'Page has no round statistics'
            cache.write_text(json.dumps(values))
            return index, values, None
        except (requests.RequestException, WebDriverException) as error:
            return index, {}, str(error)

    errors = []
    try:
        with ThreadPoolExecutor(max_workers=1 if browser else 4) as pool:
            results = pool.map(fetch, selected.iterrows())
            for done, (index, values, error) in enumerate(results, 1):
                if error:
                    errors.append(dict(fight_url=result.at[index, 'fight_url'], error=error))
                else:
                    for column, value in values.items():
                        if pd.isna(result.at[index, column]) or str(result.at[index, column]) in ('--', '---'):
                            result.at[index, column] = value
                if done % 20 == 0:
                    print(f'Checked {done}/{len(selected)} missing round records', flush=True)
    finally:
        if driver is not None:
            driver.quit()
    return result, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--competitions', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--apply', action='store_true', help='Back up and enrich both active raw sources')
    parser.add_argument('--fetch-missing', action='store_true', help='Fetch missing multi-round bouts from UFCStats')
    parser.add_argument('--browser', action='store_true', help='Render missing fight pages in headless Chrome')
    parser.add_argument('--output', type=Path, default=settings.data_dir / 'train_val_test')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.competitions or args.output / 'competitions.csv'
    if args.download:
        urlretrieve(SOURCE, source)
    if not source.is_file():
        parser.error('Supply --competitions or --download to obtain historical round data')
    competitions = pd.read_csv(source)
    repo = StatsRepository(settings.stats_history_file, settings.non_merged_stats_file)
    raw = repo.load_combined()
    enriched, matched = enrich_rounds(raw, competitions)
    errors = []
    if args.fetch_missing:
        enriched, errors = fetch_missing_rounds(enriched, args.output / 'round_cache', browser=args.browser)
    enriched.to_csv(args.output / 'stats_with_rounds.csv', index=False)
    if args.apply:
        backup = args.output / ('raw_backup_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
        backup.mkdir()
        staged = []
        for path in (settings.stats_history_file, settings.non_merged_stats_file):
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            # Join cached/enriched observations by stable fight URL and corners.
            identity = ['fight_url', 'fighter_red', 'fighter_blue']
            values = enriched[identity + list(ROUND_RAW_COLUMNS)].drop_duplicates(identity)
            frame = frame.drop(columns=list(ROUND_RAW_COLUMNS), errors='ignore').merge(
                values, on=identity, how='left', validate='many_to_one', sort=False)
            shutil.copy2(path, backup / path.name)
            temp = path.with_suffix('.rounds.csv')
            frame.to_csv(temp, index=False)
            staged.append((temp, path))
        for temp, path in staged:
            temp.replace(path)
    report = dict(source=str(source), matched_fights=matched, total_fights=len(raw), applied=args.apply,
                  unmatched_fights=len(raw) - matched, fetch_errors=errors)
    (args.output / 'round_backfill.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({**report, 'fetch_errors': len(errors)}, indent=2))


if __name__ == '__main__':
    main()
