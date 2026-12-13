"""Generate upcoming picks for unfinished bouts on one explicitly supplied card."""
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlsplit
import argparse
import json

from bs4 import BeautifulSoup
from dateutil import parser
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.support.ui import WebDriverWait

from ufc_betting.config import config, settings


def event_snapshot(html, event_url):
    """Accept only explicit View Matchup rows with no outcome/method/round/time."""
    soup = BeautifulSoup(html, 'html.parser')
    title = soup.select_one('.b-content__title-highlight')
    information = soup.select('.b-list__box-list-item')
    table = soup.select_one('.b-fight-details__table-body')
    if title is None or len(information) < 2 or table is None:
        raise ValueError('Event page is missing its title, date, location or bout table')
    date = parser.parse(information[0].get_text(' ', strip=True).split(':', 1)[1]).date().isoformat()
    location = information[1].get_text(' ', strip=True).split(':', 1)[1].strip()
    pending, excluded = [], []
    for position, row in enumerate(table.select('tr.b-fight-details__table-row'), 1):
        cells = row.select('td.b-fight-details__table-col')
        if len(cells) < 10:
            raise ValueError(f'Unexpected event row {position}; refusing to guess bout status')
        fighters = cells[1].select('a[href*="fighter-details/"]')
        if len(fighters) != 2:
            raise ValueError(f'Event row {position} lacks two fighter profile links')
        fight = dict(fighter_red=fighters[0].get_text(strip=True),
                     fighter_blue=fighters[1].get_text(strip=True), bout_position=position)
        matchup = cells[4].find('a', href=lambda value: value and 'fight-details/' in value)
        unfinished = (not cells[0].get_text(strip=True) and matchup is not None
            and matchup.get_text(' ', strip=True).lower() == 'view matchup'
            and all(not cells[i].get_text(strip=True) for i in (2, 3, 5, 7, 8, 9)))
        if not unfinished:
            excluded.append(fight)
            continue
        fight.update(fighter_urls=[urljoin(event_url, a['href']) for a in fighters],
            fight_url=urljoin(event_url, matchup['href']),
            title_fight=int(any('belt' in img.get('src', '') for img in cells[6].select('img'))),
            weight_class=cells[6].get_text(' ', strip=True))
        pending.append(fight)
    return dict(event_name=title.get_text(strip=True), event_date=date, event_location=location,
                event_url=event_url, pending=pending, excluded=excluded,
                checked_at_utc=datetime.now(timezone.utc).isoformat())


def read_event(driver, url):
    driver.get(url)
    WebDriverWait(driver, 25).until(EC.presence_of_element_located(
        (By.CLASS_NAME, 'b-fight-details__table-body')))
    return event_snapshot(driver.page_source, url)


def profile(driver, url):
    driver.get(url)
    WebDriverWait(driver, 20).until(EC.presence_of_element_located(
        (By.CLASS_NAME, 'b-list__box-list-item')))
    soup = BeautifulSoup(driver.page_source, 'html.parser')
    values = {}
    for item in soup.select('li.b-list__box-list-item'):
        text = item.get_text(' ', strip=True)
        if ':' in text:
            name, value = text.split(':', 1)
            values[name.lower().strip()] = value.strip()
    missing = {'height', 'reach', 'dob'} - values.keys()
    if missing:
        raise ValueError(f'Fighter profile {url} lacks fields {sorted(missing)}')
    return {name: values[name] for name in ('height', 'reach', 'dob')}


def replace_card(path, fresh, date):
    """Keep other cards; replace this date with the currently unfinished fights."""
    path = Path(path)
    if path.is_file():
        old = pd.read_csv(path)
        old = old.loc[pd.to_datetime(old.event_date).dt.strftime('%Y-%m-%d').ne(date)]
        fresh = pd.concat([old, fresh], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh.to_csv(path, index=False)


def generate_event(event_url):
    from ufc_betting.DataPipeline.webscrapers.odds_scraper import get_fighter_odds
    from ufc_betting.DataPipeline.dataframes.stats import StatsRepository
    from ufc_betting.DataPipeline.dataframes.odds import OddsRepository
    from ufc_betting.DataPipeline.FeatureEngineering.features_pipeline import FeatureEngineering
    from ufc_betting.UpcomingPicks.generate_bets import generate_bets, check_models
    from ufc_betting.Frontend.refresh_upcoming import refresh_upcoming
    from ufc_betting.Frontend.registry import ROOT, load_registry, read_json
    parsed = urlsplit(event_url)
    if parsed.hostname not in ('ufcstats.com', 'www.ufcstats.com') or not parsed.path.startswith('/event-details/'):
        raise ValueError('Supply a UFCStats event-details URL')
    check_models()
    options = Options()
    for flag in ('--headless=new', '--no-sandbox', '--disable-dev-shm-usage', '--disable-gpu'):
        options.add_argument(flag)
    driver = webdriver.Chrome(options=options)
    try:
        snapshot = read_event(driver, event_url)
        if not snapshot['pending']:
            raise ValueError('No explicitly unfinished fights remain on this event page')
        print(f'{snapshot["event_name"]}: {len(snapshot["pending"])} unfinished, '
              f'{len(snapshot["excluded"])} completed/other rows excluded', flush=True)
        rows = []
        for fight in snapshot['pending']:
            attributes = [profile(driver, url) for url in fight['fighter_urls']]
            row = {k: v for k, v in fight.items() if k != 'fighter_urls'}
            row.update({k: snapshot[k] for k in ('event_name', 'event_date', 'event_location')})
            for side, values in zip(('red', 'blue'), attributes):
                row.update({f'{name}_{side}': value for name, value in values.items()})
            rows.append(row)
            print(f'Profiled {fight["fighter_red"]} vs {fight["fighter_blue"]}', flush=True)
        fresh_stats = pd.DataFrame(rows)
        fresh_odds = get_fighter_odds(fresh_stats)
        if fresh_odds.empty:
            raise ValueError('No matching odds were available for the unfinished fights')
        # Exclude all same-date outcomes from historical feature construction.
        history = StatsRepository(settings.stats_history_file, settings.non_merged_stats_file).load_combined()
        history = history.loc[pd.to_datetime(history.event_date).lt(pd.Timestamp(snapshot['event_date']))]
        prices = OddsRepository(settings.odds_history_file, settings.non_merged_odds_file).load_combined()
        prices = prices.loc[pd.to_datetime(prices.event_date).lt(pd.Timestamp(snapshot['event_date']))]
        _, features = FeatureEngineering().build_all_stats(history, fresh_stats, prices, fresh_odds)
        # The card can progress while profiles, odds and features are calculated.
        latest = read_event(driver, event_url)
        remaining = {f['fight_url'] for f in latest['pending']}
        fresh_stats = fresh_stats.loc[fresh_stats.fight_url.isin(remaining)].copy()
        if fresh_stats.empty:
            raise ValueError('All initially unfinished fights completed during this scrape')
        allowed_positions = set(fresh_stats.bout_position)
        features = features.loc[features.bout_position.isin(allowed_positions)].copy().reset_index(drop=True)
        # Match odds by requested fighter identity, retaining only still-pending pairs.
        from ufc_betting.DataPipeline.webscrapers.odds_scraper import names_match
        keep = fresh_odds.apply(lambda row: any(
            names_match(row.red_fighter, f.fighter_red) and names_match(row.blue_fighter, f.fighter_blue)
            for f in fresh_stats.itertuples()), axis=1)
        fresh_odds = fresh_odds.loc[keep].copy()
        moneylines, parlays = generate_bets(features, select_odds=None)
        date = snapshot['event_date']
        stats_path = Path(str(config.upcoming_scraped_stats_string) + '.csv')
        odds_path = Path(str(config.upcoming_scraped_odds_string) + '.csv')
        replace_card(stats_path, fresh_stats, date)
        replace_card(odds_path, fresh_odds, date)
        feature_path = settings.event_file_path(date)
        feature_path.parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(feature_path, index=False)
        for frame, path in ((moneylines, settings.ml_bets_file(date)), (parlays, settings.parlay_bets_file(date))):
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
        event_id = parsed.path.rstrip('/').split('/')[-1]
        audit = settings.event_features_dir.parent / 'ongoing_cards' / f'{event_id}.json'
        audit.parent.mkdir(parents=True, exist_ok=True)
        latest['generated_fights'] = fresh_stats[['fighter_red', 'fighter_blue', 'fight_url', 'bout_position']].to_dict('records')
        latest['eligible_predictions'] = {m: int(moneylines[f'choice_proba_{m}'].notna().sum()) for m in ('open','close1','close2')}
        audit.write_text(json.dumps(latest, indent=2) + '\n', encoding='utf-8')
        refresh_upcoming(publish=False)
        paths = [stats_path, odds_path, feature_path, settings.ml_bets_file(date), settings.parlay_bets_file(date), audit, ROOT/'last_build.json']
        for model in load_registry()['models']:
            bundle = ROOT/model['directory']
            index_path = bundle/'reports/index.json'
            paths.append(index_path)
            paths += [bundle/item['path'] for item in read_json(index_path)['sections']['upcoming']['items']]
        print('Generated unfinished fights:', len(fresh_stats), 'prediction coverage:', latest['eligible_predictions'], flush=True)
        return paths
    finally:
        driver.quit()


def main():
    from ufc_betting.DataPipeline.utils.github_utils import PublicationBatch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('event_url')
    parser.add_argument('--publish', action='store_true', help='Commit and push the generated data and frontend reports')
    args = parser.parse_args()
    with (PublicationBatch() if args.publish else nullcontext(None)) as publication:
        paths = generate_event(args.event_url)
        if publication is not None:
            for path in paths:
                publication.register(path)
            publication.publish('Generate upcoming picks for unfinished event fights')


if __name__ == '__main__':
    main()
