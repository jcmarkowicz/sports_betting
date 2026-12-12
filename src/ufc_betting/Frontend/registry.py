"""Read the portable frontend registry without fitting models or writing files."""
import hashlib
import json
from pathlib import Path

from ufc_betting.config import settings

ROOT = settings.project_root / 'frontend_models'
MARKETS = ('open', 'close1', 'close2')
PAGES = ('training', 'backtest', 'strategy', 'event_scaling', 'live', 'upcoming', 'vegas')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    if not path.exists() or path.read_text(encoding='utf-8') != text:
        temporary = path.with_suffix(path.suffix + '.tmp')
        temporary.write_text(text, encoding='utf-8')
        temporary.replace(path)


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def inside(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f'Bundle paths must stay inside {root}: {relative}')
    return result


def load_registry(root=ROOT):
    root = Path(root)
    value = read_json(root / 'registry.json')
    if value.get('schema_version') != 1:
        raise ValueError('Unsupported frontend registry version')
    seen = set()
    defaults = set()
    for model in value['models']:
        if model['id'] in seen:
            raise ValueError('Duplicate frontend model ID')
        seen.add(model['id'])
        directory = inside(root, model['directory'])
        filters = read_json(directory / 'filters.json')
        if set(model['markets']) - set(MARKETS):
            raise ValueError('Unknown execution market')
        for market, spec in model['markets'].items():
            choices = filters[market]
            ids = [f['id'] for f in choices]
            if len(ids) != len(set(ids)) or spec['best_filter'] not in ids:
                raise ValueError(f'{model["id"]}/{market}: choose a unique, configured best_filter')
            for page, active in spec['display'].items():
                if page not in PAGES or not isinstance(active, bool):
                    raise ValueError(f'Unknown/nonboolean page indicator: {page}')
                if active and page in ('backtest', 'strategy', 'upcoming'):
                    key = page, market
                    if key in defaults:
                        raise ValueError(f'Choose only one default {page} model/policy for {market}')
                    defaults.add(key)
            if spec.get('live_default', False) and spec['display'].get('live', False):
                key = 'live_default', market
                if key in defaults:
                    raise ValueError(f'Choose only one default live model/filter pair for {market}')
                defaults.add(key)
            for choice in choices:
                if choice['filter'] == 'Raw':
                    continue
                if choice['filter'] not in ('Flat only', 'Combined', 'Volatility only', 'Prior-Brier only'):
                    raise ValueError('Unknown filter type')
                if choice['history'] != 'Opening history':
                    raise ValueError('This bundle currently supports opening-history production filters')
                from ufc_betting.BettingStrategy.policies import ScalingConfig
                ScalingConfig(smoothing='rolling' if choice['method'] == 'Rolling mean' else 'ewma',
                              smoothing_events=choice['window'], flat_cutoff=choice['band'])
    return value


def selected_models(registry, page):
    return [(model, market, spec) for model in registry['models']
            for market, spec in model['markets'].items() if spec['display'].get(page, False)]
