"""Explicit, incremental report build. No training, search, scraping or publishing."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from ufc_betting.config import settings, config
from .registry import ROOT, MARKETS, PAGES, digest, inside, load_registry, read_json, write_json
from .prediction_exports import copy_predictions
from .report_storage import assets_exist, pack_section, remove_old_generations


def copy_file(source, target, records):
    source, target = Path(source), Path(target)
    checksum = digest(source)
    if not target.exists() or digest(target) != checksum:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    records.append(dict(source=str(source), path=target.as_posix(), sha256=checksum))


def default_filters():
    return {market: [dict(id='raw', filter='Raw', label='Raw'), dict(
        id='flat_ewma15' if market == 'close1' else 'flat_ma5', filter='Flat only',
        method='EWMA' if market == 'close1' else 'Rolling mean',
        window=15 if market == 'close1' else 5, band=.02,
        history='Opening history',
        label='Flat only | ' + ('EWMA 15' if market == 'close1' else 'MA 5') + ' +/-0.02 | opening history',
    )] for market in MARKETS}


def register(sources, root=ROOT):
    """Snapshot only the requested trained market, preserving edited display flags."""
    root = Path(root)
    registry_path = root / 'registry.json'
    registry = read_json(registry_path) if registry_path.exists() else dict(
        schema_version=1, show_other_live_pairs=False, models=[])
    for source in sources:
        model_id = source['id']
        bundle = inside(root, model_id)
        origin = lambda key: settings.project_root / source[key]
        # Reject a policy fitted to different predictions before making a snapshot.
        from ufc_betting.Models.logit.bet_results.search_inputs import verify_search_inputs
        verify_search_inputs(predictions_root=origin('predictions_dir'), params_dir=origin('kelly_dir'),
                             probability_model='inference', model_family='open_models')
        records = []
        market = source['training_market']
        if market != 'open':
            raise ValueError('These frontend bundles require an opening-trained model')
        for fit, splits in [('train', ('train', 'val')), ('trainval', ('train', 'test'))]:
            for path in sorted((origin('model_dir') / fit / market).iterdir()):
                if path.is_file():
                    copy_file(path, bundle / 'models' / fit / market / path.name, records)
            for execution in MARKETS:
                for split in splits:
                    relative = Path(fit) / market / 'inference' / f'{split}_with_{execution}.csv'
                    copy_predictions(origin('predictions_dir') / relative, bundle / 'predictions' / relative, records)
        copy_file(origin('predictions_dir') / 'metadata.json', bundle / 'predictions' / 'metadata.json', records)
        for execution in MARKETS:
            copy_file(origin('kelly_dir') / f'{execution}.json', bundle / 'kelly' / f'{execution}.json', records)
            for folder, filename in [('search_results', f'{execution}_search_results.pkl'),
                                     ('search_inputs', f'val_with_{execution}.csv')]:
                exporter = copy_predictions if folder == 'search_inputs' else copy_file
                exporter(origin('kelly_dir') / folder / filename, bundle / 'kelly' / folder / filename, records)
        filters_path = bundle / 'filters.json'
        if not filters_path.exists():
            write_json(filters_path, default_filters())
        # Store portable bundle paths, keeping original source paths only for provenance.
        for record in records:
            record['path'] = Path(record['path']).relative_to(bundle).as_posix()
        write_json(bundle / 'provenance.json', dict(model_id=model_id, files=records))
        if not any(item['id'] == model_id for item in registry['models']):
            already_selected = {(m, page) for item in registry['models']
                                for m, spec in item['markets'].items()
                                for page, active in spec['display'].items() if active}
            registry['models'].append(dict(
                id=model_id, label=source['label'], directory=model_id, model_type='logit',
                training_market=market, probability_model='inference', live_fit='trainval',
                markets={m: dict(kelly=f'kelly/{m}.json',
                    best_filter='flat_ewma15' if m == 'close1' else 'flat_ma5',
                    display={page: page in ('training', 'event_scaling') or (m, page) not in already_selected
                             for page in PAGES},
                    live_default=(m, 'live') not in already_selected, show_other_live_filters=False)
                    for m in MARKETS}))
        for item in registry['models']:
            item.setdefault('upcoming_bankroll', float(config.bankroll))
            for spec in item['markets'].values():
                spec.setdefault('live_default', spec['display'].get('live', False))
    # The most recently exported Lasso ranking, never the genetic search ranking.
    base = settings.reports_dir / 'feature_selection'
    choices = [base / 'ranked_features.csv', *base.glob('lasso/**/ranked_features.csv')]
    latest = max((p for p in choices if p.is_file()), key=lambda p: p.stat().st_mtime_ns)
    lasso_records = []
    for name in ('ranked_features.csv', 'lasso_paths.png', 'lasso_importance.png', 'coefficient_paths.csv'):
        path = latest.parent / name
        if path.is_file():
            copy_file(path, root / 'lasso' / name, lasso_records)
    write_json(root / 'lasso' / 'provenance.json', dict(source=str(latest), files=lasso_records))
    registry['lasso'] = 'lasso'
    write_json(registry_path, registry)
    return load_registry(root)


def fingerprint(paths, configuration):
    hasher = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode())
    for path in sorted(set(map(Path, paths))):
        hasher.update(str(path).encode())
        hasher.update(digest(path).encode())
    return hasher.hexdigest()


def build(root=ROOT, *, force=False, sections=None):
    """Only changed components run; successful manifests are published last."""
    from .reports import build_training, build_backtests, build_strategy, build_scaling, build_vegas
    from .picks import build_live, build_upcoming, dynamic_inputs
    root = Path(root)
    registry = load_registry(root)
    implementations = dict(training=build_training, backtest=build_backtests, strategy=build_strategy,
                           event_scaling=build_scaling, vegas=build_vegas, live=build_live, upcoming=build_upcoming)
    requested = set(sections or implementations)
    if requested - implementations.keys():
        raise ValueError('Unknown report section')
    code = list(Path(__file__).parent.glob('*.py'))
    code += list((settings.project_root / 'Notebooks/Bets/brier_smoothing').glob('*.py'))
    code += list((settings.project_root / 'src/ufc_betting/Results').glob('*.py'))
    code += [Path(__file__).resolve().parents[1] / 'Models/logit/reporting/fractional_kelly.py']
    code += list((settings.project_root / 'src/ufc_betting/BettingStrategy/policies').glob('*.py'))
    outcome = []
    for model in registry['models']:
        bundle = inside(root, model['directory'])
        state_path = bundle / 'reports' / 'index.json'
        old = read_json(state_path) if state_path.exists() else dict(sections={})
        artifacts = [inside(bundle, r['path']) for r in read_json(bundle / 'provenance.json')['files']]
        # Verify saved content rather than silently using a manually replaced pickle/prediction.
        for entry, path in zip(read_json(bundle / 'provenance.json')['files'], artifacts):
            if digest(path) != entry['sha256']:
                raise ValueError(f'Bundle artifact changed: {path}. Refresh via build_config.py.')
        for name, function in implementations.items():
            if name not in requested:
                continue
            paths = artifacts + code + [bundle / 'filters.json']
            if name in ('live', 'upcoming'):
                paths += dynamic_inputs(name)
            signature = fingerprint(paths, dict(model=model, show_other_live_pairs=registry.get('show_other_live_pairs', False)))
            previous = old['sections'].get(name, {})
            if not force and previous.get('signature') == signature and assets_exist(bundle, previous.get('items', [])):
                print(f'[frontend] {model["id"]}/{name}: unchanged', flush=True)
                outcome.append(dict(model=model['id'], section=name, rebuilt=False))
                continue
            print(f'[frontend] {model["id"]}/{name}: building', flush=True)
            # Build privately; only replace the current archive after all reports succeed.
            with tempfile.TemporaryDirectory(prefix=f'frontend_{name}_') as temporary:
                items = function(bundle, model, Path(temporary))
                items = pack_section(bundle, name, items)
            old['sections'][name] = dict(signature=signature, items=items, configuration=model,
                                        filters_sha256=digest(bundle / 'filters.json'),
                                        built_at=datetime.now(timezone.utc).isoformat())
            old['configuration'] = model
            old['filters_sha256'] = digest(bundle / 'filters.json')
            write_json(state_path, old)
            removed = remove_old_generations(bundle, name)
            outcome.append(dict(model=model['id'], section=name, rebuilt=True,
                                artifacts=len(items), removed=removed))
    if any(entry['rebuilt'] for entry in outcome) or not (root / 'last_build.json').exists():
        write_json(root / 'last_build.json', [{key: value for key, value in entry.items() if key != 'removed'}
                                            for entry in outcome])
    return outcome


def main(sources=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Rebuild even if unchanged')
    parser.add_argument('--sections', nargs='+', choices=PAGES)
    parser.add_argument('--reports-only', action='store_true', help='Keep the existing pinned artifacts')
    args = parser.parse_args()
    if sources and not args.reports_only:
        register(sources)
    build(force=args.force, sections=args.sections)


if __name__ == '__main__':
    main()
