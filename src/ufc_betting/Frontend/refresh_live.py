"""Refresh Live Results from settled data, joining the caller's publication batch."""
from pathlib import Path

from .registry import ROOT, inside, load_registry, read_json


def refresh_live(*, publication=None, root=ROOT):
    from .build_reports import build

    root = Path(root)
    outcome = build(root=root, sections=['live'])
    if publication is not None:
        rebuilt = {entry['model'] for entry in outcome if entry['rebuilt']}
        for model in load_registry(root)['models']:
            if model['id'] not in rebuilt:
                continue
            bundle = inside(root, model['directory'])
            index_path = bundle / 'reports/index.json'
            section = read_json(index_path)['sections']['live']
            for item in section['items']:
                publication.register(inside(bundle, item['path']))
            for entry in outcome:
                if entry['model'] == model['id']:
                    for path in entry.get('removed', []):
                        publication.register(inside(bundle, path))
            publication.register(index_path)
        if rebuilt:
            publication.register(root / 'last_build.json')
    return outcome
