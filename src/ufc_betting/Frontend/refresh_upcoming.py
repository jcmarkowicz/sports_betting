"""Refresh exported Upcoming Picks after scraping, without training or search."""
from contextlib import nullcontext
from pathlib import Path

from .registry import ROOT, inside, load_registry, read_json


def refresh_upcoming(*, publish=False, root=ROOT):
    from .build_reports import build
    from ufc_betting.DataPipeline.utils.github_utils import PublicationBatch
    root = Path(root)
    context = PublicationBatch() if publish else nullcontext(None)
    with context as publication:
        outcome = build(root=root, sections=['upcoming'])
        if publication is not None:
            registry = load_registry(root)
            rebuilt = {entry['model'] for entry in outcome if entry['rebuilt']}
            for model in registry['models']:
                if model['id'] not in rebuilt:
                    continue
                bundle = inside(root, model['directory'])
                index_path = bundle / 'reports/index.json'
                section = read_json(index_path)['sections']['upcoming']
                for item in section['items']:
                    publication.register(inside(bundle, item['path']))
                for entry in outcome:
                    if entry['model'] == model['id']:
                        for path in entry.get('removed', []):
                            publication.register(inside(bundle, path))
                publication.register(index_path)
            publication.register(root / 'last_build.json')
            publication.publish('Refresh selected upcoming model reports')
    return outcome


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true', help='Commit and push generated report assets')
    args = parser.parse_args()
    refresh_upcoming(publish=args.publish)
