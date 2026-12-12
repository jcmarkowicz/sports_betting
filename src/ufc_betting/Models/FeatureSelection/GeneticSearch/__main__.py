"""Run the genetic feature search using search_config.py."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    project_root = next(parent for parent in Path(__file__).resolve().parents
                        if (parent / 'pyproject.toml').is_file())
    sys.path.insert(0, str(project_root / 'src'))


def main(argv=None):
    from ufc_betting.Models.FeatureSelection.GeneticSearch import search_config
    return search_config.main(argv)


if __name__ == '__main__':
    main()

