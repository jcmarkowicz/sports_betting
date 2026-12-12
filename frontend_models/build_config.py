"""Run this file to snapshot a model run and build changed frontend reports.

Edit registry.json for existing models' page flags/best filters. Edit each
bundle's filters.json to add filters. These files are preserved on later runs.
Add another dictionary to BUNDLES to register another model without replacing it.
"""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
sys.path.insert(0, str(PROJECT))

BUNDLES = [
    {
        'id': 'genetic_search_001',
        'label': 'Genetic search 001 — opening Logit',
        'model_dir': 'data/saved_models/logit/genetic_search_001',
        'predictions_dir': 'reports/model_predictions/logit/genetic_search_001',
        'kelly_dir': 'data/kelly_params/logit/genetic_search_001/inference',
        'training_market': 'open',
    },
]

if __name__ == '__main__':
    from ufc_betting.Frontend.build_reports import main
    main(BUNDLES)
