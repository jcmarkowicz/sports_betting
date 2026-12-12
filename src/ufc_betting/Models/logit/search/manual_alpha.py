"""Edit ALPHAS below, then run this file to save values for LR training.

None leaves that model's saved alpha unchanged. This does not train models or
change historical search scores. A later search may replace these values.
"""
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(next(parent / "src" for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())))


# EDIT THESE VALUES, then run this file. Example: "open": 7.0
# Use the same value in both sections to apply it to both fitting histories.
ALPHAS = {
    "train": {       # Training-only fits
        "open": 7.5,
        "close1": 7.5,
        "close2": 7.5,
    },
    "trainval": {    # Training + validation fits
        "open": 3.66,
        "close1": 4.4,
        "close2": 4.4,
    },
}


def parse_alpha(value):
    try:
        alpha = float(value)
    except (TypeError, ValueError):
        raise ValueError('Alpha must be a finite number greater than or equal to zero') from None
    if isinstance(value, bool) or not math.isfinite(alpha) or alpha < 0:
        raise ValueError('Alpha must be a finite number greater than or equal to zero')
    return alpha


def save_alpha(root, model, fit_mode, alpha):
    """Save the same JSON schema consumed by lr_workflow.load_search_alphas."""
    if model not in ('open', 'close1', 'close2'):
        raise ValueError('Model must be open, close1, or close2')
    if fit_mode not in ('train', 'trainval', 'both'):
        raise ValueError('Fit mode must be train, trainval, or both')
    alpha = parse_alpha(alpha)
    modes = ('train', 'trainval') if fit_mode == 'both' else (fit_mode,)
    saved = []
    for mode in modes:
        path = Path(root) / mode / model / 'logit_best_params.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'alpha': alpha}, indent=2) + '\n', encoding='utf-8')
        saved.append(path)
    return saved


def save_alphas(root, alphas):
    """Validate the entire dictionary before updating any selected models."""
    updates = []
    for fit_mode, models in alphas.items():
        if fit_mode not in ('train', 'trainval'):
            raise ValueError('Dictionary fit modes must be train or trainval')
        for model, value in models.items():
            if model not in ('open', 'close1', 'close2'):
                raise ValueError('Model must be open, close1, or close2')
            if value is not None:
                updates.append((fit_mode, model, parse_alpha(value)))
    saved = []
    for fit_mode, model, alpha in updates:
        paths = save_alpha(root, model, fit_mode, alpha)
        saved.extend(paths)
        for path in paths:
            print(f'Saved alpha={alpha:g}: {path.resolve()}')
    return saved


def main():
    from ufc_betting.config import settings
    root = settings.data_dir / 'search_results/regularization'
    if save_alphas(root, ALPHAS):
        print('Run src/ufc_betting/Models/LogisticRegression/train_lr_models.py to retrain with the saved values.')
    else:
        print('No values changed. Enter numbers in the ALPHAS dictionary and run again.')


if __name__ == '__main__':
    main()
