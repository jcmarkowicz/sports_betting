"""Refresh manual-notebook tables directly from the canonical predictions."""
import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from ufc_betting.Models.logit.training.lr_workflow import score_predictions


def refresh_manual_reports(root):
    metadata = root / 'metadata.json'
    manifest = json.loads((metadata if metadata.exists() else root / 'manifest.json').read_text())
    for mode, split in [('train', 'train'), ('train', 'val'), ('trainval', 'train'), ('trainval', 'test')]:
        if mode not in manifest.get('fit_modes', ('train', 'trainval')):
            continue
        reports = root / mode / 'reports'
        plots = reports / 'plots'
        plots.mkdir(parents=True, exist_ok=True)
        for probability in manifest.get('probability_models', ('regularized', 'inference')):
            rows = []
            fig, ax = plt.subplots(figsize=(9, 7))
            for model in ('open', 'close1', 'close2'):
                for odds in (('open', 'close1', 'close2') if model == 'open' else (model,)):
                    path = root / mode / model / probability / f'{split}_with_{odds}.csv'
                    frame = pd.read_csv(path)
                    if not frame.probability_model.eq(probability).all():
                        raise ValueError(f'Wrong probability model: {path}')
                    rows.append(dict(model=model, odds=odds, **score_predictions(frame)))
                    settled = frame.loc[frame.winner.isin([0, 1])]
                    actual, predicted = calibration_curve(settled.winner, settled.proba_red, n_bins=10)
                    ax.plot(predicted, actual, marker='o', label=f'{model} with {odds}')
            stem = f'{split}_{probability}'
            pd.DataFrame(rows).set_index(['model', 'odds']).to_csv(reports / f'{stem}_metrics.csv')
            ax.plot([0, 1], [0, 1], '--', color='gray')
            ax.set(title=stem, xlabel='Predicted probability', ylabel='Observed red-win rate')
            ax.legend()
            fig.savefig(plots / f'{stem}_calibration.png', bbox_inches='tight')
            plt.close(fig)
    return manifest


def display_manual_report(root, mode, split, probability):
    from IPython.display import display, Image
    metadata = root / 'metadata.json'
    manifest = json.loads((metadata if metadata.exists() else root / 'manifest.json').read_text())
    if probability not in manifest.get('probability_models', ('regularized', 'inference')):
        return
    if mode not in manifest.get('fit_modes', ('train', 'trainval')):
        return
    reports = root / mode / 'reports'
    table = pd.read_csv(reports / f'{split}_{probability}_metrics.csv', index_col=['model', 'odds'])
    display(table.round(4))
    display(Image(filename=str(reports / 'plots' / f'{split}_{probability}_calibration.png')))
