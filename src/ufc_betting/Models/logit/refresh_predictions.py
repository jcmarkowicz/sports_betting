"""Refit the shipped Logit specifications on updated local historical features."""
from pathlib import Path
import json
import shutil
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm

from ufc_betting.config import settings, TRAIN_START_YEAR, TRAIN_START_MONTH, TRAIN_START_DAY
from ufc_betting.Models.logit.training.lr_workflow import run_comparison


def main():
    shipped = settings.project_root / 'models' / 'logit'
    features, alphas = {}, {}
    for mode in ('train', 'trainval'):
        alphas[mode] = {}
        for market in ('open', 'close1', 'close2'):
            directory = shipped / mode / market
            columns = list(joblib.load(directory / 'scaler.pkl').feature_names_in_)
            columns += list(joblib.load(directory / 'encoder.pkl').feature_names_in_)
            if market in features and features[market] != columns:
                raise ValueError(f'Feature specifications differ between fits: {market}')
            features[market] = columns
            model = sm.load(directory / 'model.pkl')
            alphas[mode][market] = float(np.asarray(model.mle_settings['alpha']))
    source = max(settings.all_feats_dir.glob('entire_odds_stats_*.csv'), key=lambda p: p.name)
    data = pd.read_csv(source)
    start = pd.Timestamp(TRAIN_START_YEAR, TRAIN_START_MONTH, TRAIN_START_DAY)
    data = data.loc[pd.to_datetime(data.date) > start].copy()
    output = settings.reports_dir / 'model_predictions' / 'logit'
    backup = settings.reports_dir / 'model_predictions_backups' / datetime.now().strftime('%Y%m%d_%H%M%S')
    if output.exists():
        shutil.copytree(output, backup)
    print(f'Refitting shipped specifications using {source}', flush=True)
    run_comparison(data, data, output, feature_sets=features, alphas=alphas)
    # The trainval warm-up must contain the complete fitting cohort, predicted
    # by that same trainval model. Validation uses the train-only warm-up.
    for market in features:
        odds = ('open', 'close1', 'close2') if market == 'open' else (market,)
        for probability in ('inference', 'regularized'):
            directory = output / 'trainval' / market / probability
            for timing in odds:
                path = directory / f'train_with_{timing}.csv'
                warm = pd.concat([pd.read_csv(path), pd.read_csv(directory / f'val_with_{timing}.csv')], ignore_index=True)
                warm.loc[warm.winner.isin([0, 1])].to_csv(path, index=False)
    (output / 'refresh_provenance.json').write_text(json.dumps(dict(
        source=str(source), specification_source=str(shipped), features=features,
        alphas=alphas, previous_predictions=str(backup)), indent=2))
    print(f'Refreshed predictions: {output}', flush=True)


if __name__ == '__main__':
    main()
