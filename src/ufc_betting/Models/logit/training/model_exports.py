"""Readable coefficient and provenance sidecars for saved statsmodels fits."""
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd


def save_model_details(model, model_path, *, probability_model, input_features,
                       training_dates, fit_mode, odds_type, alpha):
    """Export this fit's actual coefficient names and actual fitted-row dates."""
    path = Path(model_path)
    dates = pd.to_datetime(training_dates, errors='raise')
    if len(dates) != int(model.nobs) or dates.isna().any() or len(dates) == 0:
        raise ValueError('Training dates must match every fitted model row')
    terms = list(model.model.exog_names)
    coefficients = pd.DataFrame({
        'term': terms,
        'coefficient': np.asarray(model.params),
    })
    coefficient_path = path.with_name(f'{path.stem}_coefficients.csv')
    metadata_path = path.with_name(f'{path.stem}_metadata.json')
    metadata = {
        'model_file': path.name,
        'probability_model': probability_model,
        'fit_mode': fit_mode,
        'odds_type': odds_type,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'training_rows': len(dates),
        'training_first_date': dates.min().date().isoformat(),
        'training_last_date': dates.max().date().isoformat(),
        'input_features': list(input_features),
        'features': [name for name in terms if name != 'const'],
        'coefficient_terms': terms,
        'coefficient_scale': 'Fitted design matrix: scaled numeric and encoded categorical inputs; const is the intercept.',
        'selection_alpha': float(alpha),
        'regularized': probability_model == 'regularized',
        'coefficients_file': coefficient_path.name,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    coefficients.to_csv(coefficient_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

