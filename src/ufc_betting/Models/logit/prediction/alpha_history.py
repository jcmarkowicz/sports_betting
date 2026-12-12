"""Load and validate historical LR regularization selections."""
from pathlib import Path
import numpy as np
import pandas as pd
from ufc_betting.config import settings

def discover_alpha_history(search_dir=None):
    """Combine prior runs' alpha histories; conflicting selections need an explicit file."""
    root = Path(search_dir) if search_dir is not None else settings.data_dir / 'search_results'
    histories = []
    for path in sorted(root.rglob('alpha_history.csv')):
        history = validate_alpha_history(pd.read_csv(path, float_precision='round_trip'))
        history['alpha_source'] = str(path)
        histories.append(history)
    if not histories:
        return pd.DataFrame(columns=['effective_date', 'training_cutoff', 'alpha'])
    combined = pd.concat(histories, ignore_index=True)
    for date, group in combined.groupby('effective_date'):
        columns = ['alpha', 'training_cutoff']
        if 'training_start' in combined:
            columns.append('training_start')
        if len(group[columns].drop_duplicates()) > 1:
            raise ValueError(f'Conflicting saved alphas for {date.date()}; supply --alpha-history')
    return validate_alpha_history(combined.drop_duplicates('effective_date'))


def validate_alpha_history(alpha_history):
    """effective_date is when selection was available; cutoff excludes that day."""
    required = {'effective_date', 'training_cutoff', 'alpha'}
    if not required <= set(alpha_history.columns) or alpha_history.empty:
        raise ValueError(f'alpha_history needs nonempty columns {sorted(required)}')
    history = alpha_history.copy()
    for name in ('effective_date', 'training_cutoff'):
        history[name] = pd.to_datetime(history[name], errors='raise').dt.normalize()
    if (history[['effective_date', 'training_cutoff']].isna().any().any()
            or history.effective_date.duplicated().any()
            or (history.training_cutoff > history.effective_date).any()):
        raise ValueError('Alpha dates must be unique and training_cutoff <= effective_date')
    history['alpha'] = pd.to_numeric(history.alpha, errors='raise')
    if not np.isfinite(history.alpha).all() or (history.alpha <= 0).any():
        raise ValueError('Historical alphas must be positive and finite')
    if 'training_start' in history:
        history['training_start'] = pd.to_datetime(history.training_start, errors='raise')
        if history.training_start.isna().any() or (history.training_start >= history.training_cutoff).any():
            raise ValueError('training_start must precede training_cutoff')
    return history.sort_values('effective_date').reset_index(drop=True)


