"""Refit opening Logit models on the saved monthly alpha schedule."""
import numpy as np
import pandas as pd
from ufc_betting.Models.logit.prediction.alpha_history import validate_alpha_history
from ufc_betting.Models.logit.training.opening_model import fit_opening_bundle, predict_odds

def apply_monthly_logit_models(predictions, training_data, alpha_history, odds_type='close1',
                               *, model_refit_months=1):
    """Refit in every Nth calendar month, anchored to the first validation month.

    Fits each eligible selection once, before betting trials, using the saved
    training interval. Hold that model through the remaining months of its
    interval. Use the first saved selection in each scheduled month, only
    from its effective date onward. Missing selections (and events before
    availability) use the opening fallback. Fit failures are surfaced.
    """
    if (isinstance(model_refit_months, bool)
            or not isinstance(model_refit_months, (int, np.integer))
            or model_refit_months < 1):
        raise ValueError('model_refit_months must be a positive integer')
    data = predictions.copy()
    data['date'] = pd.to_datetime(data.date).dt.normalize()
    data['prediction_source'] = 'saved_open_logit'
    data['model_alpha'] = np.nan
    data['alpha_effective_date'] = pd.NaT
    data['model_training_cutoff'] = pd.NaT
    data['alpha_source'] = ''
    if alpha_history.empty:
        return data.sort_values('date', kind='stable').reset_index(drop=True)
    history = validate_alpha_history(alpha_history)
    assignments = np.full(len(data), -1, dtype=int)
    origin = data.date.min().to_period('M')
    selected_months = set()
    for index, row in history.iterrows():
        month = row.effective_date.to_period('M')
        offset = month.ordinal - origin.ordinal
        if offset < 0 or offset % model_refit_months or month in selected_months:
            continue
        selected_months.add(month)
        end = (month + int(model_refit_months)).start_time
        eligible = (data.date >= row.effective_date) & (data.date < end)
        assignments[eligible.to_numpy()] = index
    parts = [data.loc[assignments == -1].copy()]
    train = training_data.copy()
    train['date'] = pd.to_datetime(train.date).dt.normalize()
    for index in np.unique(assignments[assignments >= 0]):
        row = history.iloc[index]
        mask = train.date < row.training_cutoff
        if 'training_start' in history:
            mask &= train.date >= row.training_start
        print(f'{row.effective_date.date()}: refitting opening Logit with saved alpha '
              f'{row.alpha:.6g} on {int(mask.sum())} prior fights', flush=True)
        bundle = fit_opening_bundle(train.loc[mask], row.training_cutoff, row.alpha)
        part = predict_odds(data.loc[assignments == index], bundle, odds_type)
        part['prediction_source'] = 'refitted_monthly_open_logit'
        part['alpha_effective_date'] = row.effective_date
        part['model_training_cutoff'] = row.training_cutoff
        part['alpha_source'] = row.get('alpha_source', 'supplied_alpha_history')
        parts.append(part)
    return pd.concat([part for part in parts if not part.empty], ignore_index=True).sort_values(
        'date', kind='stable').reset_index(drop=True)


