"""Model-independent loading and attachment of frozen predictions to saved fight paths.

Matching uses original source dates and oriented fighter names. Missing fights
raise by default; explicitly enabled skipping warns and omits unmatched rows
in memory. Saved paths are untouched. Prices and outcomes must match.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
from ufc_betting.BettingStrategy.paths.sampled_paths import load_sampled_paths


def validate_date_window(frame, start_date, stop_date, *, date_column='date', label='Dataset'):
    """Require all original dates inside [start_date, stop_date), without filtering."""
    start, stop = pd.Timestamp(start_date), pd.Timestamp(stop_date)
    if start >= stop:
        raise ValueError('start_date must be earlier than exclusive stop_date')
    dates = pd.to_datetime(frame[date_column], errors='raise')
    if frame.empty or dates.isna().any() or not (dates.ge(start) & dates.lt(stop)).all():
        raise ValueError(f'{label} dates must be in [{start.date()}, {stop.date()})')
    return dict(start_date=str(dates.min().date()), end_date=str(dates.max().date()))


def load_model_predictions(source, *, column_map=None, standard_error=None,
                           start_date=None, stop_date=None):
    """Load a CSV/DataFrame from any model using source-to-canonical column names.

    Canonical keys are date/fighter_red/fighter_blue; probabilities use proba_red.
    Use standard_error=0.0 explicitly for models without uncertainty estimates.
    Existing chosen-side probability schemas are supported by the shared reader.
    """
    from ufc_betting.BettingStrategy.inputs.frozen_predictions import read_frozen_predictions
    frame = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, float_precision='round_trip')
    frame = frame.rename(columns=column_map or {})
    if standard_error is not None:
        frame = frame.drop(columns=['se', 'proba_se'], errors='ignore')
        frame['prediction_se'] = standard_error
    frame = read_frozen_predictions(frame)
    if 'date' in frame:
        frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.normalize()
    if start_date is not None or stop_date is not None:
        if start_date is None or stop_date is None:
            raise ValueError('Supply both start_date and stop_date')
        validate_date_window(frame, start_date, stop_date, label='Predictions')
    return frame


def validate_event_alignment(frame, predictions, *, require_all_events=False):
    """Compare original donor events, never the synthetic bootstrap schedule.

    A sampled path may omit original events. Full source-cohort validation can
    require the same event dates on both sides with require_all_events=True.
    """
    source_dates = pd.to_datetime(frame['source_date'], errors='raise').dt.normalize()
    prediction_dates = pd.to_datetime(predictions['date'], errors='raise').dt.normalize()
    if source_dates.isna().any() or prediction_dates.isna().any():
        raise ValueError('Event alignment error: event dates must not be missing')
    missing = set(source_dates) - set(prediction_dates)
    extra = set(prediction_dates) - set(source_dates) if require_all_events else set()
    if missing or extra:
        raise ValueError(
            'Event alignment error: '
            f'missing prediction events={sorted(str(d.date()) for d in missing)}; '
            f'prediction events outside path source={sorted(str(d.date()) for d in extra)}')
    if 'source_event_name' in frame and 'event_name' in predictions:
        expected = set(zip(prediction_dates, predictions['event_name']))
        actual = set(zip(source_dates, frame['source_event_name']))
        if frame.source_event_name.isna().any() or predictions.event_name.isna().any() or actual - expected:
            raise ValueError(f'Event alignment error: source event names do not match predictions: {list(actual - expected)[:5]}')


def attach_path_predictions(paths, predictions, *, odds_type, n_paths=None, random_state=None,
                            skip_missing_predictions=False):
    """Attach a chosen prediction set to fixed donor fights without resampling.

    Match the original date and oriented fighter names, not the synthetic date
    or CSV row order. Every sampled donor must have exactly one prediction.
    Returns new frames; neither saved paths nor prediction inputs are changed.
    Only recorded-price paths are supported; sampled prices need fresh inference.
    n_paths optionally samples whole paths without replacement; random_state
    makes the selection reproducible across prediction sets. None uses all paths.
    """
    from ufc_betting.BettingStrategy.inputs.frozen_predictions import read_frozen_predictions

    if odds_type not in ('open', 'close1', 'close2'):
        raise ValueError('odds_type must be open, close1, or close2')
    predictions = read_frozen_predictions(predictions)
    keys = ['date', 'fighter_red', 'fighter_blue']
    if not set(keys) <= set(predictions):
        raise ValueError(f'Prediction matching requires {keys}')
    predictions['date'] = pd.to_datetime(predictions.date, errors='raise').dt.normalize()
    if predictions[keys].isna().any().any() or predictions.duplicated(keys).any():
        raise ValueError('Prediction fight keys must be nonmissing and unique')
    for col in ('proba_red', 'risk_red_proba', 'prediction_se'):
        values = predictions[col].to_numpy(float)
        if (not np.isfinite(values).all() or (values < 0).any()
                or (col != 'prediction_se' and (values > 1).any())):
            raise ValueError(f'Invalid prediction values: {col}')
    # Full inference exports may contain hundreds of unrelated feature columns.
    # Reindex only prediction fields and the prices/outcomes checked below.
    lookup_columns = keys + ['proba_red', 'risk_red_proba', 'prediction_se']
    lookup_columns += [col for col in (
        'winner', *(f'{prefix}_{odds_type}_{side}'
                    for prefix in ('dec', 'dec_fair') for side in ('red', 'blue'))
    ) if col in predictions]
    lookup = predictions[lookup_columns].set_index(keys)
    outputs = []
    skipped_keys, skipped_rows = set(), 0
    for frame in load_sampled_paths(paths, n_paths=n_paths, random_state=random_state):
        if (frame.attrs.get('generation', {}).get('sample_prices', False)
                or ('execution_odds_type' in frame and frame.execution_odds_type.eq('intermediate').any())):
            raise ValueError('Sampled-price paths require predictions for their sampled prices')
        if not {'source_date', 'fighter_red', 'fighter_blue'} <= set(frame):
            raise ValueError('Paths require source_date and fighter names for prediction matching')
        if not skip_missing_predictions:
            validate_event_alignment(frame, predictions)
        # A card with no eligible fights remains a scheduled zero-bet event.
        frame.attrs.setdefault('scheduled_event_dates',
                               pd.DatetimeIndex(frame.date).normalize().unique().sort_values().astype(str).tolist())
        donor_keys = pd.MultiIndex.from_arrays([
            pd.to_datetime(frame.source_date).dt.normalize(), frame.fighter_red, frame.fighter_blue,
        ], names=keys)
        missing = ~donor_keys.isin(lookup.index)
        if missing.any():
            if not skip_missing_predictions:
                raise ValueError(f'Missing predictions for sampled fights: {donor_keys[missing].unique().tolist()[:5]}')
            if not skipped_keys:
                warnings.warn('Missing predictions for sampled fights; unmatched rows will be skipped. '
                              f'First affected path: {int(missing.sum())} rows, '
                              f'{len(donor_keys[missing].unique())} unique fights. '
                              'Search results use only fights with available predictions.',
                              UserWarning, stacklevel=2)
            skipped_keys.update(donor_keys[missing].tolist())
            skipped_rows += int(missing.sum())
            frame = frame.loc[~missing].copy()
            frame.attrs['missing_prediction_rows_skipped'] = int(missing.sum())
            donor_keys = donor_keys[~missing]
            if frame.empty:
                raise ValueError('No fights with predictions remain in a sampled path')
        matched = lookup.reindex(donor_keys)
        if skip_missing_predictions:
            validate_event_alignment(frame, predictions)
        if 'winner' in matched and not np.array_equal(matched.winner.to_numpy(), frame.winner.to_numpy()):
            raise ValueError('Prediction outcomes do not match sampled donor outcomes')
        for prefix in ('dec', 'dec_fair'):
            for side in ('red', 'blue'):
                col = f'{prefix}_{odds_type}_{side}'
                values = frame[col].to_numpy(float)
                if not np.isfinite(values).all() or (values <= 1).any():
                    raise ValueError(f'Invalid path prices: {col}')
                if col in matched and not np.allclose(values, matched[col].to_numpy(float), rtol=1e-9, atol=1e-10):
                    raise ValueError(f'Prediction prices do not match sampled donor prices: {col}')
        # Remove aliases which otherwise take precedence over the chosen set.
        frame = frame.drop(columns=[col for col in (
            'choice_proba', 'risk_choice_proba', 'choice_fighter_bool', 'se',
            'correct_pred', 'prob_winner',
        ) if col in frame])
        for col in ('proba_red', 'risk_red_proba', 'prediction_se'):
            frame[col] = matched[col].to_numpy()
        frame['proba_blue'] = 1 - frame.proba_red
        frame['risk_proba_red'] = frame.risk_red_proba
        frame['risk_proba_blue'] = 1 - frame.risk_red_proba
        frame['proba_se'] = frame.prediction_se
        frame['pred_winner'] = (frame.proba_red >= .5).astype(int)
        frame['odds_type'] = odds_type
        frame['execution_odds_type'] = odds_type
        frame.attrs['generation'] = dict(frame.attrs.get('generation', {}),
                                         odds_type=odds_type, sample_prices=False)
        outputs.append(frame)
    for frame in outputs:
        frame.attrs['prediction_coverage'] = dict(
            skipped_unique_fights=len(skipped_keys), skipped_sampled_rows=skipped_rows)
    return outputs


