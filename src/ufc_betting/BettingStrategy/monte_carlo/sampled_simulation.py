"""Evaluate saved predictions on sampled paths."""
from pathlib import Path
import numpy as np
import pandas as pd

def simulate_sampled_predictions(paths, odds_type, *, controls, policies,
                                 use_decay, initial_bankroll, batch_size,
                                 return_details, progress_every, return_event_exposure=False):
    """Evaluate stored predictions on stored cards; never sample or infer again."""
    from ufc_betting.BettingStrategy.inputs.frozen_predictions import read_frozen_predictions
    from ufc_betting.BettingStrategy.backtesting.engine import simulate_kelly
    from ufc_betting.BettingStrategy.settlement.betting_returns import BettingReturnCalculator
    from ufc_betting.BettingStrategy.policies.kelly_scaling import decimal_to_american
    from ufc_betting.BettingStrategy.monte_carlo.engine import settle_bankroll_paths
    all_ml, all_parlay, all_bankroll, details = [], [], [], []
    exposures = []
    prepared = []
    fast = policies is not None and not return_details
    for path_id, path in enumerate(paths):
        data = read_frozen_predictions(path)
        for column in ('proba_red', 'risk_red_proba'):
            values = data[column].to_numpy(float)
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f'Invalid saved probabilities: {column}')
        errors = data.prediction_se.to_numpy(float)
        if not np.isfinite(errors).all() or (errors < 0).any():
            raise ValueError('Saved prediction standard errors must be finite and nonnegative')
        if 'odds_type' in data and not data.odds_type.eq(odds_type).all():
            raise ValueError('Saved prediction odds_type differs from requested odds_type')
        if odds_type == 'intermediate':
            if 'execution_odds_type' not in data or not data.execution_odds_type.eq('intermediate').all():
                raise ValueError('Saved intermediate paths require intermediate prices/predictions '
                                 'and execution_odds_type="intermediate"')
            stage = 'close1'
            # Fresh prediction paths retain the actual sampled prices. Refuse
            # stale execution aliases rather than silently settling at endpoints.
            sampled_columns = ['dec_intermediate_red', 'dec_intermediate_blue']
            if any(column in data for column in sampled_columns):
                if not all(column in data for column in sampled_columns):
                    raise ValueError('Both saved intermediate price columns are required')
                execution = data[['dec_close1_red', 'dec_close1_blue']].to_numpy(float)
                if not np.allclose(execution, data[sampled_columns].to_numpy(float), rtol=1e-12, atol=1e-12):
                    raise ValueError('Execution odds differ from saved intermediate prices; regenerate predictions')
        else:
            stage = odds_type
        data['proba_blue'] = 1 - data.proba_red
        data['pred_winner'] = (data.proba_red >= .5).astype(int)
        data['proba_se'] = data.prediction_se
        data['risk_proba_blue'] = 1 - data.risk_red_proba
        for side in ('red', 'blue'):
            if f'open_{side}' not in data:
                data[f'open_{side}'] = data[f'dec_open_{side}'].map(decimal_to_american)
        if not data.winner.isin([0, 1, 2, 3]).all():
            raise ValueError('Saved prediction paths require settled outcomes (0/1 or 2/3 for void)')
        if policies is not None:
            for market in ('close1', 'close2'):
                for side in ('red', 'blue'):
                    recorded = f'recorded_{market}_{side}'
                    if recorded not in data:
                        if odds_type == 'intermediate':
                            raise ValueError('Intermediate policy selection requires recorded closing prices')
                        data[recorded] = data[f'dec_{market}_{side}']
        for prefix in ('dec', 'dec_fair'):
            for side in ('red', 'blue'):
                values = data[f'{prefix}_{stage}_{side}'].to_numpy(float)
                if not np.isfinite(values).all() or (values <= 1).any():
                    raise ValueError('Saved execution/fair prices must be finite and greater than 1')
                data[f'{prefix}_close1_{side}'] = values
        data['execution_odds_type'] = odds_type
        if fast:
            prepared.append(data)
            continue
        ml, pl, event_rows, kelly_frames, parlay_frames = [], [], [], [], []
        for date, group in data.groupby('date', sort=True):
            if policies is not None:
                kelly, parlay = BettingReturnCalculator.calculate_market_event_returns(
                    group, policies, use_decay=use_decay, calc_parlay=controls['calc_parlay'])
            else:
                kwargs = dict(controls)
                if kwargs.get('decay_rates') is not None:
                    kwargs['opening_data'] = group
                kelly, parlay = simulate_kelly(group,
                    prob_cols=['proba_blue', 'proba_red'],
                    fair_decimal_cols=['dec_fair_close1_blue', 'dec_fair_close1_red'],
                    real_decimal_cols=['dec_close1_blue', 'dec_close1_red'],
                    risk_prob_cols=['risk_proba_blue', 'risk_red_proba'],
                    pred_winner_col='pred_winner', date_col='date',
                    prediction_se_col='proba_se', init_bankroll=1., **kwargs)
            first = kelly.iloc[0]
            ml.append(float(first.event_payout_money_line))
            pl.append(float(first.get('parlay_net', 0.)))
            event_rows.append(dict(date=date, sampled_event_id=group.sampled_event_id.iloc[0],
                                   moneyline_return=ml[-1], parlay_return=pl[-1],
                                   exposure=float(first.event_total_fstar)))
            if return_details:
                kelly_frames.append(kelly)
                parlay_frames.append(parlay)
        families = dict(moneyline=np.asarray([ml]), parlay=np.asarray([pl]))
        settled = settle_bankroll_paths(families['moneyline'] + families['parlay'], initial_bankroll,
                                        family_returns=families, batch_size=batch_size)
        all_ml.append(settled['moneyline_profits'][0])
        all_parlay.append(settled['parlay_profits'][0])
        all_bankroll.append(settled['bankroll'][0])
        if return_event_exposure:
            active = np.repeat(settled['bankroll'][0, :-1] > 0, batch_size)[:len(event_rows)]
            exposures.append(np.where(active, [row['exposure'] for row in event_rows], 0.))
        if return_details:
            details.append(dict(inputs=data, kelly=pd.concat(kelly_frames, ignore_index=True),
                                parlay=pd.concat(parlay_frames, ignore_index=True),
                                event_returns=pd.DataFrame(event_rows)))
        if progress_every and (path_id == 0 or (path_id + 1) % progress_every == 0 or path_id + 1 == len(paths)):
            print(f'Saved fight paths {path_id + 1}/{len(paths)} evaluated', flush=True)
    if fast:
        from ufc_betting.BettingStrategy.monte_carlo.batched_market_paths import simulate_market_paths
        return simulate_market_paths(prepared, policies, use_decay=use_decay,
            calc_parlay=controls['calc_parlay'], initial_bankroll=initial_bankroll,
            batch_size=batch_size, progress_every=progress_every, return_event_exposure=return_event_exposure)
    result = (all_ml, all_parlay, all_bankroll)
    if return_event_exposure:
        metadata = dict(event_exposure=exposures, event_counts=[len(e) for e in exposures], batch_size=batch_size)
        if return_details:
            metadata['details'] = details
        return (*result, metadata)
    return (*result, details) if return_details else result


