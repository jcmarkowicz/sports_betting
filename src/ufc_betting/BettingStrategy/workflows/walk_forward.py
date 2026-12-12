"""Walk-forward tuning and evaluation of betting parameters."""

from pathlib import Path
import sys

if __package__ in (None, ''):
    project_root = next(parent for parent in Path(__file__).resolve().parents
                        if (parent / 'pyproject.toml').is_file())
    sys.path.insert(0, str(project_root / 'src'))

import numpy as np
import pandas as pd
from ufc_betting.BettingStrategy.search.kelly.frozen_betting import FrozenBettingSearch
from ufc_betting.BettingStrategy.inputs.prediction_inputs import kelly_simulation_input


def walk_forward_validation(predictions, odds_type='close1', *, burn_in_months=6,
                            refit_months=3, n_trials=100, k=1000,
                            risk_penalty=.25, initial_bankroll=500., seed=42):
    """Tune on ALL prior validation events, then bet until the next refit.

    Burn-in starts at the first validation event's date. Boundaries are that
    date plus calendar-month offsets; history is strictly before each boundary
    and evaluation is [boundary, next_boundary). Burn-in events are used only
    for tuning. Later refits retain them and add every newly observed event.
    `refit_months` controls betting-parameter searches. Monthly model selection
    occurs in load_validation_predictions; historical predictions stay frozen.
    Empty evaluation intervals are skipped. The last interval may be partial.
    Returns event_results (one continuous bankroll), refit_results, studies,
    betting_data (post-burn-in fights with best_* controls), and kelly_sim_kwargs.
    Pass the latter two directly to simulate_kelly:
        simulate_kelly(result['betting_data'], **result['kelly_sim_kwargs'])
    """
    for name, value in [('burn_in_months', burn_in_months), ('refit_months', refit_months)]:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    # Validate the entire cohort before any searches, including burn-in rows.
    validated = FrozenBettingSearch(predictions, odds_type=odds_type, k=k,
                                    initial_bankroll=initial_bankroll, seed=seed,
                                    risk_penalty=risk_penalty)
    frame = validated.frame
    origin = frame.date.min()
    first_start = origin + pd.DateOffset(months=int(burn_in_months))
    if first_start > frame.date.max():
        raise ValueError('No validation events remain after the burn-in period')
    paths, refits, studies = [], [], {}
    betting_frames = []
    offset = int(burn_in_months)
    while origin + pd.DateOffset(months=offset) <= frame.date.max():
        start = origin + pd.DateOffset(months=offset)
        end = origin + pd.DateOffset(months=offset + int(refit_months))
        history = frame.loc[frame.date < start]
        evaluation = frame.loc[(frame.date >= start) & (frame.date < end)]
        offset += int(refit_months)
        if evaluation.empty:
            continue
        refit_seed = seed + len(refits)
        search = FrozenBettingSearch(history, odds_type=odds_type, k=k,
                                     initial_bankroll=initial_bankroll, seed=refit_seed,
                                     risk_penalty=risk_penalty)
        print(f'{start.date()}: tuning on all {history.date.nunique()} prior events; '
              f'evaluating {evaluation.date.nunique()} events', flush=True)
        study = search.run(n_trials=n_trials, seed=refit_seed)
        evaluator = FrozenBettingSearch(evaluation, odds_type=odds_type, k=2,
                                        initial_bankroll=initial_bankroll,
                                        seed=refit_seed, risk_penalty=risk_penalty)
        events = evaluator.event_returns(study.best_params)
        events['refit_start'] = start
        betting_frame = evaluation.copy()
        betting_frame['refit_start'] = start
        betting_frame['pred_winner'] = (betting_frame.proba_red >= .5).astype(int)
        betting_frame['proba_blue'] = 1 - betting_frame.proba_red
        for name, value in study.best_params.items():
            events[name] = value
            betting_frame[f'best_{name}'] = value
        betting_frames.append(betting_frame)
        paths.append(events)
        studies[str(start.date())] = study
        refits.append(dict(refit_start=start, next_refit=end,
                           history_start=history.date.min(), history_end=history.date.max(),
                           history_fights=len(history), history_events=history.date.nunique(),
                           evaluation_end=evaluation.date.max(),
                           evaluation_events=evaluation.date.nunique(),
                           best_value=study.best_value, **study.best_params))
    events = pd.concat(paths, ignore_index=True).sort_values('date').reset_index(drop=True)
    events['bankroll'] = initial_bankroll * (1 + events.event_return).cumprod()
    betting_data, kelly_kwargs = kelly_simulation_input(
        pd.concat(betting_frames, ignore_index=True), odds_type, initial_bankroll)
    return dict(event_results=events, refit_results=pd.DataFrame(refits), studies=studies,
                betting_data=betting_data, kelly_sim_kwargs=kelly_kwargs,
                burn_in_start=origin, first_evaluation_start=first_start)
