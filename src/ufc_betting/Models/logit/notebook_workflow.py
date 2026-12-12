"""In-memory helpers for test_model.ipynb; importing never fits or saves anything."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder
from ufc_betting.Models.logit.training.statistical_functions import train_logit_model, check_vif
from ufc_betting.Models.logit.training.lr_workflow import score_predictions
from ufc_betting.Models.logit.prediction.inference import predict_logit
from ufc_betting.Models.logit.reporting.visual_functions import plot_model_metrics
from ufc_betting.Models.logit.bet_results.reports import KellyReport, run_results


def load_experiment(*, history_path, test_data_path, features, model_market,
                    train_start, val_start, test_start):
    """Load the chosen inputs and fit preprocessing on training rows only."""
    train_start, val_start, test_start = map(pd.Timestamp, (train_start, val_start, test_start))
    if not train_start < val_start < test_start:
        raise ValueError('Require train_start < val_start < test_start')
    if model_market not in ('open', 'close1', 'close2'):
        raise ValueError('Unknown model_market')
    if not features or len(set(features)) != len(features):
        raise ValueError('Features must be nonempty and unique')
    if {'date', 'winner', 'winner_name', 'method'}.intersection(features):
        raise ValueError('Outcome/date columns cannot be training features')
    if Path(history_path).is_dir():
        suffix = '' if model_market == 'open' else f'_{model_market}'
        history = pd.concat([pd.read_csv(Path(history_path) / f'{split}{suffix}.csv')
                             for split in ('train', 'val', 'test')], ignore_index=True)
    else:
        history = pd.read_csv(history_path)
    history['date'] = pd.to_datetime(history.date, errors='raise').dt.normalize()
    if test_data_path is not None:
        test_data = pd.read_csv(test_data_path)
        test_data['date'] = pd.to_datetime(test_data.date, errors='raise').dt.normalize()
        data = pd.concat([history.loc[history.date < test_start],
                          test_data.loc[test_data.date >= test_start]], ignore_index=True)
    else:
        data = history.copy()
    data = data.loc[data.date > train_start].copy()
    keys = ['date', 'fighter_red', 'fighter_blue']
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError('Fight keys must be nonmissing and unique')
    odds_columns = [f'dec_{prefix}{model_market}_{side}'
                    for prefix in ('', 'fair_') for side in ('red', 'blue')]
    missing = set(features + odds_columns) - set(data)
    if missing:
        raise ValueError(f'Missing input columns: {sorted(missing)}')
    before = len(data)
    data = data.dropna(subset=features + odds_columns).copy()
    print(f'Excluded {before - len(data)} rows with missing required features/odds.')
    builder = TrainTestBuilder(data, features, 'winner', 'date', model_market,
        train_start.year, train_start.month, train_start.day,
        required_features_only=True, retain_void_evaluation=True)
    pkt = builder.prepare_train_test(val_start_date=val_start, test_start_date=test_start,
                                     scale=True, save_split=False)
    display(pkt['split_summary'])
    return pkt


def _model(fit, probability_model):
    if probability_model not in ('inference', 'regularized'):
        raise ValueError('probability_model must be inference or regularized')
    return fit['model_se' if probability_model == 'inference' else 'model']


def fit_experiment(pkt, *, regularized, alpha, probability_model='inference'):
    """Fit once, display diagnostics, and retain all fitted objects in memory."""
    if probability_model not in ('inference', 'regularized'):
        raise ValueError('probability_model must be inference or regularized')
    fit = train_logit_model(pkt['X_train'], pkt['y_train'], pkt['X_val'], pkt['y_val'],
        cov_type='HC3', reg=regularized, alpha=alpha, evaluation_label='VAL',
        report_probability_models=(probability_model,))
    model = _model(fit, probability_model)
    intervals = np.asarray(model.conf_int())
    coefficients = pd.DataFrame({
        'coefficient': model.params, 'standard_error': model.bse, 'p_value': model.pvalues,
        'ci_lower': intervals[:, 0], 'ci_upper': intervals[:, 1],
    })
    diagnostics = pd.DataFrame([dict(
        model=probability_model, nobs=model.nobs, log_likelihood=model.llf,
        aic=model.aic, bic=model.bic, pseudo_r_squared=model.prsquared,
        converged=model.mle_retvals.get('converged'),
        design_rank=np.linalg.matrix_rank(model.model.exog),
        condition_number=np.linalg.cond(model.model.exog))]).set_index('model')
    display(coefficients)
    display(diagnostics)
    vif = check_vif(pkt['X_train'])
    display(vif)
    return fit, coefficients, diagnostics, vif


def _validate_markets(model_market, markets):
    markets = tuple(markets)
    if model_market not in ('open', 'close1', 'close2'):
        raise ValueError('Unknown model_market')
    if not markets or len(set(markets)) != len(markets):
        raise ValueError('Select at least one unique evaluation market')
    if not set(markets) <= {'open', 'close1', 'close2'}:
        raise ValueError('Unknown evaluation market')
    if model_market != 'open' and markets != (model_market,):
        raise ValueError('Closing models can only be evaluated at their own odds market')
    return markets


def evaluate_markets(pkt, fit, *, model_market, markets, probability_model='inference', n_bins=10):
    """Predict all splits at requested odds using one model and training transforms.

    Opening models use recorded closing feature values before scaling, exactly as
    run_inference does. No refit occurs. Missing closing inputs affect that market
    only. predictions[market][split] keeps each probability/odds pairing together.
    """
    markets = _validate_markets(model_market, markets)
    model = _model(fit, probability_model)
    names = [name for transformer in (pkt['scaler'], pkt['encoder']) if transformer is not None
             for name in transformer.feature_names_in_]
    predictions, rows = {}, []
    for market in markets:
        predictions[market] = {}
        switch = model_market == 'open' and market != 'open'
        required = [name.replace('open', market) if switch else name for name in names]
        required += [f'dec_{market}_{side}' for side in ('red', 'blue')]
        for split in ('train', 'val', 'test'):
            frame = pkt[f'{split}_df'].copy()
            missing = set(required) - set(frame)
            if missing:
                raise ValueError(f'{market}: missing input columns: {sorted(missing)}')
            before = len(frame)
            frame = frame.dropna(subset=required).copy()
            excluded = before - len(frame)
            if excluded:
                print(f'{split}/{market}: excluded {excluded} rows with missing required inputs.')
            if frame.empty:
                raise ValueError(f'{split}/{market}: no eligible predictions')
            # Reuse the exact original design for the training market.
            design = (TrainTestBuilder.prepare_inference_data(
                frame, pkt['scaler'], pkt['encoder'], switch_open_odds=True, odds_type=market)
                if switch else pkt[f'X_{split}'].loc[frame.index])
            output = predict_logit(design, model, fit['model_se'])
            frame = frame.drop(columns=[
                'choice_proba', 'choice_fighter_bool', 'risk_choice_proba',
                'risk_proba_red', 'risk_proba_blue', 'se', 'proba_se'], errors='ignore')
            for column in output:
                frame[column] = output[column].to_numpy()
            frame['proba_blue'] = 1 - frame.proba_red
            frame['risk_red_proba'] = frame.proba_red
            frame['prediction_se'] = frame.proba_se
            frame['probability_model'] = probability_model
            predictions[market][split] = frame
            rows.append(dict(model=probability_model, model_market=model_market, odds=market,
                split=split, held_out=split != 'train', excluded_rows=excluded,
                **score_predictions(frame, n_bins=n_bins)))
    metrics = pd.DataFrame(rows).set_index(['model', 'model_market', 'odds', 'split'])
    display(metrics.rename(columns={'ece': 'expected_calibration_error'}))
    return predictions, metrics


def plot_prediction_diagnostics(predictions, *, model_market, splits=('val', 'test')):
    for market, frames in predictions.items():
        for split in splits:
            frame = frames[split]
            settled = frame.loc[frame.winner.isin([0, 1])]
            if settled.winner.nunique() < 2:
                print(f'{split}/{market}: ROC plot skipped because only one outcome class is present.')
                continue
            plot_model_metrics(settled.winner, settled.pred_winner, settled.proba_red,
                suptitle=f'{model_market} model at {market} odds — {split}', path=None)


def run_betting_reports(predictions, *, model_market, probability_model, markets, splits,
                        initial_bankroll, kelly_params):
    """Report each selected split/market with its matching in-memory probabilities."""
    markets = _validate_markets(model_market, markets)
    results = {}
    for split in splits:
        results[split] = {}
        for market in markets:
            print(f'{split.upper()}: {probability_model}, {model_market} model at {market} odds')
            report = KellyReport(probability_model,
                'open_models' if model_market == 'open' else 'market_models',
                split, initial_bankroll=initial_bankroll)
            results[split].update(run_results(
                report, markets=(market,), show_probability_diagnostics=False,
                predictions={market: predictions[market][split]},
                betting_params={market: kelly_params[market]}))
            moneylines, parlays = results[split][market]
            display(moneylines.tail())
            display(parlays.tail())
    return results


def plot_fractional_kelly(predictions, *, markets, splits, fractions, initial_bankroll):
    """Display the notebook's independent, event-compounded moneyline baseline."""
    fig, axes = plt.subplots(len(splits), len(markets),
        figsize=(8 * len(markets), 6 * len(splits)), squeeze=False)
    paths = {}
    for row, split in enumerate(splits):
        paths[split] = {}
        for col, market in enumerate(markets):
            frame = predictions[market][split].copy().sort_values('date')
            odds = frame[[f'dec_{market}_red', f'dec_{market}_blue']].to_numpy(float)
            p = frame['proba_red'].to_numpy(float)
            winner = frame['winner'].to_numpy(float)
            choose_red = p * odds[:, 0] - 1.0 >= (1.0 - p) * odds[:, 1] - 1.0
            chosen_p = np.where(choose_red, p, 1.0 - p)
            chosen_odds = np.where(choose_red, odds[:, 0], odds[:, 1])
            full_kelly = np.maximum(0.0, (chosen_p * chosen_odds - 1.0) / (chosen_odds - 1.0))
            unit_profit = np.where(choose_red == (winner == 1), chosen_odds - 1.0, -1.0)
            events = pd.DataFrame({'date': pd.to_datetime(frame['date']),
                'return': full_kelly * unit_profit}).groupby('date')['return'].sum()
            bankrolls = pd.DataFrame(index=events.index)
            ax = axes[row, col]
            for fraction in fractions:
                bankrolls[fraction] = initial_bankroll * np.cumprod(1 + fraction * events.to_numpy(float))
                ax.plot(bankrolls.index, bankrolls[fraction], marker='o', linewidth=1.8,
                        label=f'{fraction:.0%} Kelly')
            paths[split][market] = bankrolls
            ax.axhline(initial_bankroll, color='gray', linestyle='--', linewidth=1)
            ax.set(title=f'{split}: {market} odds — Moneylines', xlabel='Event date', ylabel='Bankroll ($)')
            ax.grid(alpha=0.25)
            ax.legend(ncol=2)
    fig.autofmt_xdate()
    plt.show()
    return paths
