"""Upcoming picks from the opening inference model and saved policies."""
from pathlib import Path

import joblib
import statsmodels.api as sm

from ufc_betting.config import config, settings
from ufc_betting.UpcomingPicks.betting_pipeline import betting_pipeline, seperate_bets_dfs


def generate_bets(df, select_odds=None, return_event_ev=False, *,
                  comparison_dir=None, fit_mode=None, params_dir=None,
                  betting_params=None, bankroll=None, use_decay=True, registry_root=None):
    """Use the opening inference fit at each market's odds, matching Event Scaling.

    Defaults use each market's display.upcoming model and policy from the
    frontend registry. Raw allocations are published for results accounting;
    the frontend's selected filter is applied once when building its reports.
    Live predictions default to train+validation fits. Set fit_mode='train'
    to use the train-only artifacts used by the validation parameter search.
    Saved policies are loaded on each call; no models or policies are fitted.
    """
    if fit_mode not in (None, 'train', 'trainval'):
        raise ValueError('fit_mode must be train or trainval')
    if select_odds is not None and (isinstance(select_odds, bool) or select_odds not in (0, 1, 2)):
        raise ValueError('select_odds must be None, 0, 1, or 2')
    stages = ['open', 'close1', 'close2']
    selections = resolve_models(comparison_dir=comparison_dir, fit_mode=fit_mode,
                               registry_root=registry_root)
    models, scalers, encoders, features = [], [], [], []
    frame = df.copy()
    for stage in stages:
        selection = selections[stage]
        directory = selection['directory']
        # model_se is the inference probability model, not just an SE companion.
        model = sm.load(directory / 'model_se.pkl')
        scaler = joblib.load(directory / 'scaler.pkl')
        encoder = joblib.load(directory / 'encoder.pkl')
        models.append(model)
        scalers.append(scaler)
        encoders.append(encoder)
        features.append([name for transformer in (scaler, encoder) if transformer is not None
                         for name in transformer.feature_names_in_])
        for column in (() if encoder is None else encoder.feature_names_in_):
            if column in frame:
                frame[column] = frame[column].astype('category')

    if comparison_dir is None and params_dir is None and betting_params is None:
        betting_params = {stage: selections[stage]['policy'] for stage in stages}
    if bankroll is None and comparison_dir is None:
        amounts = {selections[stage]['bankroll'] for stage in stages}
        if len(amounts) != 1:
            raise ValueError('Selected upcoming models must share a bankroll, or pass bankroll explicitly')
        bankroll = amounts.pop()
    result = betting_pipeline(
        upcoming_df=frame, feats_list=features, model_list=models,
        scaler_list=scalers, encoder_list=encoders, type_list=stages,
        fair_odds_list=[[f'dec_fair_{stage}_blue', f'dec_fair_{stage}_red'] for stage in stages],
        real_odds_list=[[f'dec_{stage}_blue', f'dec_{stage}_red'] for stage in stages],
        bankroll=config.bankroll if bankroll is None else bankroll,
        model_se_list=models, params_dir=params_dir, betting_params=betting_params,
        use_decay=use_decay, return_event_ev=return_event_ev, opening_model=True,
    )
    moneylines, parlays = result[:2]
    if select_odds is not None:
        singles, tickets = seperate_bets_dfs(moneylines, parlays, stages)
        moneylines, parlays = singles[select_odds], tickets[select_odds]
    return (moneylines, parlays, result[2]) if return_event_ev else (moneylines, parlays)


def resolve_models(*, comparison_dir=None, fit_mode=None, registry_root=None):
    """Resolve explicit artifacts or the per-market frontend selections; no fallback."""
    stages = ('open', 'close1', 'close2')
    if comparison_dir is not None:
        return {stage: dict(directory=Path(comparison_dir) / (fit_mode or 'trainval') / 'open')
                for stage in stages}
    from ufc_betting.Frontend.registry import ROOT, inside, load_registry, selected_models
    from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
    root = Path(registry_root) if registry_root is not None else ROOT
    result = {}
    for model, market, spec in selected_models(load_registry(root), 'upcoming'):
        if model['model_type'] != 'logit' or model['training_market'] != 'open' or model['probability_model'] != 'inference':
            raise ValueError('Upcoming publishing currently requires opening-trained inference Logit bundles')
        bundle = inside(root, model['directory'])
        fit = fit_mode or model['live_fit']
        if fit not in ('train', 'trainval'):
            raise ValueError('Selected upcoming live_fit must be train or trainval')
        directory = inside(bundle, f'models/{fit}/open')
        for name in ('model_se.pkl', 'scaler.pkl', 'encoder.pkl'):
            if not (directory / name).is_file():
                raise FileNotFoundError(f'Missing selected upcoming artifact: {directory / name}')
        policy = inside(bundle, spec['kelly'])
        BettingParams.load(policy)
        result[market] = dict(directory=directory, policy=policy, bankroll=float(model['upcoming_bankroll']),
                              model_id=model['id'], fit=fit)
    if set(result) != set(stages):
        raise ValueError('Enable exactly one display.upcoming model for each of open, close1 and close2 in registry.json')
    return result


def check_models():
    """Preflight selected saved artifacts before the workflow scrapes or publishes."""
    for market, selection in resolve_models().items():
        directory = selection['directory']
        sm.load(directory / 'model_se.pkl')
        transforms = [joblib.load(directory / name) for name in ('scaler.pkl', 'encoder.pkl')]
        features = [name for transformer in transforms if transformer is not None
                    for name in transformer.feature_names_in_]
        if not features:
            raise ValueError(f'No fitted input schema: {directory}')
        print(f'[upcoming] {market}: {selection["model_id"]}/{selection["fit"]} | '
              f'{len(features)} inputs | {selection["policy"]}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Check the models used by upcoming-pick publishing.')
    parser.add_argument('--check', action='store_true', required=True)
    parser.parse_args()
    check_models()
