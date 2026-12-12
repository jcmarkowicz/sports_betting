"""Opening two-leg parlay datasets, direct probabilities and saved-run reports."""
from itertools import combinations, product
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder
from .train import latest_lasso_ranking, load_stat_features, read_split, remove_previous_run, write_json


LABEL = 'parlay_won'
GROUP = '_card_fold'
CHOICE_FEATURES = ['leg1_choice_red', 'leg2_choice_red',
                   'leg1_decimal_odds', 'leg2_decimal_odds', 'parlay_decimal_odds']


def parlay_feature_names(features):
    return [f'leg{leg}__{name}' for leg in (1, 2) for name in features] + CHOICE_FEATURES


def build_parlay_rows(fights, features, *, include_features=True):
    """Four selections per unordered pair, with deterministic leg ordering.

    Actual winners and void flags are settlement metadata, never model features.
    Tickets with a void leg retain an unknown binary label and remain predictable.
    """
    required = set(features) | {'date', 'fighter_red', 'fighter_blue',
                               'dec_open_red', 'dec_open_blue'}
    missing = required - set(fights)
    if missing:
        raise ValueError(f'Missing parlay input columns: {sorted(missing)}')
    fights = fights.copy()
    fights['date'] = pd.to_datetime(fights.date, errors='raise').dt.normalize()
    keys = ['date', 'fighter_red', 'fighter_blue']
    if fights[keys].isna().any().any() or fights.duplicated(keys).any():
        raise ValueError('Fight keys must be nonmissing and unique')
    if 'winner' not in fights:
        fights['winner'] = np.nan
    if not (fights.winner.isna() | fights.winner.isin([0, 1, 2, 3])).all():
        raise ValueError('Unrecognized fight outcomes')
    fights = TrainTestBuilder.exclude_known_bad_fights(fights)
    if 'event_name' not in fights:
        fights['event_name'] = fights.date.dt.strftime('%Y-%m-%d')
    if fights.event_name.isna().any():
        raise ValueError('Missing event names')
    prices = fights[['dec_open_red', 'dec_open_blue']].apply(pd.to_numeric, errors='raise')
    usable = np.isfinite(prices).all(axis=1) & prices.gt(1).all(axis=1)
    fights = fights.loc[usable].sort_values(
        ['date', 'event_name', 'fighter_red', 'fighter_blue'], kind='stable').reset_index(drop=True)
    fights['_event_key'] = fights.date.dt.strftime('%Y-%m-%d') + '|' + fights.event_name.astype(str)
    fights['_fight_key'] = [json.dumps([str(d.date()), r, b])
                            for d, r, b in fights[keys].itertuples(index=False, name=None)]
    # Construct a single index gather rather than copying 1,160 values in Python per ticket.
    leg1, leg2, choice1, choice2 = [], [], [], []
    for _, card in fights.groupby('_event_key', sort=False):
        for i, j in combinations(card.index, 2):
            # Same fighter cannot appear twice in one ticket.
            if {fights.at[i, 'fighter_red'], fights.at[i, 'fighter_blue']} & {
                    fights.at[j, 'fighter_red'], fights.at[j, 'fighter_blue']}:
                raise ValueError('A fighter appears in more than one fight on the same card')
            for a, b in product((0, 1), repeat=2):
                leg1.append(i)
                leg2.append(j)
                choice1.append(a)
                choice2.append(b)
    if not leg1:
        raise ValueError('No eligible two-fight combinations')
    indices = [np.asarray(leg1), np.asarray(leg2)]
    rows = pd.DataFrame()
    rows['date'] = fights.date.to_numpy()[indices[0]]
    rows['event_name'] = fights.event_name.to_numpy()[indices[0]]
    rows['event_key'] = fights._event_key.to_numpy()[indices[0]]
    for leg, (idx, choices) in enumerate(zip(indices, (choice1, choice2)), start=1):
        choices = np.asarray(choices, dtype=np.int8)
        frame = fights.iloc[idx]
        rows[f'leg{leg}_fight_id'] = frame._fight_key.to_numpy()
        rows[f'leg{leg}_choice_red'] = choices
        rows[f'leg{leg}_fighter'] = np.where(choices == 1, frame.fighter_red, frame.fighter_blue)
        rows[f'leg{leg}_decimal_odds'] = np.where(choices == 1, frame.dec_open_red, frame.dec_open_blue).astype(float)
        if {'dec_fair_open_red', 'dec_fair_open_blue'}.issubset(frame.columns):
            rows[f'leg{leg}_fair_decimal_odds'] = np.where(
                choices == 1, frame.dec_fair_open_red, frame.dec_fair_open_blue).astype(float)
        rows[f'leg{leg}_winner'] = frame.winner.to_numpy()
        rows[f'leg{leg}_void'] = frame.winner.isin([2, 3]).to_numpy()
        rows[f'leg{leg}_won'] = choices == frame.winner.to_numpy()
    rows['parlay_decimal_odds'] = rows.leg1_decimal_odds * rows.leg2_decimal_odds
    if 'leg1_fair_decimal_odds' in rows:
        rows['parlay_fair_decimal_odds'] = rows.leg1_fair_decimal_odds * rows.leg2_fair_decimal_odds
    rows['pair_id'] = [json.dumps([a, b]) for a, b in zip(rows.leg1_fight_id, rows.leg2_fight_id)]
    rows['ticket_id'] = rows.pair_id + '|' + rows.leg1_choice_red.astype(str) + rows.leg2_choice_red.astype(str)
    void = rows.leg1_void | rows.leg2_void
    resolved = rows.leg1_winner.notna() & rows.leg2_winner.notna()
    rows[LABEL] = np.where(void | ~resolved, np.nan, (rows.leg1_won & rows.leg2_won).astype(int))
    # Standard settlement: remove void legs, refund both-void tickets.
    lost = (~rows.leg1_void & ~rows.leg1_won) | (~rows.leg2_void & ~rows.leg2_won)
    effective_odds = np.where(rows.leg1_void, 1., rows.leg1_decimal_odds) * np.where(
        rows.leg2_void, 1., rows.leg2_decimal_odds)
    rows['settled_decimal_return'] = np.where(resolved, np.where(lost, 0., effective_odds), np.nan)
    if include_features:
        blocks = [fights.iloc[idx][features].reset_index(drop=True).add_prefix(f'leg{leg}__')
                  for leg, idx in enumerate(indices, start=1)]
        rows = pd.concat([rows, *blocks], axis=1)
    rows.attrs['excluded_invalid_price_fights'] = int((~usable).sum())
    return rows


def predict_parlays(predictor, rows, feature_names, *, model=None, normalize=True):
    """Score every choice before settlement; optionally enforce pair probabilities sum to one."""
    raw = np.asarray(predictor.predict_proba(rows[feature_names], model=model)[1], dtype=float)
    if len(raw) != len(rows) or not np.isfinite(raw).all() or ((raw < 0) | (raw > 1)).any():
        raise ValueError('Invalid predicted parlay probabilities')
    result = rows.drop(columns=[c for c in rows if c.startswith(('leg1__', 'leg2__'))]).copy()
    result['parlay_probability_raw'] = raw
    if normalize:
        if not result.groupby('pair_id').size().eq(4).all():
            raise ValueError('Normalization requires all four selections per fight pair')
        total = result.groupby('pair_id').parlay_probability_raw.transform('sum')
        result['parlay_probability'] = np.divide(raw, total, out=np.full(len(raw), .25), where=total.to_numpy() > 0)
    else:
        result['parlay_probability'] = raw
    result['expected_profit_per_dollar'] = result.parlay_probability * result.parlay_decimal_odds - 1
    return result


def parlay_metrics(predictions):
    settled = predictions.loc[predictions[LABEL].notna()]
    metrics = dict(tickets=len(predictions), scored_tickets=len(settled), cards=predictions.event_key.nunique())
    for suffix in ('raw', 'normalized'):
        column = 'parlay_probability_raw' if suffix == 'raw' else 'parlay_probability'
        metrics[f'log_loss_{suffix}'] = float(log_loss(settled[LABEL], settled[column], labels=[0, 1])) if len(settled) else None
        metrics[f'brier_{suffix}'] = float(brier_score_loss(settled[LABEL], settled[column])) if len(settled) else None
    return metrics


def _top_ticket_per_card(predictions, score, rank=1):
    ordered = predictions.sort_values([score, 'ticket_id'], ascending=[False, True], kind='stable')
    return ordered.loc[ordered.groupby('event_key', sort=False).cumcount().eq(rank - 1)]


def unfiltered_selection_accuracy(predictions, *, ranks=(1,)):
    """Both-fighters-win accuracy at each requested prediction rank, without betting filters."""
    if predictions.empty or predictions.ticket_id.duplicated().any():
        raise ValueError('Accuracy requires nonempty, unique prediction tickets')
    if not np.isfinite(predictions[['parlay_probability', 'expected_profit_per_dollar']]).all().all():
        raise ValueError('Missing or invalid selection scores')
    if (not ranks or len(set(ranks)) != len(ranks)
            or any(isinstance(rank, bool) or not isinstance(rank, int) or rank < 1 for rank in ranks)):
        raise ValueError('Ranks must be distinct positive integers')
    results, selections = [], {}
    for strategy, score in [('highest_ev', 'expected_profit_per_dollar'), ('highest_probability', 'parlay_probability')]:
        for rank in ranks:
            chosen = _top_ticket_per_card(predictions, score, rank).sort_values(['date', 'event_key']).copy()
            void = chosen[['leg1_void', 'leg2_void']].any(axis=1)
            scored = chosen.loc[~void, LABEL]
            if not scored.isin([0, 1]).all():
                raise ValueError('Accuracy requires settled outcomes for every non-void selection')
            wins, losses = int(scored.eq(1).sum()), int(scored.eq(0).sum())
            results.append(dict(strategy=strategy, rank=rank, cards=len(chosen), scored_parlays=len(scored),
                                wins=wins, losses=losses, void_parlays=int(void.sum()),
                                accuracy=wins / len(scored) if len(scored) else np.nan))
            selections[strategy if rank == 1 else f'{strategy}_rank_{rank}'] = chosen
    index = ['strategy', 'rank'] if len(ranks) > 1 else 'strategy'
    return pd.DataFrame(results).set_index(index), selections


def attach_fair_open_odds(predictions, fights):
    """Join saved fair opening prices by exact fight identity and selected side."""
    fights = fights.copy()
    fights['date'] = pd.to_datetime(fights.date, errors='raise').dt.normalize()
    fights['_fight_id'] = [json.dumps([str(d.date()), r, b]) for d, r, b in
                           fights[['date', 'fighter_red', 'fighter_blue']].itertuples(index=False, name=None)]
    if fights._fight_id.duplicated().any():
        raise ValueError('Duplicate fights in fair-odds source')
    source = fights.set_index('_fight_id')
    result = predictions.copy()
    for leg in (1, 2):
        ids = result[f'leg{leg}_fight_id']
        choose_red = result[f'leg{leg}_choice_red'].eq(1)
        fair = np.where(choose_red, ids.map(source.dec_fair_open_red), ids.map(source.dec_fair_open_blue))
        real = np.where(choose_red, ids.map(source.dec_open_red), ids.map(source.dec_open_blue))
        if not np.isfinite(fair).all() or not (fair > 1).all():
            raise ValueError(f'Missing or invalid saved fair odds for leg {leg}')
        if not np.allclose(real, result[f'leg{leg}_decimal_odds'], rtol=1e-12, atol=1e-12):
            raise ValueError('Fair-odds source does not match saved ticket market prices')
        result[f'leg{leg}_fair_decimal_odds'] = fair
    result['parlay_fair_decimal_odds'] = result.leg1_fair_decimal_odds * result.leg2_fair_decimal_odds
    return result


def select_validation_bets(predictions, *, initial_bankroll=500., kelly_fraction=None, stake=None, min_ev=None):
    """Choose one ticket per card for each strategy; outcomes never enter ranking.

    Default sizing is half Kelly against each strategy's own current bankroll.
    An explicit stake retains flat-stake comparisons; it cannot be combined with Kelly.
    Probability selection scans descending probability until market EV is positive.
    Cards without a qualifying bet retain their unchanged bankroll in each path.
    """
    if not np.isfinite(initial_bankroll) or initial_bankroll <= 0:
        raise ValueError('Bankroll must be finite and positive')
    if stake is not None and kelly_fraction is not None:
        raise ValueError('Choose fractional Kelly or a flat stake, not both')
    if stake is not None:
        if not np.isfinite(stake) or stake <= 0:
            raise ValueError('Stake must be finite and positive')
    else:
        kelly_fraction = .5 if kelly_fraction is None else kelly_fraction
        if not np.isfinite(kelly_fraction) or not 0 < kelly_fraction <= 1:
            raise ValueError('Kelly fraction must be greater than zero and at most one')
        if ('parlay_fair_decimal_odds' not in predictions
                or not np.isfinite(predictions.parlay_fair_decimal_odds).all()
                or not predictions.parlay_fair_decimal_odds.gt(1).all()):
            raise ValueError('Fractional Kelly requires valid fair parlay odds; market-price fallback is disabled')
    if predictions.ticket_id.duplicated().any():
        raise ValueError('Duplicate prediction tickets')
    if not np.isfinite(predictions[['parlay_probability', 'expected_profit_per_dollar']]).all().all():
        raise ValueError('Missing or invalid prediction scores')
    if (not predictions.parlay_probability.between(0, 1).all()
            or not np.isfinite(predictions.parlay_decimal_odds).all()
            or not predictions.parlay_decimal_odds.gt(1).all()):
        raise ValueError('Probabilities must be between zero and one and decimal odds greater than one')
    if not np.isfinite(predictions.settled_decimal_return).all() or (predictions.settled_decimal_return < 0).any():
        raise ValueError('Bankroll reports require settled fight outcomes')
    cards = predictions[['date', 'event_key', 'event_name']].drop_duplicates().sort_values(['date', 'event_key'])
    candidates = predictions if min_ev is None else predictions.loc[predictions.expected_profit_per_dollar > min_ev]
    bets, paths, summaries = {}, {}, []
    for strategy, score in [('highest_ev', 'expected_profit_per_dollar'), ('highest_probability', 'parlay_probability')]:
        eligible = (candidates.loc[candidates.expected_profit_per_dollar > 0]
                    if strategy == 'highest_probability' else candidates)
        chosen = _top_ticket_per_card(eligible, score)
        selected = {row['event_key']: row for row in chosen.to_dict('records')}
        bankroll, records, events = float(initial_bankroll), [], []
        for card in cards.to_dict('records'):
            before = bankroll
            row = selected.get(card['event_key'])
            fair_odds = row.get('parlay_fair_decimal_odds', np.nan) if row is not None else np.nan
            full_kelly = (max(0., (row['parlay_probability'] * fair_odds - 1.) / (fair_odds - 1.))
                          if row is not None and np.isfinite(fair_odds) else 0.)
            wager = (min(float(stake) if stake is not None else before * kelly_fraction * full_kelly,
                         before) if row is not None else 0.)
            stake_fraction = wager / before if before > 0 else 0.
            profit = wager * (row['settled_decimal_return'] - 1.) if row is not None else 0.
            bankroll += profit
            if row is not None and wager > 0:
                records.append(dict(row, strategy=strategy, stake=wager, profit=profit,
                                    full_kelly_fraction=full_kelly, stake_fraction=stake_fraction,
                                    bankroll_before=before, bankroll=bankroll))
            events.append(dict(card, stake=wager, profit=profit, bankroll_before=before, bankroll=bankroll,
                selected_ticket_id=row['ticket_id'] if row is not None else None,
                full_kelly_fraction=full_kelly, stake_fraction=stake_fraction))
        path = pd.DataFrame(events)
        ticket_bets = pd.DataFrame(records, columns=list(predictions.columns) +
                                   ['strategy', 'stake', 'profit', 'full_kelly_fraction', 'stake_fraction',
                                    'bankroll_before', 'bankroll'])
        bets[strategy], paths[strategy] = ticket_bets, path
        total_staked = float(path.stake.sum())
        wealth = np.r_[initial_bankroll, path.bankroll]
        drawdown = 1 - wealth / np.maximum.accumulate(wealth)
        summaries.append(dict(strategy=strategy, selected_cards=len(selected), bets=len(ticket_bets),
            zero_kelly_cards=int(sum(event['selected_ticket_id'] is not None and event['full_kelly_fraction'] == 0.
                                     for event in events)) if stake is None else 0,
            total_staked=total_staked,
            profit=bankroll - initial_bankroll, final_bankroll=bankroll,
            roi=(bankroll - initial_bankroll) / total_staked if total_staked else np.nan,
            max_drawdown=float(drawdown.max()),
            mean_probability=float(ticket_bets.parlay_probability.mean()),
            mean_predicted_ev=float(ticket_bets.expected_profit_per_dollar.mean())))
    return pd.DataFrame(summaries).set_index('strategy'), bets, paths


def plot_parlay_bankrolls(paths, *, initial_bankroll=500., kelly_fraction=None, selected_bets=None):
    """Return a separate dollar bankroll figure for each selection strategy."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import StrMethodFormatter
    figures = {}
    labels = {'highest_ev': 'Highest EV', 'highest_probability': 'Highest win probability with positive EV'}
    colors = {'highest_ev': 'tab:blue', 'highest_probability': 'tab:orange'}
    for name, path in paths.items():
        fig, ax = plt.subplots(figsize=(12, 5))
        dates = pd.to_datetime(path.date)
        ax.plot([dates.iloc[0] - pd.Timedelta(days=1), *dates],
                [initial_bankroll, *path.bankroll], color=colors[name], label=labels[name])
        sizing = f' | {kelly_fraction:.0%} Kelly' if kelly_fraction is not None else ''
        title = f'Validation opening parlays: {labels[name]}{sizing}'
        if selected_bets is not None:
            wagered = selected_bets[name].loc[selected_bets[name].stake > 0]
            scored = wagered.loc[wagered[LABEL].isin([0, 1]), LABEL]
            wins, count = int(scored.eq(1).sum()), len(scored)
            accuracy = f'{wins / count:.2%}' if count else 'N/A'
            title += f'\nWagered parlay accuracy: {accuracy} ({wins}/{count})'
            voids = int(wagered[LABEL].isna().sum())
            if voids:
                title += f' | Void parlays excluded: {voids}'
        ax.set(title=title, ylabel='Bankroll ($)', xlabel='Event date')
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
        ax.axhline(initial_bankroll, color='gray', linestyle='--', linewidth=1)
        ax.legend()
        fig.tight_layout()
        figures[name] = fig
    return figures


def plot_parlay_kelly_comparison(predictions, *, fractions=(.25, .5, .75, 1.),
                                 initial_bankroll=500., min_ev=None, strategy='highest_ev'):
    """Compare independent fair-odds Kelly bankrolls for either selection strategy."""
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.ticker import StrMethodFormatter
    labels = {'highest_ev': 'Highest EV', 'highest_probability': 'Highest win probability with positive EV'}
    if strategy not in labels:
        raise ValueError('Unknown parlay selection strategy')
    paths, bets, rows = {}, {}, []
    for fraction in fractions:
        summary, selected, bankrolls = select_validation_bets(
            predictions, initial_bankroll=initial_bankroll, kelly_fraction=fraction, min_ev=min_ev)
        paths[fraction], bets[fraction] = bankrolls[strategy], selected[strategy]
        scored = bets[fraction].loc[bets[fraction][LABEL].isin([0, 1]), LABEL]
        rows.append(dict(summary.loc[strategy], kelly_fraction=fraction,
                         wins=int(scored.eq(1).sum()), scored_parlays=len(scored),
                         void_parlays=int(bets[fraction][LABEL].isna().sum()),
                         accuracy=float(scored.mean()) if len(scored) else np.nan))
    comparison = pd.DataFrame(rows).set_index('kelly_fraction')
    fig, ax = plt.subplots(figsize=(12, 5))
    common_accuracy = comparison[['wins', 'scored_parlays', 'void_parlays']].drop_duplicates()
    for fraction, path in paths.items():
        dates = pd.to_datetime(path.date)
        label = f'{fraction:.0%} Kelly | final ${path.bankroll.iloc[-1]:,.2f}'
        if len(common_accuracy) != 1:
            label += f' | accuracy {comparison.loc[fraction, "accuracy"]:.2%}'
        ax.plot([dates.iloc[0] - pd.Timedelta(days=1), *dates],
                [initial_bankroll, *path.bankroll], label=label)
    title = f'Validation opening parlays: {labels[strategy]} | fractional Kelly'
    if len(common_accuracy) == 1:
        row = comparison.iloc[0]
        accuracy = f'{row.accuracy:.2%}' if row.scored_parlays else 'N/A'
        title += f'\nWagered parlay accuracy: {accuracy} ({int(row.wins)}/{int(row.scored_parlays)})'
        if row.void_parlays:
            title += f' | Void parlays excluded: {int(row.void_parlays)}'
    ax.set(title=title, ylabel='Bankroll ($)', xlabel='Event date')
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
    ax.axhline(initial_bankroll, color='gray', linestyle='--', linewidth=1)
    ax.legend()
    fig.tight_layout()
    return fig, comparison, paths, bets


def load_parlay_report(prediction_dir, *, val_start, test_start):
    """Only accept complete, train-only opening parlay runs evaluated on validation."""
    prediction_dir = Path(prediction_dir)
    metadata_path = prediction_dir / 'training_metadata.json'
    predictions_path = prediction_dir / 'predictions.csv'
    if not metadata_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError(f'Run AutoGluon/parlay_train_config.py first. Missing results in {prediction_dir}')
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    if metadata.get('status') != 'complete' or metadata.get('market') != 'open' or metadata.get('evaluation_split') != 'val':
        raise ValueError('Report requires a completed opening parlay validation run')
    if pd.Timestamp(metadata['train_end']) >= pd.Timestamp(val_start):
        raise ValueError('Model history includes validation observations')
    if metadata['val_start'] != str(val_start) or metadata['test_start'] != str(test_start):
        raise ValueError('Saved split dates differ from current report settings')
    frame = pd.read_csv(predictions_path, parse_dates=['date'])
    if frame.empty or not ((frame.date >= pd.Timestamp(val_start)) & (frame.date < pd.Timestamp(test_start))).all():
        raise ValueError('Predictions fall outside configured validation dates')
    if len(frame) != metadata['evaluation_tickets']:
        raise ValueError('Prediction count does not match training metadata')
    if 'parlay_fair_decimal_odds' not in frame:
        source = metadata['inputs']['val']
        path = Path(source['path'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Original validation source changed; cannot attach matching fair odds to this saved run')
        columns = ['date', 'fighter_red', 'fighter_blue', 'dec_open_red', 'dec_open_blue',
                   'dec_fair_open_red', 'dec_fair_open_blue']
        frame = attach_fair_open_odds(frame, pd.read_csv(path, usecols=columns))
    return frame, metadata


def run_parlay_training(config, *, check_only=False, predictor_class=None):
    """Fit a direct binary model with card-preserving bagging, never outer validation labels."""
    start, val_start, test_start = map(pd.Timestamp, (config.TRAIN_START, config.VAL_START_DATE, config.TEST_START_DATE))
    if not start < val_start < test_start:
        raise ValueError('Require train start < validation start < test start')
    if not isinstance(config.NUM_BAG_FOLDS, int) or config.NUM_BAG_FOLDS < 2:
        raise ValueError('NUM_BAG_FOLDS must be at least 2 to preserve whole cards during fitting')
    if config.TIME_LIMIT is not None and config.TIME_LIMIT <= 0:
        raise ValueError('TIME_LIMIT must be positive or None')
    run_name = config.RUN_NAME
    if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
        raise ValueError('RUN_NAME must be one folder name')
    ranking = (Path(config.RANKED_FEATURES_PATH).resolve() if config.RANKED_FEATURES_PATH
               else latest_lasso_ranking(config.LASSO_RESULTS_DIR))
    base = load_stat_features(ranking)
    # Only opening statistical inputs; no closing prices or closing-derived features.
    base = [f for f in base if not any(token in f.lower() for token in ('close1', 'close2', 'dec_close', 'recorded_close'))]
    forbidden = {'winner', 'date', 'method', 'winner_name', 'performance_bonus_winner', 'fight_otn_bonus'}
    if forbidden.intersection(base):
        raise ValueError('Lasso ranking contains outcome/date features')
    splits = Path(config.INPUT_DIR) / 'splits'
    frames, source_paths = {}, {}
    for split in ('train', 'val'):
        path = splits / f'{split}.csv'
        frame = read_split(path, base, strict_features=True, include_void=True)
        lower, upper = (start, val_start) if split == 'train' else (val_start, test_start)
        eligible = ((frame.date > lower) if split == 'train' else (frame.date >= lower)) & (frame.date < upper)
        if not eligible.all():
            raise ValueError(f'{path} contains dates outside configured {split} boundaries')
        frames[split] = build_parlay_rows(frame, base)
        source_paths[split] = dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Void tickets are predicted and settled in the report, but cannot define the binary training target.
    history = frames['train'].loc[frames['train'][LABEL].notna()].copy()
    evaluation = frames['val']
    cards = history[['event_key', 'date']].drop_duplicates().sort_values(['date', 'event_key']).event_key.to_numpy()
    if len(cards) < config.NUM_BAG_FOLDS:
        raise ValueError('Fewer training cards than requested bagging folds')
    folds = {card: fold for fold, chunk in enumerate(np.array_split(cards, config.NUM_BAG_FOLDS)) for card in chunk}
    history[GROUP] = history.event_key.map(folds).astype(int)
    history[LABEL] = history[LABEL].astype(int)
    features = parlay_feature_names(base)
    model_root = Path(config.MODEL_OUTPUT_DIR) / run_name
    prediction_root = Path(config.PREDICTION_OUTPUT_DIR) / run_name / 'val'
    metadata = dict(status='prepared', market='open', legs=2, evaluation_split='val',
        run_name=run_name, val_start=str(config.VAL_START_DATE), test_start=str(config.TEST_START_DATE),
        train_start=str(history.date.min()), train_end=str(history.date.max()),
        evaluation_start=str(evaluation.date.min()), evaluation_end=str(evaluation.date.max()),
        train_tickets=len(history), train_cards=len(cards), evaluation_tickets=len(evaluation),
        evaluation_cards=evaluation.event_key.nunique(), base_features=base, model_features=features,
        lasso_source=dict(path=str(ranking), sha256=hashlib.sha256(ranking.read_bytes()).hexdigest(), filter='vanish_index > 0'),
        inputs=source_paths, model_output=str(model_root.resolve()), prediction_output=str(prediction_root.resolve()),
        num_bag_folds=config.NUM_BAG_FOLDS, validation_strategy='whole-card grouped bagging within training dates',
        fold_audit=history.groupby(GROUP).agg(cards=('event_key', 'nunique'), tickets=('event_key', 'size'),
                                            start=('date', 'min'), end=('date', 'max')).reset_index().to_dict('records'),
        normalize_pair_probabilities=config.NORMALIZE_PAIR_PROBABILITIES,
        odds_assumption='product of recorded opening decimal prices; no boosts or parlay discounts',
        void_policy='exclude void tickets from binary fitting/scoring; remove void legs for return settlement',
        excluded_invalid_price_fights={split: rows.attrs.get('excluded_invalid_price_fights', 0) for split, rows in frames.items()},
        quality=config.QUALITY, time_limit=config.TIME_LIMIT, num_gpus=config.NUM_GPUS, hyperparameters=config.HYPERPARAMETERS)
    print(f'[parlay] Lasso={ranking} | base features={len(base)} | model inputs={len(features)}', flush=True)
    print(f'[parlay] train={len(history):,} tickets / {len(cards)} cards | validation={len(evaluation):,} tickets / {metadata["evaluation_cards"]} cards', flush=True)
    print(f'[parlay] training ends {history.date.max().date()} | validation {val_start.date()} to {test_start.date()} (exclusive)', flush=True)
    print(f'[parlay] models={model_root}\n[parlay] predictions={prediction_root}', flush=True)
    if check_only:
        print('[parlay] Input check passed. No training or files written.', flush=True)
        return metadata
    if predictor_class is None:
        from autogluon.tabular import TabularPredictor
        predictor_class = TabularPredictor
        if config.NUM_GPUS:
            from .check_gpu import check_gpu
            metadata['gpu_check'] = check_gpu(config.EXPECTED_GPU, config.NUM_GPUS)
    remove_previous_run(model_root, config.MODEL_OUTPUT_DIR)
    model_root.mkdir(parents=True)
    prediction_root.mkdir(parents=True, exist_ok=True)
    metadata['status'] = 'training'
    for root in (model_root, prediction_root):
        write_json(root / 'training_metadata.json', metadata)
    predictor = predictor_class(label=LABEL, problem_type='binary', positive_class=1,
        eval_metric='log_loss', path=str(model_root / 'predictor'), groups=GROUP).fit(
            train_data=history[features + [LABEL, GROUP]],
            presets=config.QUALITY, time_limit=config.TIME_LIMIT, num_gpus=config.NUM_GPUS,
            num_bag_folds=config.NUM_BAG_FOLDS, num_bag_sets=1,
            auto_stack=False, dynamic_stacking=False, num_stack_levels=0,
            refit_full=False, set_best_to_refit_full=False, save_bag_folds=True,
            hyperparameters=config.HYPERPARAMETERS)
    model = predictor.model_best
    predictions = predict_parlays(predictor, evaluation, features, model=model,
                                  normalize=config.NORMALIZE_PAIR_PROBABILITIES)
    metrics = parlay_metrics(predictions)
    predictions.to_csv(prediction_root / 'predictions.csv', index=False)
    predictor.leaderboard(silent=True).to_csv(model_root / 'leaderboard.csv', index=False)
    write_json(model_root / 'metrics.json', metrics)
    metadata.update(status='complete', evaluation_model=model, metrics=metrics)
    for root in (model_root, prediction_root):
        write_json(root / 'training_metadata.json', metadata)
    print(f'[parlay] Complete. Validation predictions: {prediction_root / "predictions.csv"}', flush=True)
    return metadata
