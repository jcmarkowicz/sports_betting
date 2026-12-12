"""Compact frozen prediction CSVs without changing values or within-event order."""
import csv
from pathlib import Path

from .registry import digest

SCHEMA_VERSION = 'frontend_predictions_v1'
PREDICTION_COLUMNS = {
    'date', 'fighter_red', 'fighter_blue', 'winner', 'winner_name',
    'pred_winner', 'proba_red', 'proba_blue', 'prob_winner', 'correct_pred',
    'risk_red_proba', 'risk_proba_red', 'risk_proba_blue',
    'prediction_se', 'proba_se', 'se',
    'choice_proba', 'choice_fighter_bool', 'risk_choice_proba',
    'probability_model', 'model_type', 'model_market', 'fit_mode', 'odds_type',
    'prediction_source', 'refit_start', 'window_start', 'model_alpha',
    'alpha_effective_date', 'model_training_cutoff', 'alpha_source',
    'bet_probability_source', 'event_name', 'event_type', 'bout_position',
    'event_id', 'fight_id', 'fight_url', 'title_fight', 'weight_class',
}
PREDICTION_COLUMNS.update(
    f'{prefix}{market}_{side}'
    for market in ('open', 'close1', 'close2')
    for side in ('red', 'blue')
    for prefix in ('', 'dec_', 'dec_fair_', 'proba_fair_')
)
REQUIRED_COLUMNS = {'date', 'fighter_red', 'fighter_blue', 'winner', 'proba_red'}


def copy_predictions(source, target, records):
    """Project columns as CSV text, retaining exact numbers, missing cells and order.

    Original full-feature files remain untouched. Record both hashes because the
    portable export deliberately differs from its source. Do not invent defaults,
    normalize probabilities, sort, filter fights, or recalculate predictions.
    """
    source, target = Path(source), Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    try:
        with source.open(encoding='utf-8-sig', newline='') as input_file, \
                temporary.open('w', encoding='utf-8', newline='') as output_file:
            reader = csv.reader(input_file)
            header = next(reader)
            if len(header) != len(set(header)):
                raise ValueError(f'Duplicate prediction columns: {source}')
            missing = REQUIRED_COLUMNS - set(header)
            if missing:
                raise ValueError(f'Missing required prediction columns: {sorted(missing)}')
            if not {'prediction_se', 'proba_se', 'se'} & set(header):
                raise ValueError(f'Prediction export requires saved uncertainty: {source}')
            positions = [i for i, name in enumerate(header)
                         if name in PREDICTION_COLUMNS or name.startswith('best_')]
            columns = [header[i] for i in positions]
            writer = csv.writer(output_file, lineterminator='\n')
            writer.writerow(columns)
            rows = 0
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f'Invalid prediction row {rows + 2}: {source}')
                writer.writerow([row[i] for i in positions])
                rows += 1
        checksum = digest(temporary)
        if target.exists() and digest(target) == checksum:
            temporary.unlink()
        else:
            temporary.replace(target)
        records.append(dict(source=str(source), path=target.as_posix(), sha256=checksum,
            source_sha256=digest(source), format=SCHEMA_VERSION, columns=columns,
            rows=rows, source_columns=len(header), source_bytes=source.stat().st_size,
            exported_bytes=target.stat().st_size))
    finally:
        if temporary.exists():
            temporary.unlink()
