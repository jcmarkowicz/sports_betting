"""Normalize whole-bout and first-round counts without inventing missing rounds."""
import re
import numpy as np
import pandas as pd


ROUND_RAW_FIELDS = ('kd', 'sig_str', 'total_strikes', 'td', 'sub_att', 'rev',
                    'ctrl', 'head', 'body', 'leg', 'distance', 'clinch', 'ground')
ROUND_RAW_COLUMNS = tuple(f'{name}_rd1_{color}' for name in ROUND_RAW_FIELDS
                          for color in ('red', 'blue'))


def count(value, attempted=False):
    if pd.isna(value) or str(value).strip() in ('', '--', '---'):
        return np.nan
    parts = re.fullmatch(r'\s*(\d+)\s+of\s+(\d+)\s*', str(value))
    if parts:
        return float(parts.group(2 if attempted else 1))
    return float(value) if not attempted else np.nan


def minutes(value):
    if pd.isna(value) or str(value).strip() in ('', '--', '---'):
        return np.nan
    mm, ss = str(value).split(':')
    return float(mm) + float(ss) / 60


def add_detailed_stats(frame):
    frame = frame.copy()
    added = {}
    rounds = pd.to_numeric(frame['round'], errors='coerce')
    added['fight_minutes_rd1'] = frame.fight_minutes.clip(upper=5)
    for color in ('red', 'blue'):
        for suffix in ('', '_rd1'):
            for raw in ROUND_RAW_FIELDS:
                column = f'{raw}{suffix}_{color}'
                source = frame[column] if column in frame else pd.Series(np.nan, index=frame.index)
                # For a bout ending in round one, totals ARE round-one stats.
                # Never do this for rounds two and later.
                if suffix and f'{raw}_{color}' in frame:
                    source = source.where(source.notna(), frame[f'{raw}_{color}'].where(rounds == 1))
                if raw in ('sig_str', 'td', 'total_strikes', 'head', 'body', 'leg', 'distance', 'clinch', 'ground'):
                    for kind, attempted in (('landed', False), ('attempted', True)):
                        added[f'{raw}_{kind}{suffix}_{color}'] = source.map(lambda v: count(v, attempted))
                    if raw in ('head', 'body', 'leg', 'distance', 'clinch', 'ground'):
                        added[f'{raw}_str{suffix}_{color}'] = source.map(count)
                elif raw == 'ctrl':
                    added[f'control{suffix}_{color}'] = source.map(minutes)
                else:
                    name = 'reverse' if raw == 'rev' else raw
                    added[f'{name}{suffix}_{color}'] = source.map(count)
        method = frame['method'].fillna('').str.upper()
        valid = frame['winner'].notna() & ~frame['winner'].isin(['NC', 'DRAW'])
        won = frame['winner'].eq(frame['fighter_' + color]) & rounds.eq(1)
        for name, event in (('win', won), ('ko', won & method.str.contains('KO')),
                            ('sub', won & method.str.contains('SUB'))):
            added[f'{name}_rd1_{color}'] = event.astype(float).where(valid)
    for color, other in (('red', 'blue'), ('blue', 'red')):
        added[f'sig_str_absorbed_rd1_{color}'] = added[f'sig_str_landed_rd1_{other}']
        added[f'td_defended_rd1_{color}'] = added[f'td_attempted_rd1_{other}'] - added[f'td_landed_rd1_{other}']
    additions = pd.DataFrame(added, index=frame.index)
    return pd.concat([frame.drop(columns=frame.columns.intersection(additions.columns)), additions], axis=1)
