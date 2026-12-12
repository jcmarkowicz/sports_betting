"""Load and validate saved fight paths."""
from pathlib import Path
import numpy as np
import pandas as pd

def load_sampled_paths(value, *, n_paths=None, random_state=None):
    """Accept a list of DataFrames or a trusted pandas pickle containing it.

    Each frame is one path. Dates and sampled_event_id must identify the same
    cards one-to-one. Donor repetitions across cards/paths are allowed.
    n_paths selects whole paths uniformly without replacement before copying
    and validating them. None retains every path in its original order.
    """
    from ufc_betting.BettingStrategy.paths.compact_paths import CompactPaths
    if isinstance(value, (str, Path)) and Path(value).is_dir():
        value = CompactPaths(value)
    if isinstance(value, (str, Path)):
        value = pd.read_pickle(value)  # Only load files from a trusted source.
    if not isinstance(value, (list, tuple, CompactPaths)) or not len(value):
        raise ValueError('sampled_paths must be a nonempty list of DataFrames or its pickle path')
    if n_paths is not None:
        if (isinstance(n_paths, (bool, np.bool_)) or not isinstance(n_paths, (int, np.integer))
                or not 1 <= n_paths <= len(value)):
            raise ValueError(f'n_paths must be an integer between 1 and {len(value)}')
        indices = np.random.default_rng(random_state).choice(len(value), size=n_paths, replace=False)
        value = [value[i] for i in indices]
    paths = []
    for number, frame in enumerate(value):
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError(f'Sampled path {number} must be a nonempty DataFrame')
        if not {'date', 'sampled_event_id'} <= set(frame):
            raise ValueError('Sampled paths require date and sampled_event_id columns')
        frame = frame.copy().reset_index(drop=True)
        frame['date'] = pd.to_datetime(frame.date, errors='raise').dt.normalize()
        if frame[['date', 'sampled_event_id']].isna().any().any():
            raise ValueError('Sampled path card identifiers must not be missing')
        cards = frame[['date', 'sampled_event_id']].drop_duplicates()
        if cards.date.duplicated().any() or cards.sampled_event_id.duplicated().any():
            raise ValueError('Each sampled_event_id must map to exactly one distinct date within a path')
        order = ['date'] + (['bout_position'] if 'bout_position' in frame else [])
        paths.append(frame.sort_values(order, kind='stable').reset_index(drop=True))
    return paths


