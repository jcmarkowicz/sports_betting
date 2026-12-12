
from pathlib import Path
import sys
import json

if __package__ in (None, ''):
    project_root = next(parent for parent in Path(__file__).resolve().parents
                        if (parent / 'pyproject.toml').is_file())
    sys.path.insert(0, str(project_root / 'src'))

import pandas as pd
from pathlib import Path

from ufc_betting.config import settings
from ufc_betting.BettingStrategy.paths.ordered_sampling import generate_ordered_paths

def generate_path_run(
    validation_path, output_path, *, n_paths=100, sample_prices=False,
    days_out=(7, 6, 5), seed=42, sample_fights=True,
    strict_numbered_months=True,
    start_date=None, stop_date=None,
):
    """Save shared fights and optional intermediate prices, without model inference."""
    fights = pd.read_csv(validation_path)
    fights["date"] = pd.to_datetime(fights["date"]).dt.normalize()
    if start_date is not None or stop_date is not None:
        if start_date is None or stop_date is None or pd.Timestamp(start_date) >= pd.Timestamp(stop_date):
            raise ValueError('Supply start_date < stop_date (exclusive)')
        fights = fights.loc[fights.date.ge(pd.Timestamp(start_date)) &
                            fights.date.lt(pd.Timestamp(stop_date))].copy()
    if fights.empty:
        raise ValueError('No source fights in the requested date window')
    print(f"Source: {len(fights):,} fights across {fights.date.nunique()} events")
    generation_options = {}
    if sample_prices:
        generation_options = dict(
            days_out=days_out,
            density_models={day: {
                stage: settings.saved_models_dir / f"conditional_price_density_{stage}_{day}_days.joblib"
                for stage in ("close1", "close2")
            } for day in days_out},
        )
    paths = generate_ordered_paths(
        fights, n_paths=n_paths, output_path=Path(output_path),
        odds_type=None, sample_prices=sample_prices,
        random_state=seed, progress_every=10, storage="compact",
        sample_fights=sample_fights, strict_numbered_months=strict_numbered_months,
        **generation_options,
    )
    if start_date is not None:
        paths.metadata['split_window'] = {
            'start_date': str(pd.Timestamp(start_date).date()),
            'stop_date': str(pd.Timestamp(stop_date).date()),
            'stop_date_exclusive': True,
        }
        (Path(output_path) / 'metadata.json').write_text(json.dumps(paths.metadata, indent=2))
    print(f"Saved {len(paths)} paths to {output_path}")
    return paths

if __name__ == "__main__":
    from ufc_betting.config import VAL_START_DATE, TEST_START_DATE
    # Edit these arguments, then run this file in your editor.
    # Use a NEW output directory for each saved run.
    # paths = generate_path_run(
    #     validation_path=settings.split_feats_dir / "val.csv",
    #     output_path=settings.data_dir / "bootstrapped_paths" / "sampled_events_prices_765_2024-05-11_to_2026-02-07",
    #     n_paths=10000,
    #     sample_fights=True,             # True: resample fights. False: shuffle intact cards.
    #     sample_prices=True,            # True: sample prices. False: keep recorded prices.
    #     days_out=(7, 6, 5),              # Used only when sample_prices=True.
    #     strict_numbered_months=False,   # False: allow extra numbered cards in some months.                                # True: require exactly one numbered card per month.
    #     seed=42,
    # )
    # paths.close()  # Release the saved arrays' file handles after generation.


    source_dates = pd.to_datetime(pd.read_csv(settings.split_feats_dir / 'val.csv', usecols=['date']).date)
    source_dates = source_dates[source_dates.ge(pd.Timestamp(VAL_START_DATE)) & source_dates.lt(pd.Timestamp(TEST_START_DATE))]
    first_date, last_date = source_dates.min().date(), source_dates.max().date()
    paths = generate_path_run(
        validation_path=settings.split_feats_dir / "val.csv",
        output_path=(
            settings.data_dir
            / "bootstrapped_paths"
            / f"sampled_fights_recorded_prices_{first_date}_to_{last_date}"
        ),
        n_paths=3000,
        sample_fights=True,
        sample_prices=False,
        strict_numbered_months=False,
        seed=42,
        start_date=VAL_START_DATE,
        stop_date=TEST_START_DATE,
    )
    paths.close()
