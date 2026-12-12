# Calendar-decayed Bayesian MMA features

The active `apply_rolling_stats` pipeline now uses `calendar_features.py`.
All fighter and population histories use completed **earlier event dates**.
Results from the same date are buffered together; upcoming rows never update
history. The existing adjusted-significant-strike/control/takedown column names
remain available, but their definitions changed and require model retraining.

## Parameters and formulas

`BuildFeatures/rate_config.py` defines configurable starting values. The default
half-life is two years, not an optimized estimate. To change it, pass a
`RateConfig` into `FeatureEngineering(feature_config=...)` or use the rebuild
command's `--half-life-years` option.

For a previous fight, `w = 2 ** (-days_elapsed / (365.25 * half_life_years))`.
Rates use `(sum(w * count) + prior_rate * tau) / (sum(w * exposure) + tau)`.
Priors pool counts and exposure from strictly earlier dates, with weight-class
priors and a global fallback. They never use a fixed future calibration window.
Without any usable prior or history the feature is missing, not zero.

Exposure is minutes for count rates, attempts for accuracy, significant strikes
for style shares, and control minutes for grappling productivity. Control itself
is a bounded fraction of elapsed minutes. Zero attempts supply no evidence for
accuracy; zero exposure does not invent a productivity estimate. Career totals
remain raw cumulative counts. `history_exposure_minutes_*` and
`rd1_history_exposure_minutes_*` expose effective decayed minutes.

Opponent-adjusted performance compares a single-bout observation with what the
opponent's previous opponents achieved. Means use calendar weights; shrinkage
uses Kish effective sample size. Median absolute deviation, population shrinkage,
a scale floor and clipping to [-7, 7] limit extreme scores. Fighter adjusted
histories are calendar-averaged. Defense percentages retain this project's
`1 - opponent accuracy` convention (higher is better).

## Feature families

- Existing rates now use calendar-weighted Bayesian smoothing.
- Adjusted performance extends to all modeled rates, target/range accuracy and
  defense, first-round rates, style shares, pressure and grappling productivity.
- Productivity: ground strikes/control minute, submissions/control minute,
  takedowns/control minute, ground strikes/takedown, takedown attempts/strike
  attempts, reversals/opponent control minute, submissions/combined control minute.
- Style: distance, clinch, ground, head, body, leg, and body-plus-leg strike shares.
- First round: significant and total strikes; target/range counts; takedowns,
  control, knockdowns, submissions and reversals; accuracy/defense; first-round
  win/KO/submission frequencies; and first-round share of significant strikes.
- Numeric fighter features include red/blue values and red-minus-blue differences.

First-round counts require round-level data. Totals are valid replacements only
when the bout ended in round one. Other missing rounds stay missing. The standard
five-minute-round duration assumption matches the existing pipeline; early UFC
nonstandard-duration bouts should not be used as modern-duration comparisons.

## Build current datasets

The normal dataset pipeline calls `apply_rolling_stats`, which calls
`build_calendar_features`. Calendar/Bayesian, opponent-adjusted, productivity,
style and first-round features are part of the current feature definitions for
historical and upcoming rows. First-round values require the underlying round
observations; missing observations remain missing.

For a local feature-only refresh from existing scraped history:

```powershell
$env:GET_ALL_STATS = "false"
$env:GET_ALL_ODDS = "false"
$env:GET_NEXT_FIGHT_STATS_ODDS = "false"
$env:GENERATE_HISTORICAL_FEATS = "true"
$env:GENERATE_MODEL_DF = "false"
python -m ufc_betting.DataPipeline.dataset_workers.build_datasets_github
```

The active historical dataset is saved under
`Data/train_val_test/all_feats/entire_odds_stats_<date>.csv`.
`TrainTestBuilder` saves the canonical opening and market-specific train,
validation and test CSVs under `Data/train_val_test/splits`.

The GitHub workflow separately enables its normal upcoming-data steps. Upcoming
feature construction uses the same calendar calculations with earlier historical
observations; it does not read a staged feature-regeneration dataset.

## Train and select features

Lasso reads `settings.split_feats_dir` (`train_val_test/splits`) and its candidate
list from `src/ufc_betting/Models/FeatureSelection/nbs/feats_to_test.json`.
AutoGluon and Logit configurations also use the canonical train/validation/test
dataset paths. Fit missing-value handling and scaling using training rows only.
Models and saved predictions retain their original feature definitions until
explicitly retrained.

## Legacy experiment files

`Data/feature_regeneration/calendar_v1` and the dated feature-regeneration
backups are historical experiment exports. Active pipeline/model consumers no
longer depend on them. They are ignored by Git and may be deleted locally if you
do not need to reproduce those old experiments. The calendar feature calculation
code lives in `BuildFeatures/calendar_features.py`; deleting the legacy exported
data does not remove that code or the canonical current datasets.
