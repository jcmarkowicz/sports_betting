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

## Backfill and rebuild

From the project root, using a Python environment with the project dependencies:

```powershell
$env:PYTHONPATH = 'src'
python -m ufc_betting.DataPipeline.dataset_workers.backfill_first_round --download --fetch-missing --browser --apply
python -m ufc_betting.DataPipeline.dataset_workers.rebuild_calendar_features
```

The backfill matches both fighters and the event date from mma-ai's public CSV,
then uses saved UFCStats URLs for missing multi-round bouts. It preserves local
observations and backs up raw files before applying updates. `--competitions`
accepts an already-downloaded CSV. Browser mode renders JavaScript normally.
Failures are recorded in `round_backfill.json`; unavailable control statistics
remain missing. Newly scraped fights include round-one columns automatically.

The rebuild writes `Data/feature_regeneration/calendar_v1/`: upgraded features,
nine cohort-preserving market splits, candidate JSON lists, and a manifest.
Only affected statistical features are replaced in staged splits. Their labels,
quotes, cohort order and existing rating features remain intact. Existing active
datasets and saved models are not overwritten. The model candidates combine the
existing top-150 ranking with new feature differences, without looking at held-out
labels. Re-run feature selection inside chronological training folds to reassess
the ranking; these are candidates, not claims of improved accuracy.

## Train with the regenerated features

The AutoGluon script's `run_config` now sets `input_dir` to
`Data/feature_regeneration/calendar_v1`. Leave `features_json=None` to use the
generated list for the selected market. This mode requires all inputs in the
staged splits and never joins missing columns from the old full-feature CSV.
Models go under `Data/saved_models/autogluon/calendar_bayes_v1/`.

For logistic regression, load the staged split CSVs and select desired columns
from the generated candidate lists. Fit any imputation/scaling on training data
only; missing historical stats should not silently change evaluation cohorts.
Existing trained models and cached predictions predate these definitions. No
predictive improvement is established until retraining and chronological testing.
