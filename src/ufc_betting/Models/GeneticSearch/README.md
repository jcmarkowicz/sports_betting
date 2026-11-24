# Chronological genetic feature search

This standalone workflow selects optional feature combinations and normalized
L1 regularization using **negative pooled out-of-sample log loss only**. No edge,
profit, calibration, feature-count, or stability penalty enters fitness. Existing
production models, policies, and prediction exports are not modified.

## Time loops

1. For each half-open outer calendar period `[start, end)`, take history strictly
   before `start`.
2. Set the first inner validation start explicitly with
   `INNER_VALIDATION_START_DATE`. Its exclusive end is the first outer start.
   As the outer cutoff moves forward, shift the inner start by the same calendar
   displacement. Divide this window into `INNER_FOLD_MONTHS`-month blocks. Every
   block trains on all preceding eligible history, including history before the
   inner validation window. Include a partial final block; skip empty calendar
   blocks. Require at least `min_train_events` distinct training dates and both
   outcome classes before the configured start; otherwise fail without moving it.
   There is no duration setting or automatic warm-up-based validation start.
3. Evaluate every genetic candidate on exactly those folds. Fit preprocessing
   separately on each fold's training rows. Pool held-out predictions, weighting
   each fight equally, rather than averaging fold losses equally.
4. Select the best candidate encountered; refit on all history before the outer
   cutoff, freeze, and predict the outer period. Earlier completed outer periods
   can enter later searches as history.

Candidates always contain the mandatory market feature(s). Optional features
are selected jointly using tournament selection, uniform crossover, bit-flip
mutation, log-scale penalty mutation, and elitism. Initial references include
all optional features and mandatory-only. Mandatory-only logistic regression is
not the same as copying market probabilities; the latter is reported separately.
Candidate evaluations are cached within each search. Bounded retries and random
immigrants prevent duplicate-generation loops; a finite exhausted space can
produce a population smaller than requested.

The default population is 50. Stop after 100 generations or 15 generations without
an accumulated improvement of at least 0.0001 over the last patience reference.
The exact best candidate is preserved even when its improvement is below that
threshold. Ties preserve deterministic population order. No outer outcome affects
stopping. These are computational defaults, not statistical significance tests.

The penalty gene is lambda in average-loss units. Each Statsmodels Logit fit uses
`alpha = lambda * training_row_count`. The existing fitter also penalizes the
intercept. Predictions use the penalized coefficients directly, with no subsequent
unpenalized inference refit. Nonconvergent candidates fail explicitly in the cache;
if every candidate fails, the search stops with an error.

## Python example

```python
import pandas as pd
from ufc_betting.config import config
from ufc_betting.Models.GeneticSearch import (
    SearchConfig, calendar_periods, run_workflow,
)

data = pd.concat([
    pd.read_csv('Data/train_val_test/splits/train.csv'),
    pd.read_csv('Data/train_val_test/splits/val.csv'),
], ignore_index=True)
data['proba_fair_close1_red'] = 1 / data['dec_fair_close1_red']
# Supply a single historical dataset containing both training and outer periods.
# If concatenating splits, verify fight identities and remove duplicate source rows.
mandatory = ['proba_fair_close1_diff']
optional = [f for f in config.open_close1_feats if f not in mandatory]

predictions = run_workflow(
    data,
    optional_features=optional,
    mandatory_features=mandatory,
    # The current CSV has no fights in the final Feb 11-21 calendar block.
    outer_periods=calendar_periods('2024-05-11', '2026-02-11', months=3),
    output_dir='Data/search_results/genetic_close1_run_001',
    cfg=SearchConfig(inner_validation_start_date='2022-05-11', inner_months=3),
    categorical_cols=['elo_pred'],
    market_probability_col='proba_fair_close1_red',
    offered_odds_cols=('dec_close1_red', 'dec_close1_blue'),
)
```

These are the project's original validation boundaries. The separate test split
is not loaded. Existing inspected validation data supports retrospective development,
not a claim of untouched confirmation.

## Run settings

Edit the settings at the top of `__main__.py`: training/validation input paths, output path, dates,
mandatory and optional features, diagnostic columns, and every `SearchConfig`
setting. There are no parser arguments or JSON configuration files to supply.
`OPTIONAL_FEATURES` loads the first 150 rows (file order) of
`Data/feature_selection/ranked_features.csv`, then excludes names beginning with
`proba_fair` and any mandatory names. It does not backfill excluded entries from
later ranks. The current file yields 149 optional features. The current mandatory
feature is `proba_fair_open_diff`; it remains available to every candidate.

The reduced split CSVs lack 127 of these feature columns. Main joins only missing
columns from the editable `FULL_FEATURES_PATH` (currently
`entire_odds_stats_2026-10-11.csv`) by date and fighter identities, preserving all
existing split values and rows. Missing matches or duplicate keys cause an error.
The four binary ranked indicators `math_red_1`, `math_blue_1`, `womens_fight_1`,
and `elo_pred_1` are derived from their binary source columns, preserving NaNs.
Source rows on or after the test boundary are excluded before joining. The saved
ranking is a fixed user-supplied candidate pool, not recomputed within folds;
interpret historical evaluation in light of how that ranking was originally made.

The entry point loads `train.csv` and `val.csv`, verifies their original split
boundaries, and rejects duplicate fight identities. `START_DATE=VAL_START_DATE`
(2024-05-11) and `END_DATE=TEST_START_DATE` (2026-02-21, exclusive). These boundaries
come from project config. With `OUTER_MONTHS=3`, the first outer block ends on
2024-08-11. Its search and final fit see only the original training history. The
next search and fit can use completed validation fights before 2024-08-11. This
continues through the validation range, including a shorter last block. No current
or future outer-block outcomes enter its search or fit. Test-period rows are rejected.
The entry point logs and omits outer calendar blocks with no eligible fights. In
the current files, the final February 11–21, 2026 block is empty: validation fights
end on February 7. Thus seven populated outer blocks cover the validation fights.

Set the initial boundary directly in main:

```python
INNER_VALIDATION_START_DATE = '2022-05-11'  # Editable example, not a tuned choice
INNER_FOLD_MONTHS = 3
```

The first inner window is [2022-05-11, 2024-05-11), the second is
[2022-08-11, 2024-08-11), and the third is [2022-11-11, 2024-11-11).
These contain eight three-month folds each. Training history grows; validation
boundaries both move forward. Fitness still gives every validation fight equal
weight; no training-count weighting was added. `min_train_events=30` is only a
minimum-history check, not the setting that chooses the validation start.

The Python API uses `SearchConfig.inner_validation_start_date` and `inner_months`.
`run_workflow` anchors the shift to the first outer start unless you pass
`outer_anchor_date`; main explicitly passes `START_DATE` so skipping an empty
outer block does not reset the schedule. Calendar displacement uses years/months/
days with end-of-month clipping, so calendar durations need not have equal day
counts. The shifted boundaries are saved in run_config, winner, and fold reports.

From the project root:

```powershell
$env:PYTHONPATH = 'src'
& .delayed-venv/Scripts/python.exe -m ufc_betting.Models.GeneticSearch
```

Output must be a new directory. Diagnostic columns default to `None` (disabled).
To enable market comparison, supply a red-side fair-probability column present in
the input CSV, or derive it from fair decimal odds in `main()` before calling
`run_workflow`, as illustrated in the Python example above.

## Input and artifacts

### Reviewing a run

Open `inference_open_results.ipynb` to generate validation and test opening reports
through the shared `run_results` helper. It uses the first genetic winner's input
features and exact saved alpha. Validation uses the verified saved training cohort
and an unpenalized refit of its L1-surviving columns. Test refits preprocessing and
L1 selection on train + validation at the same numeric alpha, then refits surviving
columns without a penalty. Test outcomes never enter fitting. This inference
refit differs from the penalized model evaluated by the genetic search.
The notebook rejects later winners that have seen validation outcomes and uses
`Data/kelly_params/inference/open_models/open.json` for both splits, including
singles and parlays with no decay. Each split starts at $500. Edit paths and bankroll
in the setup cell. `inference_reports.py` handles prediction preparation; isolated
CSVs, provenance, and plots are saved under `Data/backtest_results/genetic_search/`.
Rerunning replaces that experiment's outputs, without changing production models.

Open `run_metrics.ipynb` in this folder. Edit `ODDS_TYPE`, `RUN_NAME`, or `RUN_DIR`
in its first code cell, then Run All using a Python notebook kernel with the
project dependencies, matplotlib, and IPython. It reads artifacts without fitting
models or changing files. It displays outer log loss/Brier/accuracy, market
comparisons when available, calibration and edge reliability, feature inclusion
and survival, selection timelines, convergence, fold audits, and exported betting
results. Missing runs and partial runs are explicitly labeled. Market diagnostics
can be derived from saved fair odds even when disabled during the search; betting
reports require the optional exports. No completed run is bundled in the notebook.

Supply raw, unscaled, point-in-time features with `date` and binary `winner`
(1=red, 0=blue). Draws, no-contests, and missing outcomes are excluded. Eligibility
is complete-case across the entire candidate feature universe and any requested
diagnostic columns, so every candidate receives the same fights. Numeric infinities
are rejected. This deliberately sacrifices coverage rather than rewarding a
candidate for dropping difficult rows. No imputation or feature generation is
performed. Supply each fight once and ensure no feature contains future information.
Encoded categorical features should be named via `categorical_cols`; categories
and scaling are learned within each training fold.

Output must be a new directory, preventing accidental overwrite. Every completed
outer period saves its model/preprocessor bundle, coefficients, winner, candidate
scores and failures, generation history, fold boundaries/counts, and predictions.
Only load pickle bundles from trusted sources. Partial artifacts remain if a later
period fails; `completion.json` exists only after the entire run succeeds. The
initial run_config records settings and cohort counts; completion.json is the
authoritative completion marker.

Final diagnostics:

- `metrics.csv`: per-period and pooled log loss, plus raw market comparison when
  its red-side probability column is supplied.
- `feature_stability.csv`: winner inclusion and coefficient survival across outer
  searches. These overlapping histories are not independent replications. For
  categorical features, positive and negative dummy coefficients can coexist.
- `selected_combinations.csv`: complete winning combinations by period.
- `edge_reliability.csv`: descriptive edge bands for all positive-disagreement
  sides, not exclusively placed bets. Counts and event counts accompany residuals;
  these estimates have no confidence intervals and are not selection criteria.
- With offered odds, `fixed_policy_bets.csv` and `fixed_policy_events.csv`: select
  the side with higher offered-price expected value, use quarter Kelly with positive
  EV only, cap each bet at 1% of bankroll, proportionally cap each event date at 5%,
  and settle together. No parlays. Include eligible no-bet events, wealth multiples,
  log growth, and drawdowns. These are predefined diagnostic assumptions, not
  optimized or production betting instructions. Same-date cards share the cap.

Separate full runs with different seeds examine search randomness. Changing
historical samples examines data sensitivity; inclusion within one genetic
population is not a valid independent stability estimate.
