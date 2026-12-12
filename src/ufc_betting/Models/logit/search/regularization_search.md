## Automatic LR training after search

Running `regularization_search.py` now calls `run_search_and_train`: it completes
all six train/trainval market searches, then runs
`src/ufc_betting/Models/LogisticRegression/train_lr_models.py --regularization-dir <search output>`
using the same Python environment. The training script loads the newly saved
alphas, retrains the LR models, and refreshes prediction files, metrics, plots,
and the model manifest using its existing default data/output paths.

Training starts only when all searches finish successfully. A training failure
propagates as an error; successful search artifacts remain saved. To run only
the searches from Python, call `run_split_market_searches` directly.

## Select the search metric

Set the `metric` parameter in the call at the bottom of
`regularization_search.py`:

```python
metric="ece",            # Minimize the time-weighted fold calibration error.
fold_half_life_days=730, # None uses equal fold weights.
```

Choose `metric="brier"` to minimize Brier loss or `metric="accuracy"` to maximize
accuracy instead. Only these three choices are accepted. There is no combined objective or accuracy
weight. All search APIs accept `metric`; their default remains `"brier"` for
existing callers, while the runnable script explicitly selects `"ece"`.

Accuracy is the fraction of correctly predicted fights, using `proba_red >= 0.5`
as a red-win prediction. Each fight counts equally within a fold. The same
calendar-time fold weighting applies to all three metrics. Fitting, preprocessing,
and holdout separation are unchanged.

`cv_objective` is the selected metric's value. `metric` and `direction` identify
whether higher or lower is better. Weighted and unweighted Brier, accuracy, and
ECE remain available as diagnostics; the unused metric does not affect
selection or break ties. Fold audits contain all three metrics and the selected
objective for the winning trial. Run configuration records the selected metric,
optimization direction, accuracy threshold, and ECE bin count. Best-parameter JSON files still
contain only fitted-model parameters, such as alpha.

## Expected calibration error

`metric="ece"` minimizes expected calibration error. For each validation fold,
place red-win probabilities into ten fixed equal-width bins. For each nonempty
bin, take the absolute difference between mean predicted probability and
observed red-win rate; average those gaps by the number of fights in each bin.
This matches the model-report ECE definition, including probabilities 0 and 1.

The objective is the time-weighted average of these per-fold ECE scores, not
ECE calculated after pooling predictions from every fold. Bin counts weight
fights within each fold; the half-life controls weights between folds. ECE is
reported as a fraction (0.038 means 3.8 percentage points). It does not add
Brier or accuracy to the objective.

Exports include `fold_ece`, weighted/unweighted CV ECE, `best_trial_ece` in the
fold CSV, and `ece_n_bins=10` in run configuration and study metadata.

## Fold time decay

Edit `fold_half_life_days` in the call at the bottom of
`regularization_search.py`. The script is configured with `730` days. Set it
to `None` for the original equal-weight objective; otherwise it must be finite
and positive. The parameter is supported by every search entry point.

For validation fold end date `t_i` and latest validation end date `T`:

```python
weight_i = 2 ** (-(T - t_i).days / fold_half_life_days)
score = sum(weight_i * fold_metric_i) / sum(weight_i)
```

A fold ending one half-life earlier gets half the latest fold's weight. Weights
are calculated once per search and reused for every alpha trial. This weights
fold metric scores only: training rows, chronological splits, preprocessing, and the
final full-history refit are unchanged. No test dates influence the weights.

`cv_objective` is the optimized objective. `cv_brier` remains the weighted
Brier score; `weighted_cv_brier` and `unweighted_cv_brier` report both
Brier averages for the selected trial. The half-life
is recorded in `run_config.json`, summaries, and split `dataset.json` settings.

## Train and train+validation market runs

The entry point runs six Logit-only searches: open, close1, and close2 for each
of train and trainval. Reads `splits/train.csv` and `splits/val.csv`; test is
never read. Nonbinary outcomes (draws/no-contests) are excluded explicitly.
Each dataset uses its own configured expanding event-date folds. Trainval tuning
includes validation outcomes and is intended for a subsequent held-out test.
Results save under `regularization/{train,trainval}/{open,close1,close2}/`.
Each fit directory also saves `dataset.json` and the combined market summary.
The script then retrains production models using these saved alphas.

# Configured market searches

The script entry point runs **Logit only** for Open, Close1, and Close2 using `config.open_feats`,
`config.open_close1_feats`, and `config.open_close2_feats`, respectively.
All use the same input training CSV and event-grouped expanding folds.
Edit the settings at the bottom of `regularization_search.py`, then run:

```powershell
python -m ufc_betting.Models.LogisticRegression.search.regularization_search
```

Each market saves `logit_best_params.json`, `features.json`,
and `summary.csv` under `Data/search_results/regularization/{train,trainval}/{market}/`.
A combined `summary.csv` is also saved in the parent directory. Existing matching
files are overwritten. The script then refreshes production models and their manifest; the search-only APIs do not.

The single-dataset `run_from_csv` API also defaults to Logit only. Legacy GLM support is opt-in via `model_types=('logit', 'glm')`; it is not used by the market runner. The legacy dual-model details below apply only with that explicit opt-in.

# Walk-forward regularization search

For single-dataset use, pass `input_path`, `output_dir`, and `features` to `run_from_csv`. There are no
command-line arguments or separate holdout dates.

Point `input_path` directly to `Data/train_val_test/splits/train.csv` (or another
prepared split CSV). All supplied rows are used: no additional date cutoff,
cleaning pass, or outer holdout is applied. Invalid/missing required inputs raise
an error instead of silently dropping rows. Extra metadata columns are ignored.
CSV exports must contain unscaled features, the target, and event dates.

Each fold uses `TrainTestBuilder.scale_encode`; validation uses its fitted
transforms through `prepare_inference_data`.

The runner uses that dataset for expanding-window cross-validation:

1. Sort unique event dates chronologically.
2. Use sklearn `TimeSeriesSplit` to build `n_splits` folds. Each fold trains on
   earlier events and validates on the next block; same-date fights stay together.
3. Fit scaling and encoding on each training fold only.
4. For every Optuna trial, optimize the selected metric averaged across folds with optional
   calendar-time decay (`fold_half_life_days`): minimize Brier/ECE or maximize accuracy.
5. Refit the winning parameters on the complete supplied dataset for future use.

Two independent studies run: Logit searches `alpha`; binomial GLM elastic net
searches `alpha` and `L1_wt`. `n_trials` is per model, not per month.
`gap` excludes event dates between each training and validation block.
The initial training block is never scored; later validation blocks become
training history for subsequent folds. No data outside the input CSV is used.

```python
from ufc_betting.Models.LogisticRegression.search.regularization_search import run_from_csv

results = run_from_csv(
    input_path=r"C:/your_folder/training_data.csv",
    output_dir=r"C:/your_folder/search_results",
    features=['proba_fair_open_diff', 'reach_diff'],
    n_trials=50,
    n_splits=5,
    logit_alpha_bounds=(0.2, 7.0),
    glm_alpha_bounds=(1e-5, 1.0),
    l1_wt_bounds=(0.0, 1.0),
)
print(results['summary'])
print(results['bundles']['glm']['study'].best_params)
```

Search artifacts written to each market directory:

- `logit_best_params.json`: `alpha`.
- `glm_best_params.json`: `alpha` and `L1_wt`.

These files contain plain parameter dictionaries, ready to load:

```python
import json
params = json.loads((output_dir / 'glm_best_params.json').read_text())
# Pass **params to fit_glm_bundle, or to GLM.fit_regularized(method='elastic_net', ...).
```

The runner also writes `summary.csv`, `run_config.json`, and per-model
`*_folds.csv` and `*_trials.csv`. Fold exports contain dates, raw and normalized
weights, and the winning trial's fold Brier scores. Trial exports retain both
weighted and unweighted scores. Best-parameter JSON files remain plain model
parameters, so existing training loaders continue to work. No model files are
exported. Matching artifacts are replaced when rerun. Best parameters are also returned as
`results['best_params']`; scores and studies remain available in memory through
`results['summary']` and `results['bundles']`. CV scores are tuning scores,
not an independent test estimate. Use the GLM notebook with the selected
parameters to make simulator-ready exports.

Input features must be unscaled and available at prediction time. Numeric-coded
categories are restored with `categorical_cols`, defaulting to the same names
used by the builder. At least
`n_splits + 1` event dates are needed (more with a gap), and each training fold
must contain both outcome classes. Logit and GLM scale their likelihood penalties
differently, so their alpha ranges differ.

The separate `walk_forward_regularization(builder, ...)` function retains the
optional nested monthly holdout workflow for existing callers. The file runner
calls `search_regularization` directly and does not use that outer workflow.
