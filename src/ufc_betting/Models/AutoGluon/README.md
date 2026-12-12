# AutoGluon single-run training

## Direct opening parlay models

`parlay_train_config.py` is a separate workflow for two-leg opening parlays:

```powershell
.\.venv\Scripts\python.exe src/ufc_betting/Models/AutoGluon/parlay_train_config.py --check
.\.venv\Scripts\python.exe src/ufc_betting/Models/AutoGluon/parlay_train_config.py
```

It reads the existing `train.csv` and `val.csv`, enforces the project's configured
validation/test boundaries, and never reads the test split. Each unordered pair
of different fights within a card produces all four fighter choices. The newest
positive-vanish Lasso inputs are copied for each leg, alongside choice indicators,
selected leg prices and their product. Only opening inputs are used. Names,
dates, actual outcomes and settlement columns are excluded from model inputs.

The target is whether both choices won. Entire training cards stay together
within five grouped bagging folds. Dynamic stacking and multi-level stacking
are disabled so they cannot introduce a separate random ticket split. Every
internal fold stays inside the training dates; these internal folds are grouped,
not chronological walk-forward folds. The initial preset is `medium_quality`
with a 300-second fit budget. Edit quality, budget, folds, GPU and model families
in the config for subsequent experiments. Rerunning the same name replaces its
model run; it does not replace individual-fight AutoGluon models.

`parlay_validation_results.ipynb` reads the saved validation probabilities and
selects one highest-EV and one highest-probability ticket per card, with separate
$500 bankrolls and half-Kelly sizing by default. Its controls include
`KELLY_FRACTION` and an optional minimum EV. Stakes equal the current strategy
bankroll times the Kelly fraction times `max(0, (p * fair_odds - 1) / (fair_odds - 1))`.
Fair parlay odds are the product of the two selected `dec_fair_open_*` prices.
EV ranking and settlement retain the actual market prices. Saved runs without
fair-price exports load those prices from the original validation input, verify
its recorded hash and match every leg's identity and market price. A selection
with nonpositive fair-odds Kelly receives no stake and is not replaced by a different
ticket. The probability strategy scans from highest to lowest probability and
selects the first ticket with strictly positive market EV. If none exists, it
skips the card. `MIN_EV` can impose an additional threshold on both strategies.
With no minimum-EV filter, the highest-EV strategy can still size a negative-market-EV
ticket using positive fair-odds Kelly. The unfiltered accuracy table shows ranks 1, 2 and 3 per card for both
probability and EV, independently of these staking rules; voids are reported separately.
Each strategy has its own dollar bankroll plot and PNG export. Selection is made
before examining outcomes. Raw binary
probabilities are saved; by default the four tickets per fight pair are normalized
to sum to one before calculating EV. Both raw and normalized probability metrics
are recorded. This normalization is configurable and does not guarantee calibration.
Draw/no-contest tickets are excluded from binary fitting/scoring, but remain in
validation predictions and selections. Settlement removes void legs and refunds
both-void tickets. EV uses the ordinary non-void payout formula.

All paths include `RUN_NAME` (default `parlay_open_001`):

- Models: `models/autogluon/parlays/open/<run>/`
- Predictions: `reports/model_predictions/autogluon/parlays/open/<run>/val/`
- Notebook exports: `reports/backtest_results/autogluon/parlays/open/<run>/val/`

Training metadata records exact features, input hashes, Lasso provenance, split
dates, fold boundaries, model choice and probability metrics. The notebook saves
both selected-ticket tables, dollar bankroll paths, summary, chart and provenance.

## Individual-fight models

Edit `train_config.py`, then run it directly from your editor or the repository root:

```powershell
.\.venv\Scripts\python.exe src/ufc_betting/Models/AutoGluon/train_config.py --check
.\.venv\Scripts\python.exe src/ufc_betting/Models/AutoGluon/train_config.py
```

`--check` reads and validates the actual ranking and splits, prints the feature
count and output paths, and does not fit models, delete runs or write results.
Running without it starts training. Running `train.py` delegates to this same config.

Configure `INPUT_DIR`, `MODEL_OUTPUT_DIR`, `PREDICTION_OUTPUT_DIR`, `ODDS`,
`TRAIN_SET`, `EVAL_SET`, quality, time budget, stacking and GPU settings there.
The defaults preserve the previous close2/train/val experiment. Inputs use
`data/train_val_test/splits`; missing columns fail validation instead of being
loaded from an older historical dataset. Binary `_1` aliases are derived from
their original binary columns within these same splits.

With `RANKED_FEATURES_PATH = None`, every invocation chooses the most recently
modified `ranked_features.csv` from `LASSO_RESULTS_DIR` itself or its `lasso/`
subdirectories. This supports both the legacy pooled export and newer Lasso
run folders. Set an explicit CSV path to pin a particular run. Only rows with
numeric `vanish_index > 0` qualify, preserving saved order with no feature-count
limit. Zero-index features are excluded. Dataset feature JSONs are not selected
automatically. As before, ranked odds columns are replaced by the required
opening probability input, plus the chosen closing probability input for
closing fits. `ODDS='close1'`/`'close2'` fits closing inputs; it does not fit an
opening model and swap inputs afterward.

Models and training reports go to
`models/autogluon/<odds>/<quality>/<train>_<eval>/`; predictions go to
`reports/model_predictions/autogluon/<odds>/<train>_<eval>/predictions.csv`.
`train+val` becomes `trainval` in output names. The model folder records
features, settings, split dates, metrics and GPU details. `feature_selection.json`
records the exact Lasso source path, modification time, SHA-256 and selected
features. The prediction folder includes `training_metadata.json` with the same
provenance and settings. Existing matching model runs are replaced after input
and GPU checks pass. Other runs are retained.

Training uses binary outcomes only. Evaluation predictions retain outcomes 2/3
(draw/no-contest) for void settlement and complete bootstrap-path coverage.
Metrics and feature importance use only binary evaluation rows.

For older runs, `restore_void_predictions.py` can append missing void rows
without fitting. Pass `--run-dir` and `--evaluation-csv` for the original source
split; add `--strict-features` for regenerated inputs. It verifies input features
and reproduced predictions, backs up exports in `before_void_prediction_repair/`,
preserves existing probabilities, and records repair details. Use the environment
that trained the predictor. The default reproduction tolerance is 1e-6; an explicit
`--reproduction-tolerance` up to 0.001 permits small numerical differences and
records them. Never replace source features with a different regenerated dataset.

## Validation and test returns

Open `validation_open_results.ipynb` for validation and test reports at opening,
close1, and close2 odds through the shared `run_results` helper. It uses saved
`open/extreme_quality/train_val` and `trainval_test` predictions and verifies
training/evaluation boundaries. No predictor is loaded or retrained. Missing
completion markers are reported while allowing already-exported predictions.

Frozen opening-model probabilities are reused at all three recorded odds markets;
this does not regenerate predictions with closing features. Matching policies come
from `Data/kelly_params/inference/open_models`. Closing decay is retained, but `z`
is disabled in each market policy and its embedded opening policy because no
probability standard errors were exported. The zero SE column is a schema
placeholder, not an uncertainty estimate. Other policy controls are preserved.

Each market/split starts at $500. CSVs, plots, provenance, and adapted policies
are saved under `reports/backtest_results/autogluon/open/<quality>/<run>/`.
Original model artifacts and policies remain unchanged; reruns replace only the
report outputs. Results are available as `validation_results` and `test_results`,
each mapping `open`, `close1`, and `close2` to moneyline/parlay DataFrames.

The project-local `.venv` environment contains AutoGluon 1.6.3 and
CUDA-enabled PyTorch 2.11.0+cu130. GPU verification detected an RTX 4090 with
23.99 GiB VRAM and successfully executed a CUDA matrix calculation.

`QUALITY` accepts `extreme_quality`, `best_quality`, `high_quality`,
`good_quality`, or `medium_quality`. Each invocation trains one predictor on one
chosen history and evaluates it on one chosen split. Valid pairs are train/val,
train/test, and train+val/test. Train+val/val is rejected to prevent overlap.
There is no rolling-window loop or automatic second experiment. AutoGluon still
fits multiple component models within its predictor according to the preset.

Automatic stacking and dynamic stacking are enabled explicitly with
`AUTO_STACK = True` and `DYNAMIC_STACKING = True`. `NUM_STACK_LEVELS = None`
overrides extreme quality's zero-layer default and delegates depth selection to
AutoGluon. This removes the script's fixed depth; AutoGluon's automatic selection
still uses its own rules rather than an unlimited depth search. DyStack runs preliminary
overfitting checks and may reduce the final stacking depth to zero. These
checks add computation; the final original best ensemble is still preserved.

Opening odds use train.csv, val.csv, test.csv; closing odds use the corresponding
suffixed files. Missing feature values are handled by AutoGluon. The Lasso
ranking's own training provenance determines whether that earlier selection was
independent of the chosen evaluation period.

The entire chosen training history is passed directly to AutoGluon. There is
no explicit inner split or tuning dataset. AutoGluon manages its own validation
(automatic holdout or bagging validation according to the chosen preset) and
native feature pruning. Internal validation is not constrained to chronological
order. The original validation-selected best model is retained for evaluation,
predictions, and feature importance. Full refitting is explicitly disabled, even
for presets that normally enable it, and bagged fold models are saved to preserve
the original ensemble. The outer evaluation labels are never passed to fitting
or feature selection.

Output: `MODEL_OUTPUT_DIR/<odds>/<quality>/<train>_<eval>/`.
For example: `open/extreme_quality/trainval_test/`. The entire `predictor/`
directory is needed to reload the model. Other files contain run configuration,
split selection, GPU verification, model information, model selection, leaderboard,
metrics, predictions, feature importance, and completion status. Existing runs
are overwritten: after data and GPU checks pass, the matching run directory is
deleted before fitting. Other runs are preserved. If training fails afterward,
the previous run is no longer available. Evaluation importance is
for diagnosis, not further selection on the same held-out set.

Training verifies CUDA, the expected GPU name, and an actual GPU calculation
before fitting. It passes `num_gpus=1` to fit. CPU-only models may still
use CPU; GPU detection does not guarantee every model fits into VRAM.
Foundation models may download pretrained weights on first use. `TIME_LIMIT`
applies to initial fitting; importance takes additional time.

To recreate dependencies in a compatible Python environment:

```powershell
python -m pip install -r src/ufc_betting/Models/AutoGluon/requirements.txt
python -m pip install "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" "torchaudio==2.11.0+cu130" --index-url https://download.pytorch.org/whl/cu130
```
