# AutoGluon single-run training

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
are saved under `Data/backtest_results/autogluon/open/<quality>/<run>/`.
Original model artifacts and policies remain unchanged; reruns replace only the
report outputs. Results are available as `validation_results` and `test_results`,
each mapping `open`, `close1`, and `close2` to moneyline/parlay DataFrames.

The project-local `venv` environment contains AutoGluon 1.6.3 and
CUDA-enabled PyTorch 2.11.0+cu130. GPU verification detected an RTX 4090 with
23.99 GiB VRAM and successfully executed a CUDA matrix calculation.

From the repository root:

```powershell
$env:PYTHONPATH = 'src'
.\venv\Scripts\python.exe -m ufc_betting.Models.AutoGluon.check_gpu
.\venv\Scripts\python.exe -m ufc_betting.Models.AutoGluon.train --quality extreme_quality --train-set train --eval-set val
```

For train+validation evaluated on test:

```powershell
.\venv\Scripts\python.exe -m ufc_betting.Models.AutoGluon.train --quality extreme_quality --train-set "train+val" --eval-set test
```

`--quality` accepts `extreme_quality`, `best_quality`, `high_quality`,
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

Defaults can also be edited at the top of `train.py`: `PRESET`, `TRAIN_SET`,
`EVAL_SET`. Paths, odds type, candidate features, time budget, permutation repetitions, feature selection, and GPU settings remain
editable file variables. CLI arguments override only the three selection defaults.

Inputs come from `Data/train_val_test/splits`. Opening odds use train.csv,
val.csv, test.csv; closing odds use the corresponding suffixed files. Candidates
come from the first `RANKED_FEATURE_LIMIT = 150` rows of
`Data/feature_selection/ranked_features.csv`, preserving ranking order. The chosen
market probability feature is added only if absent (150 total for opening odds).
Missing split columns are joined from `FULL_FEATURES_PATH` by date and fighter
names, preserving the saved split rows and existing values. Binary `_1` names
are derived from their original 0/1 columns. The saved ranking is used as-is;
its historical training provenance determines whether the initial candidate
selection is independent of the evaluation period. `FEATURES_JSON` optionally replaces the entire candidate list. Review
custom candidates for prediction-time availability. Draws/no contests are excluded;
missing feature values are handled by AutoGluon.

The entire chosen training history is passed directly to AutoGluon. There is
no explicit inner split or tuning dataset. AutoGluon manages its own validation
(automatic holdout or bagging validation according to the chosen preset) and
native feature pruning. Internal validation is not constrained to chronological
order. The original validation-selected best model is retained for evaluation,
predictions, and feature importance. Full refitting is explicitly disabled, even
for presets that normally enable it, and bagged fold models are saved to preserve
the original ensemble. The outer evaluation labels are never passed to fitting
or feature selection.

Output: `Data/saved_models/autogluon/<odds>/<quality>/<train>_<eval>/`.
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
