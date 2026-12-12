# Logistic Regression

## Train models

Run from the project root using the project Python environment:

```powershell
python -m ufc_betting.Models.LogisticRegression.train_lr_models
```

`train_lr_models.py` remains the main entry point. It uses saved regularization
parameters to fit open, close1, and close2 models for train-only and
train+validation histories, then exports predictions and comparison reports.
`--reports-only` refreshes reports without fitting; `--help` lists options.
Direct file execution from an editor is also supported.

Each saved model now has readable sidecars in its artifact directory:
`model_coefficients.csv`, `model_metadata.json`, `model_se_coefficients.csv`,
and `model_se_metadata.json`. Metadata includes the raw input features, actual
fitted feature terms, fitting row count, and first/last dates of rows used in
training (excluding nonbinary outcomes). Coefficients use the fitted scaled/
encoded feature space and include the intercept. The inference model's feature
list reflects its selected subset. These files are written on training, not by
`--reports-only`.

## Folder guide

| Folder | Responsibility |
| --- | --- |
| `training` | Comparison workflow, Logit fitting, opening-model fitting, regularized search interface, pooled-odds experiments |
| `search` | Regularization tuning and manual alpha selection |
| `prediction` | Saved-model inference, monthly predictions, alpha-history loading |
| `reporting` | Plots, prediction exports, result tables and analysis helpers |
| `conformal_prediction` | Conformal prediction analysis |
| `test_feats/genetic/open` | Editable opening-model test notebook and opening genetic-search selection tables |
| `test_feats/genetic/close` | Opening-trained model tests at close1/close2 odds and their genetic-search selection tables |
| `test_feats/lasso/open` | Opening-model experiments using the main config's Logit features and their saved Lasso ranks |
| `test_feats/lasso/close` | The same configured opening features evaluated at close1/close2 odds, with Lasso rank tables |
| `archive` | Older training/data-builder implementations and historical experiments |

The genetic-feature model experiment is [test_model.ipynb](test_feats/genetic/open/test_model.ipynb).
Closing-inference experiments are [test_model_close1.ipynb](test_feats/genetic/close/test_model_close1.ipynb)
and [test_model_close2.ipynb](test_feats/genetic/close/test_model_close2.ipynb). Each fits on
opening features, substitutes its closing inputs at inference, and plots bankrolls
using the selected closing prices. Features, alpha, dates and Kelly settings are
editable in the notebook; fitted objects remain in memory.
The opening genetic-results notebook shows selection rate, top-candidate rate,
periods selected, and period selection rate. The close1/close2 results notebooks
show only `ranked`: saved feature stability sorted by inclusion frequency and
then survival frequency. These reports do not train models or run simulations.

The mirrored `test_feats/lasso` notebooks import `config.open_feats` from the main
`ufc_betting/config.py`. They copy the configured features when their settings
cell runs, leaving the main config unchanged during local experiments. Closing
experiments still fit on opening inputs and substitute closing inputs only at
inference. Each notebook's alpha and Kelly settings remain editable. Companion
Lasso reports show only those configured features, their inference names, and
their saved pooled-Lasso rank/vanish index; missing ranks do not remove features.

Each model-test notebook retains its independent moneyline-only fractional-Kelly
comparison and adds a second section with one positive-EV parlay per event.
The new section plots combined bankroll, cumulative moneyline profit and
cumulative parlay profit in dollars. Singles and parlays share the pre-event
bankroll, with proportional scaling if total stakes exceed available funds.
`fractional_parlay_legs` controls ticket size (default two); the calculation uses
model probabilities and market prices independently of the manual Kelly policy.

The older opening-only script is `archive/train.py`; use the top-level
`train_lr_models.py` for current training. Parameter optimization remains in
`ufc_betting.Models.LogisticRegression.search`. GLM workflows and notebooks live in
[`../glm`](../glm/README.md). The regularized fitting interface supports both
Logit and GLM for the parameter search; shared preprocessing and exports are
also reused by GLM. Shared dataset splitting, preprocessing, and odds-input code
live in [`../datasets`](../datasets/README.md). Data, model artifacts, and report output paths are unchanged.
