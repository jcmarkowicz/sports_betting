# Betting strategy workflows

## Configured Kelly searches

`workflows/run_kelly_search.py` requires a Python config file and no longer
starts a full sweep automatically. For example, from the repository root:

```powershell
.\.venv\Scripts\python.exe src/ufc_betting/BettingStrategy/workflows/run_kelly_search.py src/ufc_betting/Models/AutoGluon/kelly_search_config.py
```

The config's `searches` list selects each model's prediction CSV, execution
market and parameter output directory. These searches fit betting policies;
prediction models are not trained. List opening before closing searches, or
provide an existing `opening_params_path`. Different models should have separate
parameter directories. No `open_models`/`market_models` routing is required.

Existing bootstrap paths are reused without filtering, resampling or price
changes. `start_date` is inclusive and `stop_date` exclusive, checked against
original donor dates, not synthetic schedule dates. New path generation supports
these bounds, stores the requested window and observed source dates in metadata,
and uses a dated directory name in the generator's example configuration.
Old compact paths remain usable: their source table supplies the dates.

`inputs/prediction_alignment.py` loads CSV/DataFrame predictions from any model,
supports source-to-canonical `column_map` renaming, and matches original dates
and oriented fighter names. Use `standard_error=0.0` explicitly when no estimate
exists. Every donor must have predictions with matching outcomes and prices.
All configured sources are checked before optimization; missing coverage fails
instead of silently removing fights. The current AutoGluon exports have missing
donors relative to the shared validation paths and must be completed before that
config can run successfully.

## Files to run

Run these modules from the project root using the project Python environment.
Edit the settings in each runner's `if __name__ == "__main__"` block first.

| Task | File | Command |
| --- | --- | --- |
| Generate/bootstrap paths | `workflows/generate_paths.py` | `python -m ufc_betting.BettingStrategy.workflows.generate_paths` |
| Search Kelly parameters across model configurations | `workflows/run_kelly_search.py` | `python -m ufc_betting.BettingStrategy.workflows.run_kelly_search` |
| Search inference-model Kelly parameters | `workflows/run_inference_search.py` | `python -m ufc_betting.BettingStrategy.workflows.run_inference_search` |
| Run Monte Carlo evaluation | `workflows/run_simulation.py` | `python -m ufc_betting.BettingStrategy.workflows.run_simulation` |
| View Monte Carlo results | `monte_carlo/notebooks/results.ipynb` | Open notebook |
| View saved Kelly search results | `search/kelly/notebooks/kelly_params_search.ipynb` | Open notebook |

Other callable workflows: `run_decay_search.optimize_decay_params`,
`logit_search.optimize_kelly_params_with_logit`, and
`walk_forward.walk_forward_validation`. These modules provide functions rather
than automatically starting a run when executed.

Path generation, parameter searches, and simulation have independently chosen
input/output paths. Match them to the intended experiment. Existing settings
are preserved: generation/search use recorded-price validation paths, while
the simulation runner uses its configured sampled-price paths.

## Folder guide

- `policies`: Kelly controls, stake sizing, parlay selection, exposure caps, and event filters.
- `settlement`: shared calculation of returns and bankroll changes.
- `inputs`: frozen-prediction validation, Kelly simulation inputs, and model/path prediction preparation.
- `paths`: schedules, fight/price sampling, bootstrap provenance, and saved-path I/O.
- `backtesting`: historical simulation, analysis, and plots.
- `monte_carlo`: sampled-path evaluation, analysis, plots, exports, and notebooks.
- `scenario_analysis`: price/EV-band scenarios and sensitivity analysis.
- `search/kelly`: Kelly optimization, including joint Kelly/decay tuning.
- `search/decay`: separate moneyline and parlay decay optimization.
- `workflows`: orchestration and runnable entry points.
- `archive/old_backtests`: retained historical implementations.

LR parameter optimization belongs to
`ufc_betting.Models.LogisticRegression.search`, not betting search.
Shared Logit uncertainty helpers live in
`Models/LogisticRegression/prediction/model_statistics.py`.

## Relocated risk-management code

Shared code previously under `Models/RiskManagement` now lives with its callers:

- `inputs/open_model_close1_input.py`: opening-model predictions at closing prices.
- `search/kelly/bayesian_search.py` and `delayed_bayesian_search.py`: the existing
  joint model/betting and delayed-search implementations.
- `search/decay/exponential_decay_search.py` and `parlay_decay_search.py`: the
  existing decay implementations used by `backtesting.engine`. These retain their
  original APIs; `exponential_decay.py` and `parlay_decay.py` remain the separate
  shared-calculator search implementations.
- `scenario_analysis`: price, model-switch, bankroll, and EV-target analyses.
- `workflows/validation_bayesian_search_logit.py`: validation search orchestration.

Delayed Logit training lives in `Models/logit/training/delayed_walk_forward_logit.py`.
Historical price/EV plots and lead-time analysis live in `Models/LineMovement`.
Runtime code and notebook imports outside `RiskManagement` no longer depend on it.
Remaining historical experiments and their data artifacts have not been removed.

## Saved results

The reorganization does not change datasets, saved parameters, model artifacts,
or output locations. The Kelly results notebook uses
`search.saved_results.load_search_results` to read trusted old and new search
pickles, including objects saved under the previous package paths.
