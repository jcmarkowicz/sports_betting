# Chronological genetic feature search

Edit `search_config.py`, then run that file in your editor or use:

```powershell
.venv/Scripts/python.exe -m ufc_betting.Models.FeatureSelection.GeneticSearch
```

To check paths, ranked features and walk-forward periods without fitting models
or writing results:

```powershell
.venv/Scripts/python.exe -m ufc_betting.Models.FeatureSelection.GeneticSearch --check
```

`search_config.py` contains all editable paths, the evaluation market, the three
walk-forward controls, feature inputs, and genetic/Kelly fitness settings.
`configured_search.py` loads and validates those inputs; `__main__.py` only starts
the configured run. Importing the config does not read datasets or start a search.

## Opening model at different odds markets

```python
EVALUATION_MARKET = 'close1'  # 'close1', 'close2', or 'open'
```

Candidates always train on opening-model features, including
`proba_fair_open_diff`. For closing evaluation, the recorded close1/close2 feature
values replace their opening counterparts before applying the preprocessing
fitted on that fold's training rows. The same fitted opening model then predicts
the validation fights. Moneyline and parlay returns use the selected market's
decimal prices. Closing features do not enter model fitting.
The next run is configured for close1. Change this one setting to close2 for
that market. The fitted coefficients, scaler and encoder always come from
opening inputs. Missing closing inputs exclude evaluation fights only; they
do not remove otherwise eligible fights from opening-model training.

For the Python API use `SearchConfig(evaluation_market='close1')` or `'close2'`.
The selected market determines the offered-odds columns automatically. Explicit
closing offered-odds columns must match the selected market.

The default output directory includes both the training and evaluation market:
`reports/search/genetic_open_at_<market>_run_002`. It remains editable.
**Running again with the same output directory replaces its contents.**
Saved run configuration, winner metadata, prediction rows, and fitted bundles
record the evaluation market. Reloaded bundles retain that market when predicting.

## Fitness

Each fold sizes positive-EV moneylines with 75% Kelly by default. An event can
also receive one two-leg parlay using the two highest positive-EV selections;
its probability is the product of its legs' probabilities. Combined moneyline
and parlay stakes share an event-level exposure cap of one bankroll.

All profits from one event are summed before compounding the bankroll.
The fold score is mean log growth per event. Fitness maximizes:

```text
median(fold mean log growth)
- drawdown_penalty * median(fold maximum drawdown)
- instability_penalty * standard deviation(fold mean log growth)
```

Drawdown includes the initial bankroll. Ruined bankrolls, too few moneyline bets,
and failed model fits make a candidate invalid. Binary log loss is saved as a
diagnostic; it is not the search objective. This allocation is independent of the
separate configured Kelly policy search.

New runs record `fitness_version='event_compounded_v2'`. Earlier versions
compounded individual fight-row profit entries; their fitness values are not
directly comparable with the corrected event-level calculation.

## Dates, features and evolution

The runner loads the configured train and validation CSVs, never test
fights. Choose `WALK_FORWARD_START_DATE`, `WALK_FORWARD_END_DATE` (exclusive),
and `WALK_FORWARD_MONTHS`. Each period trains on earlier eligible history.
Candidates are scored on the current validation block and previous completed
blocks, refitting separately on the history before each block. Consequently,
selected-period performance is development performance: that period's outcomes
participate in selecting its winner.

The search evolves across periods by carrying elite candidates forward and
regenerating the remaining population. Population size, generations, patience,
elitism, mutation, penalty bounds, feature limit and islands are configured in
`SEARCH_CONFIG`.

Optional features come from the pooled Lasso ranking with `vanish_index > 0`.
The current entry point uses every qualifying available feature when
`RANKED_FEATURE_LIMIT=None`, excludes closing-only features, and always includes
the mandatory opening market feature. Missing feature columns can be joined
from the configured full-feature source by date and fighter identities.

Each fold fits its own preprocessing on training only. Candidate penalty is
normalized: `alpha = candidate.penalty * training_row_count`. Probabilities use
the penalized coefficients directly, with no inference refit.

## Outputs

Each period has a directory named by its start date with the winning feature
list and alpha, fitted bundle, predictions, fold audit, generations and candidate
scores. The run root includes pooled predictions, metrics, feature stability and
fixed-policy diagnostics. Those fixed-policy reports use a separate diagnostic
moneyline policy, not the genetic fitness allocation.

Production models, prediction exports and Kelly policies are not changed.
