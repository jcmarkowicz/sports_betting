# Brier smoothing

Layout: `{inference,regularized}/{open_models,market_models}/`.
Each model-family folder contains:

- `trend_smoothing_open.ipynb`: opening odds, using the shared opening model and policy.
- `closing_filters.ipynb`: Close1 and Close2 odds, using the opening model in
  `open_models`, or their matching closing models in `market_models`.

Parameter roots match `Data/kelly_params/{probability_model}/`. Opening policies
always come from `open_models/open.json`. Validation uses train-only fits and
test uses train+validation fits. No searches run, and missing policies raise an
explicit error. Original notebooks remain in `Notebooks/Bets/smoothing`.

## Shared Python code

All eight notebooks import the same modules in this folder:

- `analysis.py`: `BrierAnalysis` configuration, model/policy routing, cached
  simulations, date normalization, Brier scoring, causal event filters, and
  return metrics.
- `statistics.py`: seeded moving-block bootstrap confidence intervals.
- `opening_reports.py`: opening smoothing sweeps, scaling audits, plots,
  correlations, and bankroll reports.
- `closing_reports.py`: closing sweeps, crossed history comparisons, plots,
  correlations, and bankroll reports.

Each notebook's setup cell selects `PROBABILITY_MODEL` and `MODEL_FAMILY` and
creates an independent `analysis` object. Subsequent cells call report functions
and keep returned tables and histories in notebook variables. Edit the shared
modules to change calculations or charts across all notebook variants.

The setup cell finds the repository root from the current directory, so the
notebooks work from their nested directories or the repository root. After
editing a module, restart the kernel and run all cells to reload it.

Analysis parameters are explicit constructor fields, for example:

```python
analysis = BrierAnalysis(
    predictions=settings.data_dir / 'model_comparisons/lr_open_close/report_predictions',
    params_root=settings.data_dir / 'kelly_params' / PROBABILITY_MODEL,
    probability_model=PROBABILITY_MODEL,
    model_family=MODEL_FAMILY,
    window_fights=100,
    vol_events=10,
    brier_min_events=20,
    brier_ridge=10.,
)
```

The standard sweeps compare EWMA and rolling means, spans 5 and 10, and cutoffs
0.02 and 0.03. They copy the analysis settings and reuse its simulation cache;
they do not change the caller's smoothing settings. Individual calculations
can use `analysis.analyze_closing('open')` (or `'close1'` / `'close2'`). The report
functions display the same sections as before and return their result tables.
