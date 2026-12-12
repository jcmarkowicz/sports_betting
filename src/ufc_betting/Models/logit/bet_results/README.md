# Kelly simulations

## Configured genetic-result run

The four notebooks under `genetic_search_001/` use the current
`train_config.RUN_NAME` and `kelly_search_config` prediction root, model family
and policy directory. Training writes directly to
`reports/model_predictions/logit/<run>/train/` and `trainval/`; the older
`<run>/open_model/` directory is not the source for a newly trained run.

Run training, then `logit/kelly_search_config.py`, then rerun the result notebook.
The search defaults to `MODEL_FAMILY = 'open_models'`: all three markets use
the fitted opening model, with closing feature inputs for closing predictions.
Choose `market_models` to search/report separately fitted closing models instead.

Each genetic notebook verifies that the selected policies were fitted from its
validation predictions, including probabilities, standard errors, odds and
outcomes. A different source, changed predictions or unfinished search produces
an error asking you to rerun the search, rather than displaying mixed-run results.
The source audit is displayed before calculations. Model-family changes also
require a new Kelly search. Notebook outputs refresh when its cells are rerun.

Both filter notebooks have a `BANKROLL_CURVES` list near the top. Each entry
selects `filter`, `method`, `window` and `band`; closing entries also select
`history` (`Opening history` or `Closing history`). `{'filter': 'Raw'}` adds the
unfiltered baseline; delete it to hide that curve. Filters are `Raw`, `Flat only`,
`Volatility only`, `Prior-Brier only` and `Combined`. Every non-raw curve uses
its own scenario's flat-event gate; the latter three apply the selected scaling
after that gate. An optional `label` customizes the legend.

The default sweep retains the previous comparisons and adds EWMA 15 with bands
0.02, 0.03 and 0.04. `BANKROLL_CURVES` affects only bankroll plots; any extra
scenarios it needs are computed locally when `analysis=analysis` is supplied to
`report_bankrolls`, leaving the general sweep and its plots unchanged. Curve
identity includes filter type and smoothing/history settings. Shared display
labels are disambiguated automatically, so Flat only and Combined remain
separate curves. `BANKROLL_PERIODS`, `BANKROLL_INITIAL` and, for closing,
`BANKROLL_MARKETS` control the panels, starting dollar balance and markets.
Combined panels compound continuously across validation and test; separate
period panels restart at the configured balance. Each dollar path uses the same
gated event-return series as its smoothing scenario's wealth calculation.

`BANKROLL_ADD_VALIDATION_WINNERS = True` adds every computed filter path whose
ending validation bankroll strictly exceeds its market's raw validation bankroll.
The comparison uses all validation event dates, with zero returns for skipped
events. It never uses test outcomes or returns per retained event for selection.
Explicit `BANKROLL_CURVES` entries remain visible, and repeated definitions are
included only once. Set the flag to `False` for the exact manual list, or keep
only Raw in the manual list to show just raw plus validation winners. Summary
columns record each curve's validation ending bankroll, raw benchmark and whether
it was automatically added. The same validation-selected curves are shown in
each requested period panel.

`plot_smoothing_comparison(..., period='Validation')` and the sweep's displayed
summary use validation only by default. Bar metrics, raw baselines and opening
wealth paths all select that period. Earlier training observations initialize
the causal filters; they are not counted as evaluation returns. Full split
results remain available for the independently configured bankroll panels and
other diagnostic sections.

This replaces `Notebooks/Bets/validation/` and the mixed
`Notebooks/Bets/test_results.ipynb`. The layout matches `brier_smoothing`:

```text
kelly_sim/
  inference/
    open_models/
      validation_results.ipynb
      test_results.ipynb
    market_models/
      validation_results.ipynb
      test_results.ipynb
  regularized/
    open_models/
      validation_results.ipynb
      test_results.ipynb
    market_models/
      validation_results.ipynb
      test_results.ipynb
```

Run each notebook from its setup cell. It finds the repository root even when
the kernel starts in its nested folder. All notebooks simulate opening, close1,
and close2 odds using their matching saved policies; they do not train or tune.

- Validation uses `train/<model>/<probability>/val_with_<market>.csv`.
- Test uses `trainval/<model>/<probability>/test_with_<market>.csv`.
- `open_models` uses the opening model at all three odds snapshots.
- `market_models` uses the model corresponding to each odds snapshot.
- Policies come from `Data/kelly_params/<probability>/<family>/`. Opening odds
  always use `open_models/open.json`, including in the market-model notebooks.

Prediction paths are relative to
`Data/model_comparisons/lr_open_close/report_predictions/`.
Results are written to
`reports/backtest_results/logit/<probability>/<family>/`.
Filenames include the fitting history and evaluation split, keeping validation
and test exports separate. Rerunning a configuration replaces its exports.

`reports.py` contains shared configuration and calls the existing comparison
plotter. `bootstrap.py` contains the paired decay diagnostics formerly duplicated
in the market-model validation notebooks. These are retained for validation and
also available in the market-model test notebooks, using test predictions and
`test_v1` bootstrap schedules. Missing saved schedules are generated in memory.

Probability diagnostics remain off by default for validation and on for test.
Pass `show_probability_diagnostics=False` to `run_results` to disable them.
Bootstrap comparisons are resampling diagnostics, not new independent tests.
