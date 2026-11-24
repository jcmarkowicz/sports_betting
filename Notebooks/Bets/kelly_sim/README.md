# Kelly simulations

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
`Data/backtest_results/model_comparisons/<probability>/<family>/`.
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
