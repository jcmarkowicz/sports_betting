# Temporary diagnostic outputs

- Write one-off tests, logs, audits, smoke-test outputs and verification artifacts
  to the system temporary directory, never to `reports/` or another project data
  directory. Do not create scratch scripts under `reports/`.
- Use `ufc_betting.diagnostics.diagnostic_dir(...)`, `diagnostic_path(...)` or
  Python `tempfile`. The shared default is `<system temp>/ufc_betting_diagnostics`;
  GitHub Actions uses `<RUNNER_TEMP>/ufc_betting_diagnostics`.
- `SPORTS_BETTING_DIAGNOSTICS_DIR` can select a different temporary location.
  Shell command redirection for test logs must also target that location.
- Keep reusable regression tests in `tests/`.
- Production model outputs, prediction files, feature-selection/search results,
  backtest reports and model provenance belong in their existing configured
  locations. They are not temporary diagnostics.
