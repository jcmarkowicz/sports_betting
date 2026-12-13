# Workflow startup checks

Standalone diagnostics live outside the repository. The default is
`<system temp>/ufc_betting_diagnostics`; Actions automatically uses
`<RUNNER_TEMP>/ufc_betting_diagnostics`. Set `SPORTS_BETTING_DIAGNOSTICS_DIR` to
choose another temporary location. The helpers in `ufc_betting.diagnostics`
create scoped paths for tests, logs, audits and verification outputs.

Page verification writes `frontend/page_verification.json`; event-filter checks
write `logit/event_filter_verification.json`; scraper snapshots use `scraper/`.
Publication recovery defaults to `publication/results-publication-recovery.zip`.
The workflows upload scraper/recovery artifacts from those temporary paths.
Notebook audit CSVs use the `audits/` subtree and retain their run-relative paths.
Production predictions, search results, model metadata and reports keep their
existing locations. Do not redirect testing output into `reports/`.

Both workflows install `requirements.txt` with `requirements-models.txt`
constraints. `requirements.txt` already contains `-e .`; a second editable
installation is unnecessary.

Python build metadata (`*.egg-info`, `*.dist-info`, `build`, `dist`) is generated
locally and ignored by Git. In particular, `src/ufc_betting.egg-info` must not be
tracked: installing the project rewrites its source/dependency listings, which
previously caused both publication paths to reject the checkout as dirty.

After dependencies install, each workflow runs its startup smoke check:

```powershell
python -m ufc_betting.DataPipeline.dataset_workers.workflow_smoke scraping --check-browser
python -m ufc_betting.DataPipeline.dataset_workers.workflow_smoke results --check-browser
```

Each command checks clean tracked Git state, imports its entry point, loads the
registry-selected models and preprocessing, and validates access to saved input
histories. The results check also validates existing settlement history files.
The browser flag opens and closes a blank headless Chrome session, exercising
Chrome/ChromeDriver initialization without visiting a website. Dependency and
browser versions are printed in the run log. No scraping, email, training,
generated-result updates, commits or pushes occur during this check.

The clean-checkout guard remains active before publication. If another tracked
file unexpectedly changes, the error now lists the changed paths; it never
automatically resets or discards them. Untracked downloads and ignored build
metadata do not block publication.

The data workflow subsequently scrapes and generates features/bets, then refreshes
and publishes the saved Upcoming Picks reports. Results Tracking rebuilds changed
Live Results reports after settling new data and before publishing. Its new
inference inputs come from `Data/test_data/test_data.csv`, the feature snapshot
written by that run; it does not require an ignored local training dataset.
The live report assets, indexes and underlying result files are included in the
same publication commit. A report build failure stops publication and preserves
the generated result files in the recovery artifact. No training or search runs
during this refresh. Both workflows share a concurrency group to prevent
concurrent generated-data publications.

Each frontend section now replaces one current `reports/<section>.zip` archive.
The index names its tables/charts inside that archive. Superseded generated
directories are removed and their deletions are included in publication. Upcoming
exports contain two consolidated wager tables across all cards, without copying
the full feature frames into reports. Streamlit only reads these prepared assets.

Results Tracking also runs `test_results_workflow.py` before scraping. This uses
two saved event cards, the registry-selected bundled Logit models and Kelly
policies, actual settlement, all ten plot writers, summary tables, and a
disposable local Git remote. It verifies publication, deletion of settled
upcoming wagers, preservation of future wagers, independent bankroll accounting,
an identical repeat run, and recovery after a report failure. The real
repository, model files and GitHub remote are not modified by these tests.

Run the same check locally with:

```powershell
python -m unittest discover -s tests -p test_results_workflow.py
```
