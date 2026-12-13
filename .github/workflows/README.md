# Workflow startup checks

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
and publishes the saved Upcoming Picks reports. Results Tracking retains its
existing batch publication and recovery artifact behavior. Both use the same
concurrency group to prevent concurrent generated-data publications.
