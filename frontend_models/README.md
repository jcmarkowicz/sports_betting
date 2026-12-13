# Frontend model bundles

This folder is the self-contained source for the report pages. It lives outside
`src`; application code lives in `src/ufc_betting/Frontend`.

Run from the project root with `.venv` activated:

```powershell
python frontend_models/build_config.py
```

This snapshots the configured models and current Kelly searches, then builds only
changed reports. It does not train a model, optimize Kelly parameters, scrape data,
send emails, or publish picks. Unchanged builds preserve report files and timestamps.
To keep the pinned model artifacts and only rebuild changed reports:

```powershell
python frontend_models/build_config.py --reports-only
```

Streamlit **only reads the exported assets**. It never invokes this builder. Ship
this entire folder with the application, including `registry.json` and each
bundle's models, predictions, Kelly files, filters, report index and report assets.
The original data/report directories are not required for viewing exported pages.
Page entry points load the renderer by source version, so Cloud cannot retain
an older image reader after a report format update. Verify that deployment case
with `python StreamlitPages/verify_pages.py --simulate-stale-renderer`.

## Current bundle

`genetic_search_001` holds the latest regenerated **opening inference Logit**:

| Execution odds | Input at inference | Default filter | History |
|---|---|---|---|
| open | proba_fair_open_diff | Flat only, Rolling mean 5, ±0.02 | Opening |
| close1 | proba_fair_close1_diff | Flat only, EWMA 15, ±0.02 | Opening |
| close2 | proba_fair_close2_diff | Flat only, Rolling mean 5, ±0.02 | Opening |

The smoothing window counts completed **events**, matching the filter notebooks.
All three use the opening model's fitted coefficients and preprocessing. No
separately trained closing model is included. Both train and train+validation
fits are saved. Validation uses train; test/live/upcoming use train+validation.
The selected-filter and upcoming strategies use their `genetic_search_001` Kelly
policy, including embedded opening controls and decay for closing odds.
`provenance.json` records source paths and
SHA-256 checksums. Original source artifacts are left in place.

Frozen prediction exports contain only report/betting inputs: fight identities,
outcomes, probabilities and uncertainty, all three markets' prices, card order
and prediction metadata. Full engineered feature frames remain in the original
local prediction directories. Exporting preserves the literal CSV values and row
order, including missing cells; it never recomputes probabilities or selects a
different cohort. `provenance.json` stores both source and compact-export hashes.
The Kelly `search_inputs` copies use the same compact format; saved studies stay
intact. Later builds continue producing compact exports.

```
frontend_models/
  build_config.py
  registry.json
  lasso/                         # latest exported Lasso ranking and plots
  genetic_search_001/
    models/train/open/           # model, inference fit, scaler, encoder, metadata
    models/trainval/open/
    predictions/                 # each fit's matching warmup/evaluation predictions
    kelly/                       # policies + frozen search inputs + Optuna studies
    filters.json
    provenance.json
    reports/index.json           # successful build manifest
    reports/<section>.zip        # one current package of PNG, Plotly JSON and tables
```

Each report section has one compressed archive and a shared `reports/index.json`.
Archive members use descriptive names; unchanged reports are reused. A new build
replaces the section archive after successful generation and removes obsolete
hash directories. Upcoming reports contain just two tables across all dates:
Moneyline Wagers and Parlay Wagers. Raw upcoming features remain in `Data`, rather
than being copied into every event report. The pages group those two tables by
event date and rescale dollar amounts from the saved allocations.

Training calibration and metric tables compare Model and Vegas on the same
eligible fights. Live accuracy columns include overall model/market accuracy,
wager accuracy, favorite/underdog wager accuracy, parlay accuracy, Brier and ROC
AUC. Wager-only columns follow the selected filter; void tickets are excluded.

Live bankroll comparisons show Raw (saved controls, no filter), independent 25%
and 50% Kelly, the selected filter with its saved policy, and Average
(25% Kelly / 50% Kelly / selected filter).
Raw retains the
searched Kelly policy without an event filter; the selected filter applies to
that same policy. The independent Kelly paths use model probabilities and
execution prices directly, without saved uncertainty, drawdown, allocation or
decay controls. They reuse the notebook's independent
moneyline/two-leg-parlay calculation: the two highest-edge positive-EV singles
form one parlay, whose probability is the product of its leg probabilities.
Simultaneous stakes share the pre-event bankroll and are reduced proportionally
only if they would exceed available cash. Every path compounds independently
from $500; the parlay and moneyline panels show its actual dollar contributions.

The table below the moneyline panel describes total bankroll only. Profitable
event rates exclude events with no wagers or only void/refunded wagers; settled
break-even events count in the denominator. Maximum drawdown includes the initial
balance. Rolling volatility is the sample standard deviation of the latest ten
active-event total returns, using fewer during warmup and no annualization.
Average allocates equal thirds of the current bankroll to 25% Kelly, 50% Kelly
and the selected filter at each event, then compounds their combined return.
The moneyline and parlay panels show the actual contributions from that same
shared bankroll. A filtered-out third remains cash for that event.

## Choose what each page displays

Edit `registry.json`, then run the builder. Under a model's `markets`, each odds
type has independent `display` booleans:

- `training`: accuracy, ROC AUC, probability plots/tables and available coefficients.
- `backtest`: historical validation simulation using **raw**, unfiltered returns.
- `strategy`: saved Kelly parameters, optimization history, importance and decay.
- `event_scaling`: all filter diagnostics, complete smoothing sweep and bankrolls.
- `live`: recalculated tracked-fight results for that model and its selected filter.
- `upcoming`: this model/policy/filter supplies that market's upcoming wager tables.
- `vegas`: validation model-versus-Vegas reports.

Only one model/policy may be enabled per market for `backtest`, `strategy` and
`upcoming`. These flags explicitly select the default when more models are added.
Training, event scaling and Vegas may display several enabled models.

`best_filter` names a filter ID in that bundle's `filters.json`. Add filters there;
the event-scaling reports include every configured filter. Live defaults to that
pair rather than choosing a winner retrospectively from live returns. Set
`show_other_live_filters: true` for a market or the root `show_other_live_pairs:
true` to expand comparisons by default; the page also has an optional checkbox.
Set `live_default: true` on exactly one enabled model per odds type to choose the
default live model/filter pair; other enabled models appear with the comparison flag.
`upcoming_bankroll` is the reference bankroll used to export saved wager amounts.
The Upcoming Picks page has a Total bankroll input defaulting to $2,500; entering
another amount immediately rescales both moneyline and parlay tables from those
saved allocations. This changes the visitor's displayed amounts without running
inference/search or changing published picks and model settings. Changing the
reference setting still invalidates exports. Historical reports start at $500.

Below bankroll, Risk tolerance selects **Low** (independent 25% Kelly), **Medium**
(independent 50% Kelly), **High** (selected saved policy/filter), or **Average**
(equal thirds of those three strategies). High is the default. Both wager tables
store all profiles in the same two CSV members, so switching risk only selects
saved rows and rescales dollars. The same independent allocation functions are
used for historical Live Results and upcoming cards. Average merges identical
bets and retains different fighter choices or parlay selections as separate rows;
it averages wager amounts, leaving each bet's odds and probability intact.

To add a model, append its explicit source directories to `BUNDLES` in
`build_config.py`, then run the file. Give it a unique ID and choose the desired
page indicators in `registry.json`. The builder preserves existing flags and
filter definitions, rather than resetting them on every run.

## Refresh behavior

Static report fingerprints include bundled model/prediction/policy bytes, filter
settings, page flags and report code. They rebuild when those change. Saved Optuna
studies contain trials and diagnostics: **a new Kelly search is not needed** to
generate the Betting Strategy page. Backtest Monte Carlo is unchanged.

Live/upcoming reports also depend on local result-history/event-feature files.
Run the builder after those files update to refresh their saved reports. These
sections must refresh as new events arrive, even when the model stays the same;
page loads still perform no inference or report generation. Build a subset with:

```powershell
python frontend_models/build_config.py --reports-only --sections live upcoming
```

The data-scraping GitHub workflow automatically refreshes and publishes the
Upcoming Picks report section after successful feature/bet generation using
`python -m ufc_betting.Frontend.refresh_upcoming --publish`. It also uses the
registry's `display.upcoming` model selections for wager generation and checks
the selected artifacts before scraping. Running the refresh command without
`--publish` builds only local report files.

Results Tracking refreshes Live Results after settlement and publishes the
report package with the updated data. New live inference uses the feature snapshot
from that run; existing dates use the bundle's verified saved predictions. Coverage
details remain in the manifest, while the page shows accuracy metrics. Upcoming
reports apply the selected model/policy/filter and save two consolidated wager
tables, displayed by event, including choice fighter odds. These are report
previews; they do not overwrite published bets.
When upcoming CSVs lack calendar features, the builder regenerates them from the
local statistical history in memory. It does not duplicate those inputs in the
report package, change the original feature CSVs, or fetch data.

The AI Input Features page uses the newest exported `ranked_features.csv` under
`reports/feature_selection` or `reports/feature_selection/lasso/**`, selected by
modification time at bundle build. Its accompanying Lasso plots are copied from
the same directory. The report records that source. No training-input distribution
plot is displayed.
