# Line movement

Price-density modeling and historical odds/EV analysis live here.

- `conditional_price_density.py`, `test_price_paths.py`: fit and inspect price paths.
- `historical_ev_plots.py`: historical opening/closing EV and snapshot calculations.
- `intermediate_ev_plots.py`, `intermediate_odds_plots.py`, `six_day_odds_ev.py`:
  intermediate and exact-day snapshot analysis.
- `lead_time_backtest.py`, `lead_time_comparison.py`: fixed-policy lead-time
  backtests and comparisons.
- `line_movement_kelly.py`: Kelly allocations as prices move.
- `odds_classification.py`: odds classification experiments.
- `nbs/`: notebooks that call these modules.

The historical analysis modules were moved from `Models/RiskManagement` without
changing their data or output locations. Imports should use
`ufc_betting.Models.LineMovement`.
