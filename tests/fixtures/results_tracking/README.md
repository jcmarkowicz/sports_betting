Two saved UFC event cards (2026-02-21 and 2026-02-28), in their original row order.
The 55 columns contain settlement fields, all three price stages, and the inputs
used by the bundled genetic_search_001 opening Logit fit. Values come from the
saved full-history feature dataset; the fixture contains no trained artifacts.

`test_results_workflow.py` uses these cards to run actual bundled-model inference,
moneyline/parlay settlement, all ten plot writers, result tables and local Git
publication, including the saved Live Results reports. Only the prepared-data/network boundary is substituted. Tests
never scrape websites, fit models, send emails or push to GitHub.
