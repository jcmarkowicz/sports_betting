# Model datasets

Shared code for defining model datasets, chronological train/validation/test
splits, and preprocessing. Actual data files remain under the top-level Data folder.

- `train_test_builder.py`: `TrainTestBuilder` handles cohort construction,
  splitting, and fitted scaling/encoding. These remain together to preserve
  the existing API and behavior.
- `odds_input.py`: prepares market-specific prices and substitutes closing
  inputs into opening-model feature columns.

```python
from ufc_betting.Models.datasets.train_test_builder import TrainTestBuilder
from ufc_betting.Models.datasets.odds_input import replace_opening_odds
```

Use the shared `TRAIN_START_YEAR`, `TRAIN_START_MONTH`, `TRAIN_START_DAY`,
`VAL_START_DATE`, and `TEST_START_DATE` in `ufc_betting.config` when constructing
standard model cohorts. Model workflows supply their chosen split boundaries;
this reorganization does not change dates, split rules, or fitted transforms.
Fit preprocessing on the training cohort and reuse those transforms for
validation and test data.

LR-specific pooled-market experiments remain in
`Models/LogisticRegression/training/pooled_odds.py`.
