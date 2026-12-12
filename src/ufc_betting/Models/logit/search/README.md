# LR parameter search

- `regularization_search.py`: tune LR parameters, then train models and refresh reports.
- `manual_alpha.py`: save manually chosen alpha values without training.
- [regularization_search.md](regularization_search.md): scoring and output documentation.

```powershell
python -m ufc_betting.Models.LogisticRegression.search.regularization_search
```

For Kelly and decay searches, use `ufc_betting.BettingStrategy.search` and
the runners in `ufc_betting.BettingStrategy.workflows`.
