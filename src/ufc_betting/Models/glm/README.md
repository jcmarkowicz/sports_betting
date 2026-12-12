# Binomial GLM

- `glm_workflow.py`: elastic-net GLM fitting, training-event bootstrap uncertainty,
  saved-bundle prediction, and simulation-compatible exports.
- `notebooks/glm_open_close.ipynb`: GLM training and evaluation workflow.

```python
from ufc_betting.Models.glm.glm_workflow import fit_glm_bundle, predict_glm_bundle
```

The workflow reuses the regularized fitting interface and preprocessing/export
helpers in `Models/datasets` and prediction-export helpers in LogisticRegression. Existing GLM model and prediction output paths
are unchanged. The LogisticRegression training runner does not train GLMs;
use the GLM notebook or the functions above.
