import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import statsmodels.api as sm

from ufc_betting.Models.logit.training.model_exports import save_model_details


class ModelExportTests(unittest.TestCase):
    def test_each_model_exports_its_own_terms_and_actual_training_dates(self):
        rng = np.random.default_rng(42)
        x = pd.DataFrame({'strength': rng.normal(size=100), 'age': rng.normal(size=100)})
        y = rng.binomial(1, .5, size=100)
        models = {
            'model': sm.Logit(y, sm.add_constant(x)).fit(disp=False),
            'model_se': sm.Logit(y, sm.add_constant(x[['strength']])).fit(disp=False),
        }
        dates = pd.Series(pd.date_range('2020-01-01', periods=100))
        with tempfile.TemporaryDirectory() as tmp:
            for key, model in models.items():
                path = Path(tmp)/f'{key}.pkl'
                save_model_details(model, path, probability_model=(
                    'inference' if key == 'model_se' else 'regularized'),
                    input_features=list(x), training_dates=dates,
                    fit_mode='trainval', odds_type='close2', alpha=.1)
                coefficients = pd.read_csv(Path(tmp)/f'{key}_coefficients.csv')
                np.testing.assert_allclose(coefficients.coefficient, model.params)
                self.assertEqual(coefficients.term.tolist(), model.model.exog_names)
                metadata = json.loads((Path(tmp)/f'{key}_metadata.json').read_text())
                self.assertEqual(metadata['features'], model.model.exog_names[1:])
                self.assertEqual(metadata['training_first_date'], '2020-01-01')
                self.assertEqual(metadata['training_last_date'], '2020-04-09')
                self.assertEqual(metadata['training_rows'], 100)
                self.assertEqual(metadata['input_features'], list(x))
            with self.assertRaisesRegex(ValueError, 'every fitted model row'):
                save_model_details(models['model'], Path(tmp)/'bad.pkl',
                    probability_model='regularized', input_features=list(x),
                    training_dates=dates.iloc[:-1], fit_mode='train', odds_type='open', alpha=.1)


if __name__ == '__main__':
    unittest.main()
