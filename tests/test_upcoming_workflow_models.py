"""Workflow inference uses selected bundles and supports missing transformers."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

from ufc_betting.Frontend.registry import ROOT, read_json
from ufc_betting.Frontend.reports import prediction_path
from ufc_betting.UpcomingPicks.generate_bets import generate_bets, resolve_models
from ufc_betting.UpcomingPicks.model_helpers import logit_predict


class UpcomingWorkflowTests(unittest.TestCase):
    def test_numeric_only_fit_has_no_encoder(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame({'signal':rng.normal(size=120)})
        target = rng.binomial(1, 1 / (1 + np.exp(-(.2 + .7*frame.signal))))
        scaler = StandardScaler().fit(frame)
        design = pd.DataFrame(scaler.transform(frame), columns=['signal'])
        model = sm.Logit(target, sm.add_constant(design)).fit(disp=False)
        data = pd.DataFrame({'signal':[.2, np.nan, -.8]}, index=[4,8,12])
        valid = data.signal.notna()
        actual = logit_predict(model=model, df=data, y_hat=pd.Series(np.nan,index=data.index),
            feats=['signal'], num_feats=['signal'], cat_feats=[], valid_mask=valid,
            scaler=scaler, cat_encoder=None, required_df_idx=data.index, model_se=model, return_se=True)
        expected = model.predict(sm.add_constant(pd.DataFrame(scaler.transform(data.loc[valid]),
            columns=['signal'],index=data.index[valid]), has_constant='add'))
        np.testing.assert_allclose(actual[1].loc[valid], expected, rtol=1e-13)
        self.assertTrue(all(pd.isna(column.loc[8]) for column in actual))
        self.assertTrue(actual[3].loc[valid].ge(0).all())

    def test_explicit_numeric_model_runs_full_betting_path(self):
        rng = np.random.default_rng(3)
        train = pd.DataFrame({'proba_fair_open_diff':rng.normal(size=120)})
        y = rng.binomial(1, 1/(1+np.exp(-train.proba_fair_open_diff)))
        scaler = StandardScaler().fit(train)
        design = sm.add_constant(pd.DataFrame(scaler.transform(train),columns=train.columns))
        model = sm.Logit(y, design).fit(disp=False)
        frame = pd.DataFrame(dict(date=['2026-10-17']*3, fighter_red=['A','B','C'],
                                   fighter_blue=['D','E','F']))
        for market, signal in [('open',[.9,.2,-.8]),('close1',[.1,.8,-.5]),('close2',[.4,.6,-.3])]:
            frame[f'proba_fair_{market}_diff'] = signal
            for side in ('red','blue'):
                frame[f'{market}_{side}'] = 100
                frame[f'dec_{market}_{side}'] = 2.
                frame[f'dec_fair_{market}_{side}'] = 2.1
        params = ROOT/'genetic_search_001/kelly'
        with tempfile.TemporaryDirectory() as temporary:
            directory=Path(temporary)/'trainval/open';directory.mkdir(parents=True)
            model.save(directory/'model_se.pkl');joblib.dump(scaler,directory/'scaler.pkl')
            joblib.dump(None,directory/'encoder.pkl')
            moneylines,parlays=generate_bets(frame,comparison_dir=temporary,params_dir=params,bankroll=500)
        for market in ('open','close1','close2'):
            inputs=frame[['proba_fair_'+market+'_diff']].rename(columns={f'proba_fair_{market}_diff':'proba_fair_open_diff'})
            expected=model.predict(sm.add_constant(pd.DataFrame(scaler.transform(inputs),columns=train.columns)))
            np.testing.assert_allclose(moneylines[f'choice_proba_{market}'],np.maximum(expected,1-expected))
            self.assertTrue(moneylines[f'stake_{market}'].ge(0).all())
            self.assertTrue(parlays[f'parlay_fstar_{market}'].ge(0).all())

    def test_defaults_resolve_registry_not_legacy_model_paths(self):
        selected=resolve_models()
        for market in ('open','close1','close2'):
            self.assertEqual(selected[market]['model_id'],'genetic_search_001')
            self.assertEqual(selected[market]['directory'],ROOT/'genetic_search_001/models/trainval/open')
            self.assertEqual(selected[market]['policy'],ROOT/f'genetic_search_001/kelly/{market}.json')

    def test_saved_bundle_probabilities_and_kelly_stakes_match(self):
        bundle=ROOT/'genetic_search_001'
        model=read_json(ROOT/'registry.json')['models'][0]
        metadata=read_json(bundle/'predictions/metadata.json')
        source=Path(metadata['data_sources']['test'])
        if not source.is_file():self.skipTest('Full local source required for parity check')
        saved=pd.read_csv(prediction_path(bundle,model,'trainval','test','open'))
        dates=saved.groupby('date').size();date=dates.loc[dates.ge(2)].index[0]
        keys=['date','fighter_red','fighter_blue']
        raw=pd.read_csv(source);raw=raw.loc[raw.date.eq(date)]
        original=raw.copy(deep=True)
        moneylines,parlays=generate_bets(raw,bankroll=500)
        pd.testing.assert_frame_equal(raw,original)
        from ufc_betting.UpcomingPicks.betting_pipeline import allocate_upcoming_bets
        from ufc_betting.BettingStrategy.policies.betting_params import BettingParams
        for market in ('open','close1','close2'):
            predicted=pd.read_csv(prediction_path(bundle,model,'trainval','test',market))
            predicted=raw[keys].merge(predicted,on=keys,how='inner',validate='one_to_one',sort=False)
            actual=predicted[keys].merge(moneylines,on=keys,validate='one_to_one')
            np.testing.assert_allclose(actual[f'choice_proba_{market}'],np.maximum(predicted.proba_red,1-predicted.proba_red),rtol=1e-12)
            allocation=allocate_upcoming_bets(predicted,BettingParams.load(bundle/f'kelly/{market}.json'),market)
            np.testing.assert_allclose(actual[f'fstar_{market}'],allocation['moneyline_stakes'][0],atol=1e-12)
            np.testing.assert_allclose(parlays[f'parlay_fstar_{market}'],
                allocation['parlay_stakes'][0]*allocation['multiplier'][0],atol=1e-12)


if __name__ == '__main__':
    unittest.main()
