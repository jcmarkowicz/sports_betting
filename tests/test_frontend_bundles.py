"""Bundle selection, incremental builds, event accounting and read-only pages."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from ufc_betting.Frontend.registry import inside, load_registry, selected_models, write_json
from ufc_betting.Frontend.build_reports import build, default_filters, fingerprint


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = dict(id='test', label='Test', directory='test', model_type='logit',
            training_market='open', probability_model='inference', live_fit='trainval',
            markets={m:dict(best_filter='flat_ewma15' if m == 'close1' else 'flat_ma5',
                display={'training':True, 'backtest':True, 'strategy':True, 'upcoming':True, 'live':True},
                live_default=True) for m in ('open','close1','close2')})
        self.registry = dict(schema_version=1, models=[self.model])
        self.save()

    def save(self):
        write_json(self.root / 'registry.json', self.registry)
        for model in self.registry['models']:
            write_json(self.root / model['directory'] / 'filters.json', default_filters())
            write_json(self.root / model['directory'] / 'provenance.json', dict(files=[]))

    def test_defaults_are_exact_requested_filters(self):
        choices = default_filters()
        self.assertEqual([choices[m][1]['filter'] for m in choices], ['Flat only'] * 3)
        self.assertEqual([choices[m][1]['window'] for m in choices], [5,15,5])
        self.assertEqual([choices[m][1]['band'] for m in choices], [.02]*3)
        self.assertEqual([choices[m][1]['method'] for m in choices], ['Rolling mean','EWMA','Rolling mean'])
        self.assertTrue(all(choices[m][1]['history'] == 'Opening history' for m in choices))

    def test_page_indicators_select_only_enabled_markets(self):
        self.model['markets']['close1']['display']['training'] = False
        self.save()
        self.assertEqual([m for _,m,_ in selected_models(load_registry(self.root),'training')], ['open','close2'])

    def test_duplicate_backtest_defaults_rejected(self):
        second = copy.deepcopy(self.model)
        second.update(id='other', directory='other')
        for spec in second['markets'].values():
            spec['live_default'] = False
        self.registry['models'].append(second)
        self.save()
        with self.assertRaisesRegex(ValueError,'default backtest'):
            load_registry(self.root)

    def test_unknown_best_filter_rejected(self):
        self.model['markets']['open']['best_filter'] = 'typo'
        self.save()
        with self.assertRaisesRegex(ValueError, 'best_filter'):
            load_registry(self.root)

    def test_duplicate_live_defaults_rejected(self):
        second = copy.deepcopy(self.model)
        second.update(id='other', directory='other')
        for spec in second['markets'].values():
            spec['display'] = {'live':True}
        self.registry['models'].append(second)
        self.save()
        with self.assertRaisesRegex(ValueError, 'default live'):
            load_registry(self.root)

    def test_bundle_paths_cannot_escape_root(self):
        with self.assertRaises(ValueError):
            inside(self.root, '../outside/model.pkl')

    def test_fingerprint_uses_bytes_not_modification_time(self):
        path = self.root / 'value.txt'
        path.write_text('first')
        initial = fingerprint([path], {'flag':True})
        path.touch()
        self.assertEqual(initial, fingerprint([path], {'flag':True}))
        path.write_text('second')
        self.assertNotEqual(initial, fingerprint([path], {'flag':True}))
        self.assertNotEqual(fingerprint([path], {'flag':True}), fingerprint([path], {'flag':False}))

    def test_incremental_build_skips_and_flag_change_rebuilds(self):
        def export(bundle, model, destination):
            path = destination / 'data.csv'
            path.write_text('a\n1\n')
            return [dict(path=str(path), kind='csv', title='Example')]
        with patch('ufc_betting.Frontend.reports.build_training', side_effect=export) as generator:
            first = build(self.root, sections=['training'])
            index = self.root / 'test/reports/index.json'
            modified = index.stat().st_mtime_ns
            build_metadata = (self.root / 'last_build.json').read_bytes()
            second = build(self.root, sections=['training'])
            self.assertTrue(first[0]['rebuilt'])
            self.assertFalse(second[0]['rebuilt'])
            self.assertEqual(generator.call_count, 1)
            self.assertEqual(index.stat().st_mtime_ns, modified)
            self.assertEqual((self.root / 'last_build.json').read_bytes(), build_metadata)
            self.model['markets']['close1']['display']['training'] = False
            self.save()
            self.assertTrue(build(self.root, sections=['training'])[0]['rebuilt'])
            self.assertEqual(generator.call_count, 2)

    def test_missing_saved_asset_rebuilds(self):
        def export(bundle, model, destination):
            path = destination / 'data.csv'
            path.write_text('a\n1\n')
            return [dict(path=str(path), kind='csv', title='Example')]
        with patch('ufc_betting.Frontend.reports.build_training', side_effect=export) as generator:
            build(self.root, sections=['training'])
            index = json.loads((self.root / 'test/reports/index.json').read_text())
            (self.root / 'test' / index['sections']['training']['items'][0]['path']).unlink()
            self.assertTrue(build(self.root, sections=['training'])[0]['rebuilt'])

    def test_live_simulation_normalizes_return_from_dollars(self):
        from ufc_betting.Frontend.picks import simulate_frame
        predictions = pd.DataFrame({'proba_red':[.7], 'prediction_se':[.02]})
        raw = pd.DataFrame({'bankroll_postevent':[620.], 'event_payout_money_line':[100.],
                            'parlay_net':[20.], 'bankroll_pct_change':[24.]})
        packet = MagicMock()
        packet.to_simulation_args.return_value = (pd.DataFrame(), {})
        with patch('ufc_betting.BettingStrategy.policies.betting_params.BettingParams.load'), \
             patch('ufc_betting.BettingStrategy.inputs.kelly_sim_input.KellySimInput.from_predictions', return_value=packet), \
             patch('ufc_betting.BettingStrategy.backtesting.engine.simulate_kelly', return_value=(raw, pd.DataFrame())):
            moneylines, _ = simulate_frame(self.root, predictions, 'open')
        self.assertAlmostEqual(moneylines.bankroll_pct_change.iloc[0], .24)

    def test_tracking_order_cannot_change_saved_prediction_order(self):
        from ufc_betting.Frontend.picks import tracked_predictions
        saved = pd.DataFrame({'date':['2020-01-01']*3, 'fighter_red':['A','B','C'],
                              'fighter_blue':['D','E','F'], 'proba_red':[.6,.7,.8]})
        source = self.root / 'predictions.csv'
        saved.to_csv(source, index=False)
        tracking = self.root / 'tracking.csv'
        saved.iloc[[2,0,1]].to_csv(tracking, index=False)
        write_json(self.root / 'predictions/metadata.json', {'test_start':'2019-01-01'})
        with patch('ufc_betting.Frontend.picks.settings',
                   SimpleNamespace(ml_history_file=tracking, all_feats_dir=self.root)), \
             patch('ufc_betting.Frontend.picks.prediction_path', return_value=source):
            predictions, count = tracked_predictions(self.root, self.model, 'open')
        self.assertEqual(count, 3)
        self.assertEqual(predictions.fighter_red.tolist(), ['A','B','C'])

    def test_new_live_dates_use_results_tracking_features_without_local_full_dataset(self):
        from ufc_betting.Frontend.picks import tracked_predictions, dynamic_inputs
        saved = pd.DataFrame(dict(date=['2020-01-01'], fighter_red=['A'],
                                  fighter_blue=['B'], proba_red=[.6]))
        saved_path = self.root / 'saved.csv'
        saved.to_csv(saved_path, index=False)
        fresh = pd.DataFrame(dict(date=['2020-02-01'], fighter_red=['C'],
                                  fighter_blue=['D'], new_feature=[7.]))
        feature_path = self.root / 'test_data.csv'
        fresh.to_csv(feature_path, index=False)
        tracking_path = self.root / 'tracking.csv'
        pd.concat([saved, fresh]).to_csv(tracking_path, index=False)
        write_json(self.root / 'predictions/metadata.json', {'test_start':'2019-01-01'})
        with patch('ufc_betting.Frontend.picks.settings', SimpleNamespace(
                ml_history_file=tracking_path, all_feats_dir=self.root / 'absent-local-data')), \
             patch('ufc_betting.Frontend.picks.config', SimpleNamespace(test_feats_file=feature_path)), \
             patch('ufc_betting.Frontend.picks.prediction_path', return_value=saved_path), \
             patch('ufc_betting.Frontend.picks.infer', side_effect=lambda bundle, model, data, market:
                   data.assign(proba_red=.8)) as inference:
            result, count = tracked_predictions(self.root, self.model, 'open')
            self.assertEqual(dynamic_inputs('live'), [tracking_path, feature_path])
        self.assertEqual(count, 2)
        self.assertEqual(result.fighter_red.tolist(), ['A', 'C'])
        self.assertEqual(result.proba_red.tolist(), [.6, .8])
        self.assertEqual(inference.call_args.args[2].new_feature.tolist(), [7.])

    def test_live_refresh_registers_assets_in_existing_publication_batch(self):
        from ufc_betting.Frontend.refresh_live import refresh_live
        bundle = self.root / 'test'
        index = bundle / 'reports/index.json'
        write_json(index, dict(sections=dict(
            live=dict(items=[dict(path='reports/live/new/000.csv')]),
            upcoming=dict(items=[dict(path='reports/upcoming/other/000.csv')]))))
        publication = MagicMock()
        with patch('ufc_betting.Frontend.build_reports.build',
                   return_value=[dict(model='test', section='live', rebuilt=True,
                                      removed=['reports/live/old/unused.csv'])]) as builder:
            refresh_live(root=self.root, publication=publication)
        builder.assert_called_once_with(root=self.root, sections=['live'])
        self.assertEqual({call.args[0] for call in publication.register.call_args_list}, {
            bundle / 'reports/live/new/000.csv', bundle / 'reports/live/old/unused.csv',
            index, self.root / 'last_build.json'})
        publication.publish.assert_not_called()

    def test_enrichment_maps_clean_names_to_statistical_identities(self):
        from ufc_betting.Frontend.picks import enrich_upcoming
        historical = pd.DataFrame({'date':pd.to_datetime(['2020-01-01']),
            'fighter_red':['First Fighter'], 'fighter_blue':['Second Fighter']})
        upcoming = pd.DataFrame({'date':pd.to_datetime(['2027-01-01']),
            'fighter_red':['first fighter'], 'fighter_blue':['second fighter']})
        def calendar(frame):
            frame = frame.copy()
            frame['adjusted_td_landed_pm_red'] = frame.fighter_red.map({'First Fighter':3.})
            return frame
        with patch('ufc_betting.DataPipeline.dataframes.stats.StatsRepository.load_combined', return_value=pd.DataFrame()), \
             patch('ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.fight_time_feats.single_event_features', return_value=historical), \
             patch('ufc_betting.DataPipeline.FeatureEngineering.BuildFeatures.rolling_stats.apply_rolling_stats', side_effect=calendar):
            output = enrich_upcoming([upcoming])[0]
        self.assertEqual(output.fighter_red.iloc[0], 'first fighter')
        self.assertEqual(output.adjusted_td_landed_pm_red.iloc[0], 3.)

    def test_pages_only_render_saved_reports(self):
        root = Path(__file__).resolve().parents[1]
        for name in ('AI_Training_and_Testing','Backtest_Historic_Validation','Betting_Strategy',
                     'Event_Scaling','Live_Results','Upcoming_Picks','Vegas_Predictions'):
            text = (root / 'StreamlitPages/pages' / f'{name}.py').read_text(encoding='utf-8')
            for forbidden in ('simulate_saved_predictions(', 'run_configured_search(', 'run_inference(',
                              'opening_report()', 'closing_report(', 'scaled_live_figures('):
                self.assertNotIn(forbidden, text, name)
        upcoming = (root / 'StreamlitPages/pages/Upcoming_Picks.py').read_text()
        self.assertIn("st.selectbox('Risk tolerance'", upcoming)
        self.assertNotIn('Wager filters', upcoming)

    def test_plotly_reports_are_utf8_on_windows(self):
        import plotly.graph_objects as go
        import plotly.io as pio
        from ufc_betting.Frontend.reports import Export
        figure = go.Figure().update_layout(title='Model — flat ±0.02')
        path = Export(self.root).save(figure, 'Example', 'plotly')
        restored = pio.from_json(path.read_text(encoding='utf-8'))
        self.assertEqual(restored.layout.title.text, 'Model — flat ±0.02')


if __name__ == '__main__':
    unittest.main()
