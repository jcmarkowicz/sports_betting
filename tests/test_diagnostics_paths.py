from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import ufc_betting.config as configuration
from ufc_betting import diagnostics
from ufc_betting.DataPipeline.utils.github_utils import PublicationBatch


class DiagnosticPathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def environment(self, **values):
        # Preserve unrelated empty Git config environment values on Windows.
        return patch.object(configuration.os, 'getenv',
                            side_effect=lambda name, default=None: values.get(name, default))

    def test_default_uses_system_temp_without_creating_outputs(self):
        with self.environment(), patch.object(diagnostics.tempfile, 'gettempdir', return_value=str(self.root)):
            path = configuration.settings.diagnostics_dir
        self.assertEqual(path, self.root / 'ufc_betting_diagnostics')
        self.assertFalse(path.exists())

    def test_ci_uses_runner_temp(self):
        with self.environment(RUNNER_TEMP=str(self.root / 'runner')):
            self.assertEqual(configuration.settings.diagnostics_dir,
                             self.root / 'runner/ufc_betting_diagnostics')

    def test_explicit_temporary_location_and_reports_guard(self):
        with self.environment(SPORTS_BETTING_DIAGNOSTICS_DIR=str(self.root / 'diagnostics')):
            self.assertEqual(configuration.settings.diagnostics_dir, self.root / 'diagnostics')
        with self.environment(SPORTS_BETTING_DIAGNOSTICS_DIR=str(configuration.settings.reports_dir / 'test')):
            with self.assertRaisesRegex(ValueError, 'outside the reports'):
                _ = configuration.settings.diagnostics_dir

    def test_scoped_paths_create_parents_and_refuse_escape(self):
        with patch.object(diagnostics, 'diagnostic_root', return_value=self.root / 'temporary'):
            path = diagnostics.diagnostic_path('tests', 'unit.log')
            self.assertTrue(path.parent.is_dir())
            self.assertFalse(path.exists())
            self.assertEqual(diagnostics.diagnostic_dir('smoke'), self.root / 'temporary/smoke')
            with self.assertRaisesRegex(ValueError, 'stay inside'):
                diagnostics.diagnostic_path('..', 'outside.log')

    def test_audits_mirror_their_run_without_changing_production_files(self):
        project = self.root / 'project'
        reports = project / 'reports'
        report = reports / 'model_predictions/run/predictions.csv'
        report.parent.mkdir(parents=True)
        report.write_text('unchanged predictions')
        with patch.object(diagnostics, 'settings', SimpleNamespace(reports_dir=reports, project_root=project)), \
             patch.object(diagnostics, 'diagnostic_root', return_value=self.root / 'temporary'):
            audit = diagnostics.audit_path(report.with_name('prediction_audit.csv'))
            audit.write_text('audit details')
            self.assertEqual(audit, self.root / 'temporary/audits/model_predictions/run/prediction_audit.csv')
            data_audit = diagnostics.audit_path(project / 'Data/location/event_audit.csv')
            self.assertEqual(data_audit, self.root / 'temporary/audits/Data/location/event_audit.csv')
        self.assertEqual(report.read_text(), 'unchanged predictions')
        self.assertFalse(report.with_name('prediction_audit.csv').exists())

    def test_default_publication_recovery_is_temporary_and_lazy(self):
        with patch('ufc_betting.DataPipeline.utils.github_utils.diagnostic_root',
                   return_value=self.root / 'temporary'), \
             patch('ufc_betting.DataPipeline.utils.github_utils.os.environ.get', return_value=None):
            batch = PublicationBatch()
        self.assertEqual(batch.recovery_path, self.root / 'temporary/publication/results-publication-recovery.zip')
        self.assertFalse(batch.recovery_path.parent.exists())


if __name__ == '__main__':
    unittest.main()
