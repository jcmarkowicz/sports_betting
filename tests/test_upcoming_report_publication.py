"""The approved workflow publishes only the newly built upcoming report assets."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ufc_betting.Frontend.refresh_upcoming import refresh_upcoming
from ufc_betting.Frontend.registry import write_json


class UpcomingPublicationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def test_local_build_does_not_publish(self):
        with patch('ufc_betting.Frontend.build_reports.build',return_value=[]) as builder, \
             patch('ufc_betting.DataPipeline.utils.github_utils.PublicationBatch') as publication:
            refresh_upcoming(root=self.root)
        builder.assert_called_once_with(root=self.root,sections=['upcoming'])
        publication.assert_not_called()

    def test_publisher_registers_only_current_upcoming_outputs(self):
        bundle=self.root/'chosen'
        index=bundle/'reports/index.json'
        write_json(index,dict(sections=dict(upcoming=dict(items=[
            dict(path='reports/upcoming/new/000.csv'),dict(path='reports/upcoming/new/001.csv')]),
            training=dict(items=[dict(path='reports/training/old/000.png')]))))
        selection=dict(models=[dict(id='chosen',directory='chosen'),dict(id='other',directory='other')])
        outcome=[dict(model='chosen',rebuilt=True,removed=['reports/upcoming/old/unused.csv']),
                 dict(model='other',rebuilt=False)]
        with patch('ufc_betting.Frontend.build_reports.build',return_value=outcome), \
             patch('ufc_betting.Frontend.refresh_upcoming.load_registry',return_value=selection), \
             patch('ufc_betting.DataPipeline.utils.github_utils.PublicationBatch') as factory:
            refresh_upcoming(root=self.root,publish=True)
        publication=factory.return_value.__enter__.return_value
        paths={call.args[0] for call in publication.register.call_args_list}
        self.assertEqual(paths,{bundle/'reports/upcoming/new/000.csv',bundle/'reports/upcoming/new/001.csv',
                                bundle/'reports/upcoming/old/unused.csv',index,self.root/'last_build.json'})
        publication.publish.assert_called_once_with('Refresh selected upcoming model reports')

    def test_failed_build_does_not_publish(self):
        with patch('ufc_betting.Frontend.build_reports.build',side_effect=ValueError('Invalid inputs')), \
             patch('ufc_betting.DataPipeline.utils.github_utils.PublicationBatch') as factory:
            with self.assertRaisesRegex(ValueError,'Invalid inputs'):
                refresh_upcoming(root=self.root,publish=True)
        factory.return_value.__enter__.return_value.publish.assert_not_called()

    def test_workflow_order_and_preprocessor_version(self):
        project=Path(__file__).resolve().parents[1]
        text=(project/'.github/workflows/run_script.yml').read_text()
        self.assertLess(text.index('workflow_smoke scraping --check-browser'),text.index('python -m ufc_betting.DataPipeline.dataset_workers.build_datasets_github'))
        self.assertLess(text.index('python -m ufc_betting.DataPipeline.dataset_workers.build_datasets_github'),text.index('refresh_upcoming --publish'))
        self.assertIn('-c requirements-models.txt',text)
        self.assertIn('scikit-learn==1.9.0',(project/'requirements-models.txt').read_text())


if __name__ == '__main__':
    unittest.main()
