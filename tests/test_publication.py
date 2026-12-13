"""Exercise publication with disposable Git repositories; never push to GitHub."""
import json
import io
import os
import runpy
from pathlib import Path
import subprocess
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
import zipfile
from contextlib import redirect_stdout

import pandas as pd

from ufc_betting.DataPipeline.utils import github_utils as github

PROJECT_IGNORE = Path(__file__).resolve().parents[1] / '.gitignore'


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.remote = root / "remote.git"
        self.repo = root / "work"
        self.repo.mkdir()
        self.old_cwd = Path.cwd()
        os.chdir(self.repo)
        self.addCleanup(os.chdir, self.old_cwd)
        self.git("init", "--bare", str(self.remote))
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.com")
        Path("old.csv").write_text("x\n1\n")
        Path("keep.txt").write_text("original")
        self.git("add", ".")
        self.git("commit", "-m", "initial")
        self.git("remote", "add", "origin", str(self.remote))
        self.git("push", "origin", "main")
        self.base = self.git("rev-parse", "HEAD").stdout.strip()

    def git(self, *args):
        result = subprocess.run(["git", *args], capture_output=True, text=True)
        if result.returncode:
            self.fail(f"git {args}: {result.stdout}{result.stderr}")
        return result

    def remote_head(self):
        return self.git("--git-dir", str(self.remote), "rev-parse", "main").stdout.strip()

    def test_batch_publishes_one_commit_with_only_registered_paths(self):
        with github.PublicationBatch() as batch:
            github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
            github.delete_and_commit("old.csv", "delete")
            Path("plot.png").write_bytes(b"image")
            github.commit_figure_if_changed("plot.png")
            Path("unrelated.txt").write_text("leave alone")
            self.git("add", "unrelated.txt")
            self.assertEqual(self.remote_head(), self.base)
            self.assertEqual(self.git("rev-parse", "HEAD").stdout.strip(), self.base)
            batch.publish()
        self.assertEqual(self.git("rev-list", "--count", f"{self.base}..HEAD").stdout.strip(), "1")
        self.assertEqual(self.remote_head(), self.git("rev-parse", "HEAD").stdout.strip())
        names = self.git("diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD").stdout.splitlines()
        self.assertEqual(set(names), {"new.csv", "old.csv", "plot.png"})
        self.assertEqual(self.git("diff", "--cached", "--name-only").stdout.strip(), "unrelated.txt")

    def test_calculation_failure_saves_outputs_without_publication(self):
        recovery = Path(self.temp.name) / "recovery.zip"
        with self.assertRaisesRegex(ValueError, "calculation"):
            with github.PublicationBatch(recovery_path=recovery):
                github.commit_if_changed(pd.DataFrame({"x": [3]}), "new.csv", "new")
                github.delete_and_commit("old.csv", "delete")
                raise ValueError("calculation failed")
        self.assertEqual(self.remote_head(), self.base)
        self.assertEqual(self.git("diff", "--cached", "--name-only").stdout, "")
        self.assertIsNone(github._publication.get())
        with zipfile.ZipFile(recovery) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["deleted"], ["old.csv"])
            self.assertFalse(manifest["computation_complete"])
            self.assertIn("files/new.csv", archive.namelist())

    def test_no_changes_skip_commit_and_push(self):
        with patch.object(github, "push_with_retry") as push:
            with github.PublicationBatch() as batch:
                github.commit_if_changed(pd.DataFrame({"x": [1]}), "old.csv", "same")
                github.commit_figure_if_changed("keep.txt")
                batch.publish()
            push.assert_not_called()

    def test_dirty_checkout_is_rejected_before_computation(self):
        Path("keep.txt").write_text("local edits")
        with self.assertRaisesRegex(RuntimeError, "clean tracked checkout.*keep.txt"):
            with github.PublicationBatch():
                self.fail("Should not enter batch")

    def test_live_bankroll_plot_is_publishable_with_repository_ignore_rules(self):
        Path('.gitignore').write_bytes(PROJECT_IGNORE.read_bytes())
        self.git('add', '.gitignore')
        self.git('commit', '-m', 'ignore generated reports')
        with github.PublicationBatch() as batch:
            path = Path('reports/images/plot_pngs/bankroll_returns_live.png')
            path.parent.mkdir(parents=True)
            path.write_bytes(b'generated live bankroll plot')
            github.commit_figure_if_changed(path)
            Path('reports/unrelated.csv').write_text('leave ignored')
            batch.publish()
        self.assertEqual(self.git('show', 'HEAD:' + path.as_posix()).stdout,
                         'generated live bankroll plot')
        self.git('check-ignore', 'reports/unrelated.csv')
        self.git('check-ignore', 'reports/images/plot_pngs/another_plot.png')
        self.assertEqual(self.remote_head(), self.git('rev-parse', 'HEAD').stdout.strip())

    def test_created_then_deleted_untracked_output_is_a_noop(self):
        with github.PublicationBatch() as batch:
            github.commit_if_changed(pd.DataFrame({'x': [2]}), 'temporary.csv', 'new')
            github.delete_and_commit('temporary.csv', 'remove')
            github.commit_if_changed(pd.DataFrame({'x': [3]}), 'new.csv', 'new')
            github.delete_and_commit('old.csv', 'remove tracked')
            batch.publish()
        self.assertEqual(self.git('diff-tree', '--no-commit-id', '--name-only', '-r', 'HEAD').stdout.splitlines(),
                         ['new.csv', 'old.csv'])
        self.assertFalse(Path('temporary.csv').exists())
        self.assertEqual(self.remote_head(), self.git('rev-parse', 'HEAD').stdout.strip())

    def test_only_created_then_deleted_outputs_skip_commit_and_push(self):
        with patch.object(github, 'push_with_retry') as push:
            with github.PublicationBatch() as batch:
                github.commit_if_changed(pd.DataFrame({'x': [2]}), 'temporary.csv', 'new')
                github.delete_and_commit('temporary.csv', 'remove')
                batch.publish()
            push.assert_not_called()
        self.assertEqual(self.git('rev-parse', 'HEAD').stdout.strip(), self.base)

    def test_staging_failure_logs_git_error_and_preserves_recovery(self):
        Path('.gitignore').write_text('private/\n')
        self.git('add', '.gitignore')
        self.git('commit', '-m', 'ignore private outputs')
        recovery = Path(self.temp.name) / 'recovery.zip'
        console = io.StringIO()
        with redirect_stdout(console), self.assertRaises(subprocess.CalledProcessError):
            with github.PublicationBatch(recovery_path=recovery) as batch:
                github.commit_if_changed(pd.DataFrame({'x': [2]}), 'private/output.csv', 'new')
                batch.publish()
        self.assertIn('ignored', console.getvalue())
        self.assertIn('private', console.getvalue())
        with zipfile.ZipFile(recovery) as archive:
            manifest = json.loads(archive.read('manifest.json'))
            self.assertIn('ignored', manifest['git_stderr'])
            self.assertTrue(manifest['computation_complete'])
            self.assertIn('files/private/output.csv', archive.namelist())

    def test_retry_transient_failure_then_success(self):
        original = github._git
        calls = []

        def flaky(*args, **kwargs):
            if args[0] == "push":
                calls.append(args)
                if len(calls) == 1:
                    return subprocess.CompletedProcess(["git", *args], 1, "", "[remote rejected] main -> main (failed)")
            return original(*args, **kwargs)

        with patch.object(github, "_git", side_effect=flaky), patch.object(github.time, "sleep") as sleep:
            with github.PublicationBatch() as batch:
                github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
                batch.publish()
        self.assertEqual(len(calls), 2)
        sleep.assert_called_once_with(5)
        self.assertNotEqual(self.remote_head(), self.base)

    def test_already_accepted_push_is_not_retried(self):
        original = github._git

        def lost_response(*args, **kwargs):
            result = original(*args, **kwargs)
            if args[0] == "push":
                return subprocess.CompletedProcess(result.args, 1, "", "[remote rejected] (failed)")
            return result

        with patch.object(github, "_git", side_effect=lost_response), patch.object(github.time, "sleep") as sleep:
            with github.PublicationBatch() as batch:
                github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
                batch.publish()
        sleep.assert_not_called()
        self.assertNotEqual(self.remote_head(), self.base)

    def test_exhausted_retries_preserve_complete_outputs(self):
        original = github._git
        recovery = Path(self.temp.name) / "recovery.zip"

        def reject(*args, **kwargs):
            if args[0] == "push":
                return subprocess.CompletedProcess(["git", *args], 1, "", "[remote rejected] (failed)")
            return original(*args, **kwargs)

        with patch.object(github, "_git", side_effect=reject), patch.object(github.time, "sleep") as sleep:
            with self.assertRaises(subprocess.CalledProcessError):
                with github.PublicationBatch(recovery_path=recovery) as batch:
                    github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
                    batch.publish()
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(self.remote_head(), self.base)
        with zipfile.ZipFile(recovery) as archive:
            self.assertTrue(json.loads(archive.read("manifest.json"))["computation_complete"])

    def test_permissions_fail_without_retry(self):
        failure = subprocess.CompletedProcess(["git", "push"], 1, "", "permission denied")
        with patch.object(github, "_git", return_value=failure) as git, patch.object(github.time, "sleep") as sleep:
            with self.assertRaises(subprocess.CalledProcessError):
                github.push_with_retry()
            self.assertEqual(git.call_count, 1)
            sleep.assert_not_called()

    def advance_remote(self, filename, content):
        other = Path(self.temp.name) / "other"
        self.git("clone", "--branch", "main", str(self.remote), str(other))
        self.git("-C", str(other), "config", "user.name", "Other")
        self.git("-C", str(other), "config", "user.email", "other@example.com")
        (other / filename).write_text(content)
        self.git("-C", str(other), "add", filename)
        self.git("-C", str(other), "commit", "-m", "concurrent update")
        self.git("-C", str(other), "push", "origin", "main")
        return self.remote_head()

    def test_remote_advance_is_rebased_without_losing_either_change(self):
        with patch.object(github.time, "sleep"):
            with github.PublicationBatch() as batch:
                Path("installer.deb").write_text("untracked download")
                github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
                remote_commit = self.advance_remote("other.txt", "other change")
                batch.publish()
        self.assertEqual(Path("other.txt").read_text(), "other change")
        self.assertEqual(Path("new.csv").read_text(), "x\n2\n")
        self.assertEqual(Path("installer.deb").read_text(), "untracked download")
        self.git("merge-base", "--is-ancestor", remote_commit, "HEAD")
        self.assertEqual(self.remote_head(), self.git("rev-parse", "HEAD").stdout.strip())

    def test_conflict_aborts_rebase_and_keeps_generated_files(self):
        with patch.object(github.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "conflict"):
                with github.PublicationBatch() as batch:
                    github.commit_if_changed(pd.DataFrame({"x": [2]}), "old.csv", "new")
                    remote_commit = self.advance_remote("old.csv", "x\n3\n")
                    batch.publish()
        self.assertEqual(self.remote_head(), remote_commit)
        self.assertEqual(Path("old.csv").read_text(), "x\n2\n")
        self.assertFalse(Path(".git/rebase-merge").exists())

    def test_immediate_callers_still_publish(self):
        # Avoid changing the machine's global Git identity in this compatibility test.
        original = subprocess.run

        def local_config(args, **kwargs):
            if args[:3] == ["git", "config", "--global"]:
                args = ["git", "config", "--local", *args[3:]]
            return original(args, **kwargs)

        with patch.object(github.subprocess, "run", side_effect=local_config):
            github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
        self.assertNotEqual(self.remote_head(), self.base)

    def test_results_entrypoint_batches_nested_helpers(self):
        # This tests orchestration, not Selenium/network scraping. Load the real
        # entrypoint with only the scraper-dependent import substituted.
        dependency = "ufc_betting.DataPipeline.dataset_workers.update_datasets"
        stub = ModuleType(dependency)
        stub.get_missing_stats = lambda *args: None
        script = Path(github.__file__).resolve().parents[2] / "Results/results_tracking.py"
        with patch.dict("sys.modules", {dependency: stub}):
            entrypoint = runpy.run_path(str(script))["main"]

        def generate():
            github.commit_if_changed(pd.DataFrame({"x": [2]}), "new.csv", "new")
            github.delete_and_commit("old.csv", "delete")
            self.assertEqual(self.remote_head(), self.base)

        def refresh(*, publication, root):
            self.assertTrue(Path('new.csv').is_file())
            path = self.repo / 'frontend_models/live.csv'
            path.parent.mkdir(parents=True)
            path.write_text('date\n2026-12-12\n')
            publication.register(path)
            self.assertEqual(self.remote_head(), self.base)

        with patch.dict(entrypoint.__globals__, {"_generate_results": generate, "refresh_live": refresh}):
            entrypoint()
        self.assertEqual(self.git("rev-list", "--count", f"{self.base}..HEAD").stdout.strip(), "1")
        self.assertEqual(self.remote_head(), self.git("rev-parse", "HEAD").stdout.strip())
        self.assertEqual(self.git('show', 'HEAD:frontend_models/live.csv').stdout.strip(), 'date\n2026-12-12')


if __name__ == "__main__":
    unittest.main()
