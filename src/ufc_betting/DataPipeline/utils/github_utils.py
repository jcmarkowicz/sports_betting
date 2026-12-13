
import os 
import subprocess
import json
import time
import zipfile
from contextvars import ContextVar
from pathlib import Path

import numpy as np 
import pandas as pd

from pandas.api.types import is_float_dtype, is_integer_dtype
from ufc_betting.diagnostics import diagnostic_root


_publication = ContextVar("publication", default=None)


def _git(*args, check=True):
    result = subprocess.run(["git", *args], check=False, capture_output=True, text=True)
    if check and result.returncode:
        # CalledProcessError's traceback does not include captured Git diagnostics.
        print(result.stdout + result.stderr, end="", flush=True)
        result.check_returncode()
    return result


def push_with_retry(branch="main", delays=(5, 15, 30)):
    """Retry transient failures; reconcile clean, non-conflicting remote advances."""
    for attempt in range(len(delays) + 1):
        result = _git("push", "origin", f"HEAD:refs/heads/{branch}", check=False)
        print(result.stdout + result.stderr, end="", flush=True)
        if result.returncode == 0:
            return
        error = (result.stdout + result.stderr).lower()
        permanent = ("permission denied", "authentication failed", "403",
                     "protected branch", "rule violations", "pre-receive hook declined",
                     "repository not found", "gh001", "gh006", "gh013")
        if any(marker in error for marker in permanent):
            raise subprocess.CalledProcessError(result.returncode, result.args,
                                                result.stdout, result.stderr)

        # A server may accept the update and then lose the response. Fetch before
        # retrying so an already-published commit is treated as success.
        fetched = _git("fetch", "--no-tags", "origin", f"refs/heads/{branch}", check=False)
        if fetched.returncode == 0:
            if _git("merge-base", "--is-ancestor", "HEAD", "FETCH_HEAD", check=False).returncode == 0:
                return
            if _git("merge-base", "--is-ancestor", "FETCH_HEAD", "HEAD", check=False).returncode != 0:
                # Untracked downloads (e.g. the Chrome installer in CI) do not
                # make tracked changes unsafe to rebase. Git itself refuses to
                # overwrite an untracked file if the incoming tree collides.
                if _git("status", "--porcelain", "--untracked-files=no").stdout.strip():
                    raise RuntimeError("Remote advanced; refusing to rebase a dirty checkout.")
                rebased = _git("rebase", "FETCH_HEAD", check=False)
                if rebased.returncode:
                    _git("rebase", "--abort", check=False)
                    raise RuntimeError(f"Remote changes conflict with publication:\n{rebased.stdout}{rebased.stderr}")
        else:
            print(fetched.stdout + fetched.stderr, end="", flush=True)

        transient = ("(failed)", "internal server error", "remote failure", "502",
                     "503", "504", "timed out", "timeout", "connection reset",
                     "could not resolve host", "non-fast-forward", "fetch first")
        if attempt == len(delays) or not any(marker in error for marker in transient):
            raise subprocess.CalledProcessError(result.returncode, result.args,
                                                result.stdout, result.stderr)
        print(f"Retrying publication in {delays[attempt]} seconds", flush=True)
        time.sleep(delays[attempt])


class PublicationBatch:
    """Defer helper Git operations until explicit publication after computation.

    The context also covers helpers called by nested pipeline functions. Other
    callers retain immediate publication. Use a clean checkout for a batch.
    """

    def __init__(self, branch="main", recovery_path=None):
        self.branch = branch
        self.paths = set()
        self.computation_complete = False
        self.recovery_path = (recovery_path or os.environ.get("RESULTS_PUBLICATION_RECOVERY") or
                              diagnostic_root() / 'publication' / 'results-publication-recovery.zip')

    def __enter__(self):
        if _publication.get() is not None:
            raise RuntimeError("Nested publication batches are not supported")
        self.root = Path(_git("rev-parse", "--show-toplevel").stdout.strip()).resolve()
        self.base = _git("rev-parse", "HEAD").stdout.strip()
        changed = _git("status", "--porcelain", "--untracked-files=no").stdout.splitlines()
        if changed:
            paths = ', '.join(line[3:] for line in changed[:10])
            extra = f' (+{len(changed)-10} more)' if len(changed) > 10 else ''
            raise RuntimeError('Results publication requires a clean tracked checkout. '
                               f'Changed tracked paths: {paths}{extra}')
        self.token = _publication.set(self)
        return self

    def register(self, path, branch="main"):
        if branch != self.branch:
            raise ValueError("Cannot publish multiple branches in one batch")
        self.paths.add(Path(path).resolve().relative_to(self.root).as_posix())

    def publish(self, message="Update betting results"):
        self.computation_complete = True
        if not self.paths:
            return
        paths = sorted(self.paths)
        missing = [name for name in paths if not (self.root / name).exists()]
        if missing:
            tracked = set(_git("--literal-pathspecs", "ls-files", "-z", "--", *missing).stdout.split("\0"))
            # A newly generated file may be removed again during computation.
            # It has no Git change; real tracked deletions must still be staged.
            paths = [name for name in paths if name not in missing or name in tracked]
        if not paths:
            return
        _git("--literal-pathspecs", "add", "-A", "--", *paths)
        diff = _git("--literal-pathspecs", "diff", "--cached", "--quiet", "--", *paths, check=False)
        if diff.returncode == 0:
            return
        if diff.returncode != 1:
            raise subprocess.CalledProcessError(diff.returncode, diff.args, diff.stdout, diff.stderr)
        _git("-c", "user.name=github-actions[bot]",
             "-c", "user.email=github-actions[bot]@users.noreply.github.com",
             "--literal-pathspecs", "commit", "--only", "-m", message, "--", *paths)
        push_with_retry(self.branch)

    def __exit__(self, exc_type, exc, traceback):
        _publication.reset(self.token)
        if exc_type is not None and self.recovery_path:
            # Preserve exact generated files and deletion intentions even when
            # computation fails before a commit can be made.
            try:
                target = Path(self.recovery_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                deleted = []
                with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
                    for name in sorted(self.paths):
                        path = self.root / name
                        if path.is_file():
                            archive.write(path, f"files/{name}")
                        else:
                            deleted.append(name)
                    archive.writestr("manifest.json", json.dumps({
                        "base_commit": self.base, "branch": self.branch,
                        "paths": sorted(self.paths), "deleted": deleted,
                        "error": str(exc), "computation_complete": self.computation_complete,
                        "git_stdout": getattr(exc, "stdout", None),
                        "git_stderr": getattr(exc, "stderr", None),
                    }, indent=2))
                print(f"Saved publication recovery files to {target}", flush=True)
            except Exception as recovery_error:
                print(f"Could not save recovery files: {recovery_error}", flush=True)
        return False

"""
Subprocess library to run shell commands for git operations. 
"""

# Function to commit if changed
def commit_if_changed(df, file_path, msg, branch="main"):


    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if not numeric_changed(df, file_path):
        return

    df = df.reset_index(drop=True)
    df.index = range(len(df))
    df.to_csv(file_path, index=False)

    if (batch := _publication.get()) is not None:
        batch.register(file_path, branch)
        return

    subprocess.run(["git", "add", str(file_path)], check=True)

    result = subprocess.run(
    ["git", "diff", "--cached", "--quiet", str(file_path)]
)
    if result.returncode == 0:
        # No changes staged → skip commit
        return
    
    subprocess.run(
        ["git", "config", "--global", "user.name", "github-actions[bot]"],
        check=True,
    )
    subprocess.run(
        ["git", "config", "--global", "user.email", "github-actions[bot]@users.noreply.github.com"],
        check=True,
    )

    subprocess.run(["git", "commit", "-m", msg], check=True)

    push_with_retry(branch)


def numeric_changed(df_new, file_path, tol=2e-3):

    if not os.path.exists(file_path):
        return True

    df_old = pd.read_csv(file_path)

    if df_new.shape != df_old.shape:
        return True

    for col in df_new.columns:
        a = df_new[col]
        b = df_old[col]

        if is_float_dtype(a):
            if not np.allclose(a.to_numpy(), b.to_numpy(), atol=tol, rtol=0, equal_nan=True):
                return True

        elif is_integer_dtype(a):
            if not np.array_equal(a.to_numpy(), b.to_numpy()):
                return True

        else:
            if not a.equals(b):
                return True

    return False

def delete_and_commit(path, message):

    file_path = Path(path)

    if not file_path.exists():
        return

    # 1. Delete the file
    file_path.unlink(missing_ok=True)

    if (batch := _publication.get()) is not None:
        batch.register(file_path)
        return

    # 2. Stage the deletion (IMPORTANT)
    subprocess.run(["git", "rm", str(file_path)], check=False)

    # 3. Commit the deletion
    subprocess.run(["git", "commit", "-m", message], check=False)

    # 4. Push
    push_with_retry()


def commit_figure_if_changed(
    file_path: str | Path,
    message: str | None = None,
    branch: str = "main",
) -> bool:
    """Commit and push a saved figure when its file contents changed."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Figure does not exist: {file_path}")

    if (batch := _publication.get()) is not None:
        batch.register(file_path, branch)
        return True

    subprocess.run(["git", "add", str(file_path)], check=True)

    diff = subprocess.run(
        ["git", "diff", "--cached", "--quiet", "--", str(file_path)],
        check=False,
    )
    if diff.returncode == 0:
        return False
    if diff.returncode != 1:
        raise subprocess.CalledProcessError(diff.returncode, diff.args)

    subprocess.run(
        ["git", "config", "--global", "user.name", "github-actions[bot]"],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "config",
            "--global",
            "user.email",
            "github-actions[bot]@users.noreply.github.com",
        ],
        check=True,
    )

    commit_message = message or f"Updating {file_path.name}"
    subprocess.run(
        ["git", "commit", "-m", commit_message, "--", str(file_path)],
        check=True,
    )

    push_with_retry(branch)
    return True
