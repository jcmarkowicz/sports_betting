"""Temporary paths for tests, logs, standalone audits and verification outputs."""
from pathlib import Path
import os
import tempfile

from .config import settings


def diagnostic_root():
    """Resolve lazily, including in notebooks with a previously imported config."""
    temporary = Path(os.getenv('RUNNER_TEMP') or tempfile.gettempdir())
    root = Path(os.getenv('SPORTS_BETTING_DIAGNOSTICS_DIR') or
                temporary / 'ufc_betting_diagnostics').expanduser().resolve()
    reports = settings.reports_dir.resolve()
    if root == reports or root.is_relative_to(reports):
        raise ValueError('Diagnostic outputs must be outside the reports directory')
    return root


def _scoped_path(parts):
    root = diagnostic_root()
    path = root.joinpath(*parts).resolve()
    if path != root and not path.is_relative_to(root):
        raise ValueError('Diagnostic path must stay inside the temporary diagnostics directory')
    return path


def diagnostic_dir(*parts):
    path = _scoped_path(parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def diagnostic_path(*parts):
    path = _scoped_path(parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def audit_path(original_path):
    """Mirror an audit's report-relative path under temporary storage."""
    original = Path(original_path).expanduser().resolve()
    for parent in (settings.reports_dir.resolve(), settings.project_root.resolve()):
        if original.is_relative_to(parent):
            return diagnostic_path('audits', original.relative_to(parent))
    return diagnostic_path('audits', original.name)
