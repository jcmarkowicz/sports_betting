"""Load the current report renderer even during a long-lived Cloud deployment."""
import hashlib
import importlib.util
import linecache
from pathlib import Path
import sys
from threading import RLock


_lock = RLock()


def get_renderer(path=None):
    path = Path(path or Path(__file__).with_name('bundle_reports.py')).resolve()
    source = path.read_bytes()
    version = hashlib.sha256(str(path).encode() + b'\0' + source).hexdigest()
    name = '_ufc_report_renderer_' + version
    with _lock:
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            # Do not reuse an old import or timestamp-based .pyc after checkout.
            linecache.cache.pop(str(path), None)
            exec(compile(source, str(path), 'exec'), module.__dict__)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        return module


def render_page(*args, **kwargs):
    return get_renderer().render_page(*args, **kwargs)


def registry(*args, **kwargs):
    return get_renderer().registry(*args, **kwargs)


def csv(*args, **kwargs):
    return get_renderer().csv(*args, **kwargs)
