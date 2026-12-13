import importlib.util
from contextlib import contextmanager
from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from PIL import Image, UnidentifiedImageError
import plotly.graph_objects as go

from ufc_betting.Frontend.report_storage import pack_section

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'StreamlitPages'))
from report_loader import get_renderer


@contextmanager
def module_entry(name, value):
    """Replace one entry without undoing unrelated imports on context exit."""
    previous = sys.modules.get(name)
    sys.modules[name] = value
    try:
        yield
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


class RendererLoadingTests(unittest.TestCase):
    def test_live_plot_preserves_saved_slate_background(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            figure = go.Figure(go.Scatter(x=[1, 2], y=[500, 550]))
            figure.update_layout(plot_bgcolor='#1C2A3D', paper_bgcolor='#131C2C')
            path = bundle / 'chart.json'
            path.write_text(figure.to_json(), encoding='utf-8')
            item = pack_section(bundle, 'live', [dict(path=str(path), kind='plotly', title='Live chart')])[0]
            renderer = get_renderer()
            with patch.object(renderer.st, 'subheader'), patch.object(renderer.st, 'plotly_chart') as display:
                renderer.render_asset(bundle, item, section='live')
            saved = display.call_args.args[0]
            self.assertEqual(saved.layout.plot_bgcolor, '#1C2A3D')
            self.assertEqual(saved.layout.paper_bgcolor, '#131C2C')
            self.assertIsNone(display.call_args.kwargs['theme'])

    def test_ignores_stale_module_that_treats_archives_as_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            bundle = Path(temporary)
            path = bundle / 'plot.png'
            Image.new('RGB', (2, 2), 'white').save(path)
            item = pack_section(bundle, 'backtest', [dict(path=str(path), kind='image', title='Plot')])[0]
            stale = ModuleType('bundle_reports')
            stale.render_asset = lambda bundle, item: Image.open(bundle / item['path'])
            with module_entry('bundle_reports', stale):
                with self.assertRaises(UnidentifiedImageError):
                    stale.render_asset(bundle, item)
                renderer = get_renderer()
                self.assertIsNot(renderer, stale)
                with patch.object(renderer.st, 'subheader'), patch.object(renderer.st, 'image') as display:
                    renderer.render_asset(bundle, item)
                with Image.open(BytesIO(display.call_args.args[0])) as image:
                    self.assertEqual(image.format, 'PNG')
                    self.assertEqual(image.size, (2, 2))

    def test_source_change_bypasses_cached_import_and_same_timestamp_bytecode(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'renderer.py'
            path.write_text("VALUE = 'old'\n")
            stamp = path.stat()
            spec = importlib.util.spec_from_file_location('old_renderer', path)
            previous = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(previous)
            old = get_renderer(path)
            self.assertEqual(old.VALUE, 'old')
            path.write_text("VALUE = 'new'\n")
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            current = get_renderer(path)
            self.assertEqual(current.VALUE, 'new')
            self.assertEqual(old.VALUE, 'old')
            self.assertIs(current, get_renderer(path))


if __name__ == '__main__':
    unittest.main()
