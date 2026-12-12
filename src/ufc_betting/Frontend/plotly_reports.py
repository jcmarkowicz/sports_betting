"""Load saved report charts across Plotly versions without inherited themes."""
import json

import plotly.io as pio


def load_plotly_report(serialized):
    """Discard the saved theme before Plotly validates the figure schema.

    Plotly 6's default templates include Mapbox trace defaults that Plotly 7
    removed. Reports already use the page's own styling, so those defaults are
    unnecessary. Keep all actual traces, values, axes and annotations intact,
    and retain strict validation for the chart itself.
    """
    specification = json.loads(serialized)
    layout = specification.get('layout')
    if isinstance(layout, dict):
        layout.pop('template', None)
    for frame in specification.get('frames', []):
        layout = frame.get('layout')
        if isinstance(layout, dict):
            layout.pop('template', None)
    figure = pio.from_json(json.dumps(specification))
    figure.update_layout(template='none')
    return figure
