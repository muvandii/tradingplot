"""Volume subplot rendering.

Volume bars reuse the per-candle ``body_color`` column, so bullish bars show
green volume and bearish bars red volume.  Scaling is independent of the
price panel because the volume is drawn in its own figure that only shares
the x-range with the candlestick chart.
"""

from __future__ import annotations

from bokeh.models import ColumnDataSource, HoverTool, NumeralTickFormatter
from bokeh.plotting import figure


def render_volume(
    fig: figure,
    source: ColumnDataSource,
    *,
    bar_width: float,
    alpha: float = 0.55,
):
    """Draw translucent volume bars onto *fig*.

    Parameters
    ----------
    fig:
        Target figure (x axis must be datetime-typed).
    source:
        Data source with ``datetime``, ``volume`` and ``body_color`` columns.
    bar_width:
        Bar width in milliseconds (same value as the candle bodies so the
        two panels align).
    alpha:
        Fill opacity of the bars.

    Returns
    -------
    GlyphRenderer
        The volume bar renderer.
    """
    if bar_width <= 0:
        raise ValueError(f"bar_width must be positive, got {bar_width}")
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    return fig.vbar(
        x="datetime",
        top="volume",
        bottom=0.0,
        width=bar_width,
        source=source,
        fill_color="body_color",
        fill_alpha=alpha,
        line_color=None,
    )


def attach_volume_hover(fig: figure) -> HoverTool:
    """Attach a vertical-line hover tool showing the volume value."""
    hover = HoverTool(
        mode="vline",
        tooltips=[("Date", "@datetime{%F %H:%M}"), ("Volume", "@volume{0.0 a}")],
        formatters={"@datetime": "datetime"},
    )
    fig.add_tools(hover)
    return hover


def style_volume_axis(fig: figure) -> None:
    """Compact human-readable volume tick labels (e.g. ``12.5k``)."""
    fig.yaxis.formatter = NumeralTickFormatter(format="0.0 a")
