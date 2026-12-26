"""Candlestick glyph rendering.

Candles are drawn with two Bokeh primitives:

* ``segment`` for the high-low wick,
* ``vbar`` for the open-close body.

Per-candle colors live in the shared ``ColumnDataSource`` (columns
``body_color`` / ``wick_color``), which keeps the glyph layer dumb and makes
custom palettes possible without touching this module.
"""

from __future__ import annotations

from bokeh.models import HoverTool, ColumnDataSource
from bokeh.plotting import figure

# Numeral.js pattern: thousands separator, two decimals plus up to four
# optional decimals (trailing zeros stripped) so both FX and crypto scales
# read well without hardcoding an instrument-specific precision.
_PRICE_FORMAT = "0,0.00[0000]"


def render_candles(
    fig: figure,
    source: ColumnDataSource,
    *,
    bar_width: float,
    wick_width: float = 1.0,
):
    """Draw candle wicks and bodies onto *fig*.

    Parameters
    ----------
    fig:
        Target figure (x axis must be datetime-typed).
    source:
        Data source with ``datetime``, ``high``, ``low``, ``body_top``,
        ``body_bottom``, ``body_color`` and ``wick_color`` columns.
    bar_width:
        Candle body width in milliseconds (data units of a datetime axis).
    wick_width:
        Wick line width in pixels.

    Returns
    -------
    GlyphRenderer
        The candle body renderer.
    """
    if bar_width <= 0:
        raise ValueError(f"bar_width must be positive, got {bar_width}")

    # Wicks first so bodies paint on top of them.
    fig.segment(
        x0="datetime",
        y0="high",
        x1="datetime",
        y1="low",
        source=source,
        line_color="wick_color",
        line_width=wick_width,
    )
    return fig.vbar(
        x="datetime",
        top="body_top",
        bottom="body_bottom",
        width=bar_width,
        source=source,
        fill_color="body_color",
        line_color="body_color",
    )


def attach_candle_hover(fig: figure) -> HoverTool:
    """Attach a vertical-line hover tool showing OHLC values."""
    tooltips = [("Date", "@datetime{%F %H:%M}")]
    tooltips += [
        (name.capitalize(), f"@{name}{{{_PRICE_FORMAT}}}")
        for name in ("open", "high", "low", "close")
    ]
    hover = HoverTool(
        mode="vline",
        tooltips=tooltips,
        formatters={"@datetime": "datetime"},
    )
    fig.add_tools(hover)
    return hover
