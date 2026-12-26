"""Bokeh rendering for indicator outputs (overlays and indicator panels).

The renderer works on a **per-figure shared data source**: every indicator
added to a figure merges its output columns into that figure's single
``ColumnDataSource``.  This keeps hover readouts, legends and memory usage
 predictable as indicators stack up, and column-name collisions between
same-type indicators (two SMAs) are resolved by automatic renaming.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from bokeh.models import ColumnDataSource, HoverTool, Legend, LegendItem, Range1d, Span
from bokeh.plotting import figure

from .errors import DataValidationError
from .themes import Theme

PRICE_FORMAT = "0,0.00[0000]"
LINE_STYLES = ("solid", "dashed", "dotted", "dotdash", "dashdot")
HISTOGRAM_ALPHA = 0.6
PANEL_TOOLS = "pan,wheel_zoom,box_zoom,crosshair,reset"


def merge_columns(source: ColumnDataSource, frame: pd.DataFrame, mapping: dict) -> None:
    """Add mapped output columns from *frame* onto the figure's shared source."""
    data = dict(source.data)
    for original, mapped in mapping.items():
        data[mapped] = frame[original].to_numpy(dtype="float64")
    source.data = data


def validate_line_style(style: str) -> str:
    if style not in LINE_STYLES:
        raise ValueError(f"style must be one of {LINE_STYLES}, got {style!r}")
    return style


def render_indicator(
    fig: figure,
    source: ColumnDataSource,
    spec,
    *,
    mapping: dict,
    line_cols: "list[str]",
    colors: dict,
    line_width: float,
    line_style: str,
    alpha: float,
    bar_width: float,
    theme: Theme,
):
    """Draw one indicator result onto *fig*.

    ``mapping`` translates the indicator's output column names to the
    (possibly renamed) columns that exist on *source*.  Returns
    ``(renderers, legend_renderers)`` -- the legend list groups every glyph
    belonging to this indicator so one legend entry toggles them all.
    """
    hints = spec.hints
    validate_line_style(line_style)

    renderers: list = []
    legend_renderers: list = []
    band = hints.band
    primary = hints.primary or (line_cols[0] if line_cols else None)

    for column in line_cols:
        y = mapping[column]
        color = colors[column]
        is_band_edge = band is not None and column in band
        line_width_i = max(1.0, line_width * 0.7) if is_band_edge else line_width
        line_alpha = alpha * (0.8 if is_band_edge else 1.0)
        renderer = fig.line(
            x="datetime",
            y=y,
            source=source,
            line_color=color,
            line_width=line_width_i,
            line_alpha=line_alpha,
            line_dash=line_style,
            line_cap="round",
            line_join="round",
        )
        renderers.append(renderer)
        legend_renderers.append(renderer)

    if band is not None:
        upper, lower = band
        renderer = fig.varea(
            x="datetime",
            y1=mapping[lower],
            y2=mapping[upper],
            source=source,
            fill_color=colors[upper],
            fill_alpha=hints.band_alpha,
        )
        renderers.append(renderer)
        legend_renderers.append(renderer)

    if hints.histogram:
        y = mapping[hints.histogram]
        values = np.asarray(source.data[y], dtype="float64")
        color_column = f"{y}_color"
        data = dict(source.data)
        data[color_column] = np.where(values >= 0, theme.bull_color, theme.bear_color)
        source.data = data
        renderer = fig.vbar(
            x="datetime",
            top=y,
            bottom=0.0,
            width=bar_width,
            source=source,
            fill_color=color_column,
            fill_alpha=HISTOGRAM_ALPHA,
            line_color=None,
        )
        renderers.append(renderer)
        legend_renderers.append(renderer)

    for value, dash in hints.reference_lines:
        fig.add_layout(
            Span(
                location=float(value),
                dimension="width",
                line_color=theme.crosshair_color,
                line_alpha=0.55,
                line_dash=dash,
            )
        )

    return renderers, legend_renderers


# ----------------------------------------------------------------------
# hover helpers
# ----------------------------------------------------------------------
def hover_entries(mapping: dict, columns, labels) -> list:
    """Build ``(label, ``@column``)`` tooltip entries for indicator columns."""
    return [
        (label, f"@{mapping[column]}{{{PRICE_FORMAT}}}")
        for column, label in zip(columns, labels)
    ]


def extend_hover(hover: HoverTool, entries) -> None:
    """Append tooltip entries to an existing hover tool."""
    hover.tooltips = list(hover.tooltips) + list(entries)


def attach_panel_hover(fig: figure, entries) -> HoverTool:
    """Create the vertical-line hover tool for an indicator panel."""
    hover = HoverTool(
        mode="vline",
        tooltips=[("Date", "@datetime{%F %H:%M}")] + list(entries),
        formatters={"@datetime": "datetime"},
    )
    fig.add_tools(hover)
    return hover


# ----------------------------------------------------------------------
# legend helpers
# ----------------------------------------------------------------------
def add_legend_item(fig: figure, legend: "Legend | None", label: str, renderers) -> Legend:
    """Append *label* grouping *renderers* to the figure's legend, creating it
    on first use.  One entry per indicator; clicking toggles all its glyphs."""
    if legend is None:
        legend = Legend()
        fig.add_layout(legend)
    legend.items.append(LegendItem(label=label, renderers=list(renderers)))
    return legend


# ----------------------------------------------------------------------
# indicator panels
# ----------------------------------------------------------------------
def create_panel_figure(
    *,
    width: int,
    height: int,
    x_range,
    output_backend: str,
    y_label: "str | None" = None,
    y_range: "tuple[float, float] | None" = None,
) -> figure:
    """Create an indicator panel figure sharing the price chart's x-range."""
    fig = figure(
        width=width,
        height=height,
        x_range=x_range,
        x_axis_type="datetime",
        tools=PANEL_TOOLS,
        active_scroll="wheel_zoom",
        active_drag="pan",
        output_backend=output_backend,
    )
    if y_label:
        fig.yaxis.axis_label = y_label
    if y_range is not None:
        fig.y_range = Range1d(y_range[0], y_range[1])
    return fig


def check_hint_columns(spec, frame: pd.DataFrame, line_cols, histogram) -> None:
    """Fail with a helpful message when render hints reference missing columns."""
    missing = [column for column in line_cols if column not in frame.columns]
    if histogram is not None and histogram not in frame.columns:
        missing.append(histogram)
    if missing:
        raise DataValidationError(
            f"indicator {spec.name!r} render hints reference column(s) {missing} that its "
            f"function does not produce; the function returns {list(frame.columns)}"
        )
