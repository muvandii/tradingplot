"""Annotation rendering: signals, levels, trendlines, rectangles, Fibonacci,
FVGs, BOS/CHoCH and text.

Every annotation is drawn explicitly from user-supplied coordinates -- the
package visualizes structures, it does not guess them (the one exception is
:func:`find_fvgs`, a mechanical three-candle imbalance detector).  All
functions here take concrete values (timestamps, floats) so they are
reusable without a :class:`~tradingplot.chart.Chart` instance; the
``Chart.add_*`` methods handle time resolution, validation and legend
wiring, and return :class:`Annotation` handles.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from bokeh.models import ColumnDataSource, HoverTool, Label, Span
from bokeh.plotting import figure

from .errors import DataValidationError
from .themes import Theme
from .utils.datetime import ensure_datetime_index
from .utils.validation import validate_alpha, validate_line_style, validate_positive_number

FIB_LEVELS = (0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0)
FIB_COLOR = "#e0b040"
PRICE_FORMAT = "0,0.00[0000]"


@dataclass
class Annotation:
    """Handle returned by the ``Chart.add_*`` annotation methods.

    Attributes
    ----------
    kind:
        Annotation type (``"signal"``, ``"trendline"``, ``"fvg"``, ...).
    label:
        The annotation's label, when it has one.
    renderers:
        Bokeh glyph renderers (may be empty for layout-only annotations
        such as infinite level lines).
    layouts:
        Bokeh layout models (``Span``, ``Label``).
    data:
        Optional payload -- e.g. the resolved Fibonacci level prices.
    """

    kind: str
    label: "str | None" = None
    renderers: list = field(default_factory=list)
    layouts: list = field(default_factory=list)
    data: "dict | None" = None


def _validate_alpha_01(value, name: str) -> float:
    return validate_alpha(value, name=name)


def _validate_width_px(value, name: str) -> float:
    return validate_positive_number(value, name=name)


def _check_price_format(price_format: str, sample: float) -> str:
    try:
        price_format.format(sample)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"price_format {price_format!r} is not a valid format string "
            '(examples: "{:,.2f}", "{:.0f}")'
        ) from exc
    return price_format


def _format_price(value: float, price_format: str) -> str:
    return price_format.format(value)


def _format_time(value) -> str:
    return f"{pd.Timestamp(value):%Y-%m-%d %H:%M}"


# ----------------------------------------------------------------------
# point markers (signals, single markers)
# ----------------------------------------------------------------------
def render_point_markers(
    fig: figure,
    times,
    prices,
    texts,
    *,
    theme: Theme,
    color: str,
    marker_shape: str = "circle",
    size: int = 9,
    alpha: float = 0.95,
    hover_label: str = "Marker",
    show_hover: bool = True,
):
    """Draw one marker per ``(time, price, text)`` triplet; share one hover."""
    _validate_alpha_01(alpha, "alpha")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    if not (len(times) == len(prices) == len(texts)):
        raise DataValidationError("times, prices and texts must have the same length")

    source = ColumnDataSource(
        {
            "x": list(times),
            "y": [float(price) for price in prices],
            "label": list(texts),
            "marker": [marker_shape] * len(times),
            "color": [color] * len(times),
            "time_text": [_format_time(time) for time in times],
        }
    )
    renderer = fig.scatter(
        "x",
        "y",
        source=source,
        marker="marker",
        color="color",
        size=size,
        fill_alpha=alpha,
        line_color=theme.background,
        line_width=1,
    )
    hover = None
    if show_hover and len(times):
        hover = HoverTool(
            renderers=[renderer],
            tooltips=[
                (hover_label, "@label"),
                ("Price", "@y{" + PRICE_FORMAT + "}"),
                ("Time", "@time_text"),
            ],
        )
        fig.add_tools(hover)
    return renderer, hover, source


# ----------------------------------------------------------------------
# infinite horizontal level (support / resistance)
# ----------------------------------------------------------------------
def render_level_span(fig: figure, price: float, *, color: str, style: str, width: float, alpha: float) -> Span:
    """Infinite horizontal line at *price* (spans the whole x-axis)."""
    validate_line_style(style)
    _validate_alpha_01(alpha, "alpha")
    validate_positive_number(width, name="width")
    span = Span(
        location=float(price),
        dimension="width",
        line_color=color,
        line_width=width,
        line_alpha=alpha,
        line_dash=style,
    )
    fig.add_layout(span)
    return span


def render_level_label(fig: figure, x, price: float, text: str, *, theme: Theme, color: str, position: str) -> Label:
    """Label for a level line, pinned to the left or right chart edge."""
    if position == "right":
        anchor, offset = "bottom_right", -4
    elif position == "left":
        anchor, offset = "bottom_left", 4
    else:
        raise ValueError(f"position must be 'left' or 'right', got {position!r}")
    label = Label(
        x=x,
        y=float(price),
        x_units="data",
        y_units="data",
        anchor=anchor,
        x_offset=offset,
        text=text,
        text_font_size="9px",
        text_color=color,
        text_align="left",
        background_fill_color=theme.background,
        background_fill_alpha=0.75,
        border_line_color=color,
        border_line_alpha=0.6,
        border_radius=3,
        padding=3,
    )
    fig.add_layout(label)
    return label


# ----------------------------------------------------------------------
# trendlines
# ----------------------------------------------------------------------
def render_trendline(
    fig: figure,
    x0,
    y0: float,
    x1,
    y1: float,
    *,
    theme: Theme,
    color: str,
    style: str,
    width: float,
    alpha: float,
    label: str,
    show_hover: bool = True,
):
    """Line segment (or extended ray) between two points, with hover."""
    validate_line_style(style)
    _validate_alpha_01(alpha, "alpha")
    validate_positive_number(width, name="width")
    source = ColumnDataSource(
        {
            "x": [x0, x1],
            "y": [float(y0), float(y1)],
            "label": [label, label],
            "price_text": [_format_price(float(y0), PRICE_FORMAT), _format_price(float(y1), PRICE_FORMAT)],
            "time_text": [_format_time(x0), _format_time(x1)],
        }
    )
    renderer = fig.line(
        "x",
        "y",
        source=source,
        line_color=color,
        line_width=width,
        line_alpha=alpha,
        line_dash=style,
        line_cap="round",
    )
    hover = None
    if show_hover:
        hover = HoverTool(
            renderers=[renderer],
            tooltips=[("Trendline", "@label"), ("Price", "@price_text"), ("Time", "@time_text")],
        )
        fig.add_tools(hover)
    return renderer, hover


def extend_trendline(t0, p0: float, t1, p1: float, x_target) -> float:
    """Price of the trendline at *x_target*, from two anchor points."""
    t0_ns = pd.Timestamp(t0).value
    t1_ns = pd.Timestamp(t1).value
    target_ns = pd.Timestamp(x_target).value
    if t1_ns == t0_ns:
        raise DataValidationError("trendline start and end must have different times")
    slope = (p1 - p0) / (t1_ns - t0_ns)
    return float(p0 + slope * (target_ns - t0_ns))


# ----------------------------------------------------------------------
# rectangles / zones (also used for FVGs)
# ----------------------------------------------------------------------
def render_rectangle(
    fig: figure,
    left,
    right,
    top: float,
    bottom: float,
    *,
    theme: Theme,
    fill_color: str,
    fill_alpha: float,
    line_color: str,
    line_alpha: float,
    line_width: float,
    label: str,
    show_hover: bool = True,
    hover_kind: str = "Zone",
    direction_text: "str | None" = None,
):
    """Filled rectangle from *left*/*right* times to *top*/*bottom* prices."""
    _validate_alpha_01(fill_alpha, "fill_alpha")
    _validate_alpha_01(line_alpha, "line_alpha")
    validate_positive_number(line_width, name="line_width")
    source = ColumnDataSource(
        {
            "left": [left],
            "right": [right],
            "top": [float(top)],
            "bottom": [float(bottom)],
            "label": [label],
            "top_text": [_format_price(float(top), PRICE_FORMAT)],
            "bottom_text": [_format_price(float(bottom), PRICE_FORMAT)],
            "left_text": [_format_time(left)],
            "right_text": [_format_time(right)],
            "direction": [direction_text if direction_text is not None else ""],
        }
    )
    renderer = fig.quad(
        left="left",
        right="right",
        top="top",
        bottom="bottom",
        source=source,
        fill_color=fill_color,
        fill_alpha=fill_alpha,
        line_color=line_color,
        line_alpha=line_alpha,
        line_width=line_width,
    )
    hover = None
    if show_hover:
        tooltips = [
            (hover_kind, "@label"),
            ("Top", "@top_text"),
            ("Bottom", "@bottom_text"),
            ("From", "@left_text"),
            ("To", "@right_text"),
        ]
        if direction_text is not None:
            tooltips.insert(1, ("Direction", "@direction"))
        hover = HoverTool(renderers=[renderer], tooltips=tooltips)
        fig.add_tools(hover)
    return renderer, hover


# ----------------------------------------------------------------------
# Fibonacci retracement
# ----------------------------------------------------------------------
def render_fibonacci(
    fig: figure,
    t1,
    p1: float,
    t2,
    p2: float,
    *,
    theme: Theme,
    levels,
    color: str,
    style: str,
    width: float,
    alpha: float,
    extend: str,
    price_format: str,
    show_labels: bool,
    first_time,
    last_time,
):
    """Horizontal Fibonacci retracement levels for the swing *p1 -> p2*.

    Level prices follow the retracement convention: ``0`` sits at the swing
    end (``p2``) and ``1`` at the swing start (``p1``).
    """
    validate_line_style(style)
    _validate_alpha_01(alpha, "alpha")
    validate_positive_number(width, name="width")
    price_format = _check_price_format(price_format, float(p1))
    if extend not in ("none", "right", "both"):
        raise ValueError(f"extend must be 'none', 'right' or 'both', got {extend!r}")

    levels = tuple(float(level) for level in levels)
    if not levels or any(level < 0 or level > 1 for level in levels):
        raise ValueError(f"levels must be fractions in [0, 1], got {levels!r}")

    if extend == "none":
        x_start, x_end = t1, t2
    elif extend == "right":
        x_start = t1
        x_end = max(pd.Timestamp(t2), pd.Timestamp(last_time))
    else:  # both
        x_start = min(pd.Timestamp(t1), pd.Timestamp(first_time))
        x_end = max(pd.Timestamp(t2), pd.Timestamp(last_time))

    renderers, layouts = [], []
    resolved: dict[str, float] = {}
    for level in levels:
        price = float(p2 + level * (p1 - p2))
        resolved[f"{level:g}"] = price
        source = ColumnDataSource(
            {"x": [x_start, x_end], "y": [price, price]}
        )
        renderers.append(
            fig.line(
                "x",
                "y",
                source=source,
                line_color=color,
                line_width=width,
                line_alpha=alpha,
                line_dash=style,
                line_cap="round",
            )
        )
        if show_labels:
            label = Label(
                x=x_end,
                y=price,
                x_units="data",
                y_units="data",
                anchor="bottom_right",
                x_offset=-2,
                text=f"{level:g} · {_format_price(price, price_format)}",
                text_font_size="9px",
                text_color=color,
                background_fill_color=theme.background,
                background_fill_alpha=0.75,
                border_line_color=color,
                border_line_alpha=0.5,
                border_radius=3,
                padding=2,
            )
            fig.add_layout(label)
            layouts.append(label)
    return renderers, layouts, resolved


# ----------------------------------------------------------------------
# BOS / CHoCH structure breaks
# ----------------------------------------------------------------------
def render_structure_break(
    fig: figure,
    x0,
    y0: float,
    x1,
    y1: float,
    *,
    theme: Theme,
    color: str,
    style: str,
    width: float,
    alpha: float,
    label: str,
    direction: str,
    marker: bool,
    marker_size: int = 7,
    show_hover: bool = True,
):
    """Line from a structure point to its break, plus label and break marker."""
    validate_line_style(style)
    _validate_alpha_01(alpha, "alpha")
    validate_positive_number(width, name="width")

    renderers, layouts = [], []
    source = ColumnDataSource(
        {
            "x": [x0, x1],
            "y": [float(y0), float(y1)],
            "label": [label, label],
            "direction": [direction, direction],
            "price_text": [_format_price(float(y0), PRICE_FORMAT), _format_price(float(y1), PRICE_FORMAT)],
            "time_text": [_format_time(x0), _format_time(x1)],
        }
    )
    renderers.append(
        fig.line(
            "x",
            "y",
            source=source,
            line_color=color,
            line_width=width,
            line_alpha=alpha,
            line_dash=style,
            line_cap="round",
        )
    )
    hover = None
    if show_hover:
        hover = HoverTool(
            renderers=[renderers[0]],
            tooltips=[("Type", "@label"), ("Direction", "@direction"), ("Price", "@price_text"), ("Time", "@time_text")],
        )
        fig.add_tools(hover)

    if marker:
        marker_source = ColumnDataSource(
            {
                "x": [x1],
                "y": [float(y1)],
                "label": [label],
                "marker": ["circle"],
                "color": [color],
                "time_text": [_format_time(x1)],
            }
        )
        renderers.append(
            fig.scatter(
                "x",
                "y",
                source=marker_source,
                marker="marker",
                color="color",
                size=marker_size,
                fill_alpha=alpha,
                line_color=theme.background,
                line_width=1,
            )
        )

    # Label above the break for bullish structures, below for bearish.
    bullish = direction == "bullish"
    text = Label(
        x=x1,
        y=float(y1),
        x_units="data",
        y_units="data",
        anchor="bottom_left" if bullish else "top_left",
        y_offset=4 if bullish else -4,
        x_offset=2,
        text=label,
        text_font_size="10px",
        text_font_style="bold",
        text_color=color,
    )
    fig.add_layout(text)
    layouts.append(text)
    return renderers, layouts, hover


# ----------------------------------------------------------------------
# text annotations
# ----------------------------------------------------------------------
def render_text(
    fig: figure,
    x,
    y: float,
    text: str,
    *,
    color: str,
    size: int = 10,
    anchor: str = "center_center",
    align: str = "center",
    x_offset: int = 0,
    y_offset: int = 0,
    font_style: str = "normal",
    background_color: "str | None" = None,
    background_alpha: float = 0.7,
    border_color: "str | None" = None,
) -> Label:
    """Plain text at data coordinates *x, y*."""
    from .utils.validation import ANCHORS

    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {ANCHORS}, got {anchor!r}")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size!r}")
    if background_color is not None:
        _validate_alpha_01(background_alpha, "background_alpha")
    label = Label(
        x=x,
        y=float(y),
        x_units="data",
        y_units="data",
        anchor=anchor,
        x_offset=x_offset,
        y_offset=y_offset,
        text=str(text),
        text_font_size=f"{int(size)}px",
        text_font_style=font_style,
        text_color=color,
        text_align=align,
        background_fill_color=background_color,
        background_fill_alpha=background_alpha if background_color is not None else 0.0,
        border_line_color=border_color,
        border_line_alpha=0.6 if border_color is not None else 0.0,
        border_radius=3,
        padding=3 if background_color is not None else 0,
    )
    fig.add_layout(label)
    return label


# ----------------------------------------------------------------------
# FVG detection (mechanical, three-candle imbalance)
# ----------------------------------------------------------------------
def find_fvgs(data, *, min_gap_pct: float = 0.0) -> list[dict]:
    """Detect three-candle Fair Value Gaps in OHLCV *data*.

    A **bullish** FVG exists at bar ``i`` when ``low[i] > high[i-2]`` (an
    upward imbalance); the zone spans ``high[i-2]`` -> ``low[i]``.  A
    **bearish** FVG exists when ``high[i] < low[i-2]``; the zone spans
    ``high[i]`` -> ``low[i-2]``.  Zones are anchored to the middle candle
    (``i - 1``) and extend to the end of the data -- gap *filling* is not
    tracked.

    Parameters
    ----------
    data:
        OHLCV :class:`pandas.DataFrame` (same input rules as
        :class:`~tradingplot.Chart`).
    min_gap_pct:
        Minimum gap size as a percentage of the gap midpoint price; use it
        to skip negligible imbalances.

    Returns
    -------
    list[dict]
        One dict per gap with ``direction`` (``"bullish"``/``"bearish"``),
        ``top``, ``bottom``, ``gap_pct``, ``bar`` (middle-candle position),
        ``start_time`` and ``end_time``, in chronological order.
    """
    if min_gap_pct < 0:
        raise ValueError(f"min_gap_pct must be >= 0, got {min_gap_pct!r}")
    frame = ensure_datetime_index(data.copy(deep=True))
    lowered = {str(column).strip().lower(): column for column in frame.columns}
    missing = [name for name in ("high", "low") if name not in lowered]
    if missing:
        raise DataValidationError(f"data is missing required column(s) {missing} for FVG detection")
    if not pd.api.types.is_numeric_dtype(frame[lowered["high"]].dtype):
        frame[lowered["high"]] = pd.to_numeric(frame[lowered["high"]], errors="raise")
    if not pd.api.types.is_numeric_dtype(frame[lowered["low"]].dtype):
        frame[lowered["low"]] = pd.to_numeric(frame[lowered["low"]], errors="raise")

    high = frame[lowered["high"]].to_numpy(dtype="float64")
    low = frame[lowered["low"]].to_numpy(dtype="float64")
    index = frame.index

    gaps: list[dict] = []
    for i in range(2, len(frame)):
        if low[i] > high[i - 2]:
            direction, top, bottom = "bullish", float(low[i]), float(high[i - 2])
        elif high[i] < low[i - 2]:
            direction, top, bottom = "bearish", float(low[i - 2]), float(high[i])
        else:
            continue
        midpoint = (top + bottom) / 2.0
        gap_pct = (top - bottom) / midpoint * 100.0 if midpoint != 0 else np.inf
        if gap_pct < min_gap_pct:
            continue
        gaps.append(
            {
                "direction": direction,
                "top": top,
                "bottom": bottom,
                "gap_pct": float(gap_pct),
                "bar": i - 1,
                "start_time": pd.Timestamp(index[i - 1]),
                "end_time": pd.Timestamp(index[-1]),
            }
        )
    return gaps
