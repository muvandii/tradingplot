"""TradingView-style Long/Short Position tools.

A :class:`Position` is a *model*: prices, timestamps, direction and the
derived risk/reward quantities.  :func:`render_position` turns a validated
position into Bokeh primitives on the price figure:

* a translucent **risk zone** (red) between entry and stop-loss,
* a translucent **reward zone** (green) between entry and take-profit,
* horizontal **entry / SL / TP lines** spanning entry candle -> exit candle,
* **price labels** and a direction box showing ``LONG · 1:2.00`` plus the
  entry and exit timestamps,
* a per-position hover readout on the zones.

Both zones always belong to the position's span (entry candle to exit
candle), and multiple overlapping positions render independently.

This module contains no backtesting logic -- see
:mod:`tradingplot.integration.backtesting` (milestone 4) for converting
``backtesting.py`` trade tables into positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from bokeh.models import ColumnDataSource, HoverTool, Label
from bokeh.plotting import figure

from .errors import DataValidationError
from .themes import Theme

TOOLTIP_PRICE_FORMAT = "0,0.00[0000]"
DEFAULT_ZONE_ALPHA = 0.18
DEFAULT_LINE_WIDTH = 1.2
DEFAULT_PRICE_FORMAT = "{:,.2f}"
MISSING = "—"


# ----------------------------------------------------------------------
# model
# ----------------------------------------------------------------------
def _coerce_timestamp(value, name: str) -> pd.Timestamp:
    """Parse *value* into a naive-UTC :class:`pandas.Timestamp`."""
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"{name} could not be parsed as a datetime (got {value!r}); pass a "
            "pandas.Timestamp, datetime, or 'YYYY-MM-DD [HH:MM]' string"
        ) from exc
    if pd.isna(timestamp):
        raise DataValidationError(f"{name} is missing (got {value!r})")
    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def _validate_price(value, name: str, *, required: bool = True) -> "float | None":
    if value is None:
        if required:
            raise DataValidationError(f"{name} is required (got None)")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise DataValidationError(f"{name} must be a number, got {value!r}")
    value = float(value)
    if not np.isfinite(value):
        raise DataValidationError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class Position:
    """A single long or short position with risk-management levels.

    For a **long** position: ``sl < entry < tp``.  For a **short** position:
    ``tp < entry < sl``.  Stop-loss and take-profit are optional
    independently, but must sit on the correct side of the entry when given.

    Attributes
    ----------
    direction:
        ``"long"`` or ``"short"``.
    entry_price:
        Entry price (required).
    sl, tp:
        Stop-loss and take-profit prices (optional).
    entry_time, exit_time:
        Position timestamps; the zones/lines span ``entry_time`` ->
        ``exit_time``.
    exit_price:
        Actual (or projected) exit price; optional.  When given, ``pnl``
        (per unit) and ``is_profitable`` are derived from it.
    label:
        Optional label overriding the direction text in the position box.
    """

    direction: str
    entry_price: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    sl: "float | None" = None
    tp: "float | None" = None
    exit_price: "float | None" = None
    label: "str | None" = None

    def __post_init__(self) -> None:
        direction = str(self.direction).strip().lower()
        if direction not in ("long", "short"):
            raise DataValidationError(
                f"direction must be 'long' or 'short', got {self.direction!r}"
            )
        entry = _validate_price(self.entry_price, "entry price")
        sl = _validate_price(self.sl, "stop-loss price", required=False)
        tp = _validate_price(self.tp, "take-profit price", required=False)
        exit_price = _validate_price(self.exit_price, "exit price", required=False)

        if sl is not None and sl == entry:
            raise DataValidationError("stop-loss price must differ from the entry price")
        if tp is not None and tp == entry:
            raise DataValidationError("take-profit price must differ from the entry price")

        if direction == "long":
            if sl is not None and sl > entry:
                raise DataValidationError(
                    f"long position: stop-loss ({sl:,.2f}) must be below the entry "
                    f"price ({entry:,.2f}); use direction='short' for a stop above entry"
                )
            if tp is not None and tp < entry:
                raise DataValidationError(
                    f"long position: take-profit ({tp:,.2f}) must be above the entry "
                    f"price ({entry:,.2f}); use direction='short' for a target below entry"
                )
        else:
            if sl is not None and sl < entry:
                raise DataValidationError(
                    f"short position: stop-loss ({sl:,.2f}) must be above the entry "
                    f"price ({entry:,.2f}); use direction='long' for a stop below entry"
                )
            if tp is not None and tp > entry:
                raise DataValidationError(
                    f"short position: take-profit ({tp:,.2f}) must be below the entry "
                    f"price ({entry:,.2f}); use direction='long' for a target above entry"
                )

        entry_time = _coerce_timestamp(self.entry_time, "entry_time")
        exit_time = _coerce_timestamp(self.exit_time, "exit_time")
        if entry_time >= exit_time:
            raise DataValidationError(
                f"exit_time ({exit_time}) must be after entry_time ({entry_time})"
            )

        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "entry_price", entry)
        object.__setattr__(self, "sl", sl)
        object.__setattr__(self, "tp", tp)
        object.__setattr__(self, "exit_price", exit_price)
        object.__setattr__(self, "entry_time", entry_time)
        object.__setattr__(self, "exit_time", exit_time)

    # ------------------------------------------------------------------
    # derived quantities
    # ------------------------------------------------------------------
    @property
    def risk(self) -> "float | None":
        """Per-unit risk: ``|entry - sl|`` (``None`` without a stop)."""
        return None if self.sl is None else abs(self.entry_price - self.sl)

    @property
    def reward(self) -> "float | None":
        """Per-unit reward: ``|tp - entry|`` (``None`` without a target)."""
        return None if self.tp is None else abs(self.tp - self.entry_price)

    @property
    def rr(self) -> "float | None":
        """Risk-to-reward ratio ``reward / risk`` (``None`` if undefined)."""
        if self.risk is None or self.reward is None:
            return None
        return self.reward / self.risk

    @property
    def pnl(self) -> "float | None":
        """Per-unit profit at ``exit_price`` (``None`` without an exit)."""
        if self.exit_price is None:
            return None
        if self.direction == "long":
            return self.exit_price - self.entry_price
        return self.entry_price - self.exit_price

    @property
    def is_profitable(self) -> "bool | None":
        """``True``/``False`` when ``exit_price`` is set, else ``None``."""
        pnl = self.pnl
        return None if pnl is None else pnl > 0

    @property
    def display_name(self) -> str:
        """Direction text used in the position box (respects ``label``)."""
        return self.label if self.label else self.direction.upper()

    def rr_text(self, price_format: str = DEFAULT_PRICE_FORMAT) -> str:
        """Human-readable risk-to-reward, e.g. ``1:2.00`` or ``—``."""
        rr = self.rr
        return f"1:{rr:.2f}" if rr is not None else MISSING

    def __repr__(self) -> str:
        levels = []
        if self.sl is not None:
            levels.append(f"sl={self.sl:,.2f}")
        if self.tp is not None:
            levels.append(f"tp={self.tp:,.2f}")
        return (
            f"Position({self.direction} entry={self.entry_price:,.2f} "
            f"{' '.join(levels)} {self.entry_time:%Y-%m-%d %H:%M} -> "
            f"{self.exit_time:%Y-%m-%d %H:%M})"
        )


# ----------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------
@dataclass
class PositionRender:
    """Handle for everything one position added to a figure."""

    position: Position
    source: ColumnDataSource
    zones: object = None
    lines: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    hover: "HoverTool | None" = None


def _validate_price_format(price_format: str, sample: float) -> str:
    try:
        price_format.format(sample)
    except (KeyError, IndexError, ValueError) as exc:
        raise ValueError(
            f"price_format {price_format!r} is not a valid format string "
            '(examples: "{:,.2f}", "{:.0f}")'
        ) from exc
    return price_format


def _format_price(value: "float | None", price_format: str) -> str:
    return MISSING if value is None else price_format.format(value)


def _zone_rows(
    position: Position,
    start: pd.Timestamp,
    end: pd.Timestamp,
    theme: Theme,
    price_format: str,
) -> tuple[dict, list[str]]:
    """Build the risk/reward rectangle rows for the zone data source."""
    entry = position.entry_price
    rows: dict[str, list] = {
        "left": [],
        "right": [],
        "top": [],
        "bottom": [],
        "fill_color": [],
        "zone": [],
    }
    if position.direction == "long":
        if position.sl is not None:  # risk zone below entry
            rows["left"].append(start)
            rows["right"].append(end)
            rows["top"].append(entry)
            rows["bottom"].append(position.sl)
            rows["fill_color"].append(theme.bear_color)
            rows["zone"].append("risk")
        if position.tp is not None:  # reward zone above entry
            rows["left"].append(start)
            rows["right"].append(end)
            rows["top"].append(position.tp)
            rows["bottom"].append(entry)
            rows["fill_color"].append(theme.bull_color)
            rows["zone"].append("reward")
    else:
        if position.sl is not None:  # risk zone above entry
            rows["left"].append(start)
            rows["right"].append(end)
            rows["top"].append(position.sl)
            rows["bottom"].append(entry)
            rows["fill_color"].append(theme.bear_color)
            rows["zone"].append("risk")
        if position.tp is not None:  # reward zone below entry
            rows["left"].append(start)
            rows["right"].append(end)
            rows["top"].append(entry)
            rows["bottom"].append(position.tp)
            rows["fill_color"].append(theme.bull_color)
            rows["zone"].append("reward")

    # Position-level info shared by every row, for the hover readout.
    rows["direction"] = [position.display_name] * len(rows["zone"])
    rows["entry_text"] = [_format_price(entry, price_format)] * len(rows["zone"])
    rows["sl_text"] = [_format_price(position.sl, price_format)] * len(rows["zone"])
    rows["tp_text"] = [_format_price(position.tp, price_format)] * len(rows["zone"])
    rows["rr_text"] = [position.rr_text(price_format)] * len(rows["zone"])
    rows["pnl_text"] = [
        _format_price(position.pnl, price_format)
        if position.pnl is not None
        else MISSING
    ] * len(rows["zone"])
    rows["entry_time_text"] = [f"{start:%Y-%m-%d %H:%M}"] * len(rows["zone"])
    rows["exit_time_text"] = [f"{end:%Y-%m-%d %H:%M}"] * len(rows["zone"])
    rows["exit_text"] = [_format_price(position.exit_price, price_format)] * len(rows["zone"])
    return rows, rows["zone"]


def _add_label(
    fig: figure,
    *,
    x,
    y,
    text: str,
    anchor: str,
    text_color: str,
    theme: Theme,
    border_color: "str | None" = None,
    font_size: str = "9px",
    x_offset: int = 0,
    y_offset: int = 0,
    multi_line: bool = False,
) -> Label:
    label = Label(
        x=x,
        y=y,
        x_units="data",
        y_units="data",
        anchor=anchor,
        text=text,
        text_align="left",
        text_font_size=font_size,
        text_line_height=1.15,
        text_color=text_color,
        background_fill_color=theme.background,
        background_fill_alpha=0.8,
        border_line_color=border_color or theme.grid,
        border_line_alpha=0.7,
        border_radius=3,
        padding=4,
        x_offset=x_offset,
        y_offset=y_offset,
    )
    if multi_line:
        label.text_align = "left"
    fig.add_layout(label)
    return label


def render_position(
    fig: figure,
    position: Position,
    *,
    theme: Theme,
    zone_alpha: float = DEFAULT_ZONE_ALPHA,
    line_width: float = DEFAULT_LINE_WIDTH,
    price_format: str = DEFAULT_PRICE_FORMAT,
    show_labels: bool = True,
    show_hover: bool = True,
) -> PositionRender:
    """Draw *position* onto the price *fig* and return a :class:`PositionRender`.

    Raises
    ------
    ValueError
        If ``zone_alpha``, ``line_width`` or ``price_format`` are invalid.
    """
    if not isinstance(position, Position):
        raise TypeError(
            f"position must be a tradingplot.Position, got {type(position).__name__}"
        )
    if not 0 < zone_alpha <= 1:
        raise ValueError(f"zone_alpha must be in (0, 1], got {zone_alpha!r}")
    if line_width <= 0:
        raise ValueError(f"line_width must be positive, got {line_width!r}")
    price_format = _validate_price_format(price_format, position.entry_price)

    start, end = position.entry_time, position.exit_time
    reward_color, risk_color = theme.bull_color, theme.bear_color
    render = PositionRender(position=position, source=ColumnDataSource())

    # ------------------------------------------------------------------
    # zones (risk / reward rectangles) with a per-position hover readout
    # ------------------------------------------------------------------
    rows, zones = _zone_rows(position, start, end, theme, price_format)
    if zones:
        render.source = ColumnDataSource(rows)
        render.zones = fig.quad(
            left="left",
            right="right",
            top="top",
            bottom="bottom",
            source=render.source,
            fill_color="fill_color",
            fill_alpha=zone_alpha,
            line_color=None,
        )
        if show_hover:
            render.hover = HoverTool(
                renderers=[render.zones],
                tooltips=[
                    ("Position", "@direction"),
                    ("Entry", "@entry_text"),
                    ("Stop", "@sl_text"),
                    ("Target", "@tp_text"),
                    ("R:R", "@rr_text"),
                    ("PnL (per unit)", "@pnl_text"),
                    ("Entry time", "@entry_time_text"),
                    ("Exit time", "@exit_time_text"),
                    ("Exit price", "@exit_text"),
                ],
            )
            fig.add_tools(render.hover)

    # ------------------------------------------------------------------
    # horizontal level lines spanning entry candle -> exit candle
    # ------------------------------------------------------------------
    def _level(price, color, dash):
        return fig.line(
            [start, end],
            [price, price],
            line_color=color,
            line_width=line_width,
            line_alpha=0.9,
            line_dash=dash,
            line_cap="round",
        )

    render.lines.append(_level(position.entry_price, theme.text, "solid"))
    if position.sl is not None:
        render.lines.append(_level(position.sl, risk_color, "dashed"))
    if position.tp is not None:
        render.lines.append(_level(position.tp, reward_color, "dashed"))
    if position.exit_price is not None:
        render.lines.append(_level(position.exit_price, theme.crosshair_color, "dotted"))

    # ------------------------------------------------------------------
    # labels: entry / SL / TP prices + direction box with R:R and times
    # ------------------------------------------------------------------
    if show_labels:
        above = position.direction == "long"
        entry_anchor = "bottom_left" if above else "top_left"
        level_anchor_right = "bottom_right" if above else "top_right"
        level_anchor_left = "bottom_left" if above else "top_left"

        render.labels.append(
            _add_label(
                fig,
                x=start,
                y=position.entry_price,
                text=_format_price(position.entry_price, price_format),
                anchor=entry_anchor,
                text_color=theme.text,
                theme=theme,
                border_color=theme.grid,
                x_offset=2,
            )
        )
        if position.sl is not None:
            render.labels.append(
                _add_label(
                    fig,
                    x=end,
                    y=position.sl,
                    text=f"SL {_format_price(position.sl, price_format)}",
                    anchor=level_anchor_right,
                    text_color=risk_color,
                    theme=theme,
                    border_color=risk_color,
                    x_offset=-2,
                )
            )
        if position.tp is not None:
            render.labels.append(
                _add_label(
                    fig,
                    x=end,
                    y=position.tp,
                    text=f"TP {_format_price(position.tp, price_format)}",
                    anchor=level_anchor_right,
                    text_color=reward_color,
                    theme=theme,
                    border_color=reward_color,
                    x_offset=-2,
                )
            )
        if position.exit_price is not None:
            render.labels.append(
                _add_label(
                    fig,
                    x=end,
                    y=position.exit_price,
                    text=f"Exit {_format_price(position.exit_price, price_format)}",
                    anchor=level_anchor_left,
                    text_color=theme.crosshair_color,
                    theme=theme,
                    border_color=theme.crosshair_color,
                )
            )

        # Direction box: pinned to the reward level (or entry when no TP),
        # on the side the position opens from.
        box_y = position.tp if position.tp is not None else position.entry_price
        box_anchor = "bottom_left" if above else "top_left"
        info = (
            f"{position.display_name} · {position.rr_text(price_format)}\n"
            f"{start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M}"
        )
        render.labels.append(
            _add_label(
                fig,
                x=start,
                y=box_y,
                text=info,
                anchor=box_anchor,
                text_color=reward_color,
                theme=theme,
                border_color=reward_color,
                multi_line=True,
                x_offset=2,
            )
        )

    return render
