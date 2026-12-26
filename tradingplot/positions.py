"""TradingView-style Long/Short Position tools.

A :class:`Position` is a *model*: prices, timestamps, direction, optional
size and the derived risk/reward quantities (percentages and account-
currency amounts).  :func:`render_position` turns a validated position into
Bokeh primitives on the price figure, replicating the TradingView drawing
tool:

* a green translucent **take-profit zone** (entry -> TP vertically, entry
  candle -> exit candle horizontally) labeled with the potential profit and
  percentage reward,
* a red translucent **stop-loss zone** (entry -> SL, same span) labeled
  with the potential loss and percentage risk,
* a distinct **entry line** separating the zones and showing the entry
  price,
* a **position information panel** (LONG/SHORT, R:R, entry, SL, TP,
  potential profit/loss, realized PnL when available, timestamps),
* SL/TP price labels at the exit edge and a distinct **exit marker** with
  the actual exit price.

Planned TP/SL levels are always preserved; an exit between them keeps the
planned levels and marks the actual exit separately.  Positions without
SL/TP simply omit the missing zone.  Multiple overlapping positions render
independently.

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
from .utils.validation import validate_alpha, validate_line_style, validate_positive_number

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
    size:
        Position size in units (always positive); optional.  When given,
        the potential profit/loss amounts are expressed in account currency
        (``size * price distance``) instead of price units.
    """

    direction: str
    entry_price: float
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    sl: "float | None" = None
    tp: "float | None" = None
    exit_price: "float | None" = None
    label: "str | None" = None
    size: "float | None" = None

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
        if self.size is not None:
            if isinstance(self.size, bool) or not isinstance(
                self.size, (int, float, np.integer, np.floating)
            ):
                raise DataValidationError(
                    f"size must be a positive number of units, got {self.size!r}"
                )
            size = float(self.size)
            if not np.isfinite(size) or size <= 0:
                raise DataValidationError(
                    f"size must be a positive number of units, got {self.size!r}"
                )
            object.__setattr__(self, "size", size)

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

    # ------------------------------------------------------------------
    # percentage and account-currency amounts
    # ------------------------------------------------------------------
    @property
    def reward_pct(self) -> "float | None":
        """Reward as a percentage of the entry price (``None`` without TP)."""
        if self.reward is None:
            return None
        return 100.0 * self.reward / self.entry_price

    @property
    def risk_pct(self) -> "float | None":
        """Risk as a percentage of the entry price (``None`` without SL)."""
        if self.risk is None:
            return None
        return 100.0 * self.risk / self.entry_price

    @property
    def reward_amount(self) -> "float | None":
        """Potential profit in account currency (``size * reward``).

        ``None`` when either the size or the take-profit is unknown; in that
        case displays fall back to price units (:attr:`reward`).
        """
        if self.size is None or self.reward is None:
            return None
        return self.size * self.reward

    @property
    def risk_amount(self) -> "float | None":
        """Potential loss in account currency (``size * risk``).

        ``None`` when either the size or the stop-loss is unknown; in that
        case displays fall back to price units (:attr:`risk`).
        """
        if self.size is None or self.risk is None:
            return None
        return self.size * self.risk

    @property
    def pnl_amount(self) -> "float | None":
        """Realized PnL in account currency (``size * pnl``).

        ``None`` without an exit price or a size.
        """
        if self.size is None or self.pnl is None:
            return None
        return self.size * self.pnl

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
    markers: list = field(default_factory=list)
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


def _signed(value: float, price_format: str) -> str:
    """Format *value* with an explicit sign (``+12.00`` / ``-3.50``)."""
    sign = "+" if value >= 0 else "-"
    return f"{sign}{price_format.format(abs(value))}"


def potential_text(position: Position, kind: str, price_format: str) -> "str | None":
    """Potential profit / loss text, e.g. ``+20.00 (+0.82%)``.

    Amounts are in account currency (``size * distance``) when the position
    has a size, otherwise in price units.  ``kind`` is ``"profit"`` (reward,
    shown positive) or ``"loss"`` (risk, shown negative).  ``None`` when the
    corresponding level is missing.
    """
    if kind == "profit":
        amount = (
            position.reward_amount if position.reward_amount is not None else position.reward
        )
        pct = position.reward_pct
        sign = "+"
    elif kind == "loss":
        amount = position.risk_amount if position.risk_amount is not None else position.risk
        pct = position.risk_pct
        sign = "-"
    else:
        raise ValueError(f"kind must be 'profit' or 'loss', got {kind!r}")
    if amount is None:
        return None
    text = f"{sign}{price_format.format(abs(amount))}"
    if pct is not None:
        text += f" ({sign}{abs(pct):.2f}%)"
    return text


def realized_pnl_text(position: Position, price_format: str) -> "str | None":
    """Realized PnL text, per unit and (when sized) in account currency."""
    if position.pnl is None:
        return None
    text = _signed(position.pnl, price_format)
    if position.pnl_amount is not None:
        text += f" ({_signed(position.pnl_amount, price_format)})"
    return text


def position_info_lines(position: Position, *, price_format: str = DEFAULT_PRICE_FORMAT) -> list[str]:
    """The position information panel's lines (LONG/SHORT, levels, PnL...)."""
    lines = [f"{position.display_name} · {position.rr_text(price_format)}"]
    lines.append(f"Entry {_format_price(position.entry_price, price_format)}")
    lines.append(f"SL {_format_price(position.sl, price_format)}")
    lines.append(f"TP {_format_price(position.tp, price_format)}")
    profit = potential_text(position, "profit", price_format)
    if profit is not None:
        lines.append(f"Profit {profit}")
    loss = potential_text(position, "loss", price_format)
    if loss is not None:
        lines.append(f"Loss {loss}")
    pnl = realized_pnl_text(position, price_format)
    if pnl is not None:
        lines.append(f"PnL {pnl}")
    lines.append(f"{position.entry_time:%Y-%m-%d %H:%M} → {position.exit_time:%Y-%m-%d %H:%M}")
    return lines


def _zone_rows(
    position: Position,
    start: pd.Timestamp,
    end: pd.Timestamp,
    theme: Theme,
    price_format: str,
    tp_alpha: float,
    sl_alpha: float,
    tp_border_color: str,
    sl_border_color: str,
) -> tuple[dict, list[str]]:
    """Build the risk/reward rectangle rows for the zone data source.

    Row order: SL (risk) zone first, TP (reward) zone second, for both
    directions.  Fill alphas and border colors are per-row columns so the
    two zones can be styled independently.
    """
    entry = position.entry_price
    rows: dict[str, list] = {
        "left": [],
        "right": [],
        "top": [],
        "bottom": [],
        "fill_color": [],
        "fill_alpha": [],
        "line_color": [],
        "zone": [],
    }
    if position.direction == "long":
        zone_specs = [
            ("risk", entry, position.sl, theme.bear_color, sl_alpha, sl_border_color),
            ("reward", entry, position.tp, theme.bull_color, tp_alpha, tp_border_color),
        ]
    else:
        zone_specs = [
            ("risk", entry, position.sl, theme.bear_color, sl_alpha, sl_border_color),
            ("reward", entry, position.tp, theme.bull_color, tp_alpha, tp_border_color),
        ]
    for zone, entry_price, level, color, alpha, border in zone_specs:
        if level is None:
            continue
        rows["left"].append(start)
        rows["right"].append(end)
        rows["top"].append(max(entry_price, level))
        rows["bottom"].append(min(entry_price, level))
        rows["fill_color"].append(color)
        rows["fill_alpha"].append(float(alpha))
        rows["line_color"].append(border)
        rows["zone"].append(zone)

    # Position-level info shared by every row, for the hover readout.
    count = len(rows["zone"])
    rows["direction"] = [position.display_name] * count
    rows["entry_text"] = [_format_price(entry, price_format)] * count
    rows["sl_text"] = [_format_price(position.sl, price_format)] * count
    rows["tp_text"] = [_format_price(position.tp, price_format)] * count
    rows["rr_text"] = [position.rr_text(price_format)] * count
    rows["profit_text"] = [potential_text(position, "profit", price_format) or MISSING] * count
    rows["loss_text"] = [potential_text(position, "loss", price_format) or MISSING] * count
    rows["pnl_text"] = [realized_pnl_text(position, price_format) or MISSING] * count
    rows["entry_time_text"] = [f"{start:%Y-%m-%d %H:%M}"] * count
    rows["exit_time_text"] = [f"{end:%Y-%m-%d %H:%M}"] * count
    rows["exit_text"] = [_format_price(position.exit_price, price_format)] * count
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
    bordered: bool = True,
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
        border_line_color=(border_color or theme.grid) if bordered else None,
        border_line_alpha=0.7 if bordered else 0.0,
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
    tp_alpha: "float | None" = None,
    sl_alpha: "float | None" = None,
    tp_border_color: "str | None" = None,
    sl_border_color: "str | None" = None,
    border_width: float = 1.0,
    entry_line_color: "str | None" = None,
    entry_line_style: str = "solid",
    entry_line_width: float = 1.5,
    line_width: float = DEFAULT_LINE_WIDTH,
    price_format: str = DEFAULT_PRICE_FORMAT,
    show_labels: bool = True,
    show_zone_labels: "bool | None" = None,
    show_info_box: "bool | None" = None,
    show_exit_marker: "bool | None" = None,
    show_hover: bool = True,
) -> PositionRender:
    """Draw a TradingView-style position tool onto the price *fig*.

    The tool consists of:

    * a green translucent **take-profit zone** (entry -> TP vertically,
      entry candle -> exit candle horizontally) labeled with the potential
      profit in account currency (``size * distance``) or price units, plus
      the percentage reward;
    * a red translucent **stop-loss zone** (entry -> SL, same horizontal
      span) labeled with the potential loss and percentage risk;
    * a distinct **entry line** separating the zones, showing the entry
      price;
    * a **position information panel** (LONG/SHORT, R:R, entry, SL, TP,
      potential profit/loss, realized PnL when available, timestamps);
    * SL/TP price labels at the exit edge and an **exit marker** with the
      actual exit price when the position has exited.

    Planned TP/SL levels are always preserved at their original prices; an
    exit between them is marked separately with the actual exit price.

    Parameters
    ----------
    zone_alpha:
        Default zone fill opacity for both zones.
    tp_alpha, sl_alpha:
        Per-zone opacity overrides (default: *zone_alpha*).
    tp_border_color, sl_border_color:
        Zone border colors (default: the theme's bull / bear colors).
    border_width:
        Zone border width in pixels.
    entry_line_color, entry_line_style, entry_line_width:
        Entry line styling (default: theme text color, solid, 1.5 px).
    line_width:
        Width of the SL/TP dashed level lines.
    price_format:
        ``str.format`` template for price labels.
    show_labels:
        Master switch for all textual layers.
    show_zone_labels:
        Potential profit/loss labels inside the zones (default: *show_labels*).
    show_info_box:
        The position information panel (default: *show_labels*).
    show_exit_marker:
        The exit marker + exit price label (default: *show_labels*, and
        only drawn when ``exit_price`` is known).
    show_hover:
        Attach the per-position zone hover tool.

    Raises
    ------
    ValueError
        If any opacity, width or ``price_format`` is invalid.
    """
    if not isinstance(position, Position):
        raise TypeError(
            f"position must be a tradingplot.Position, got {type(position).__name__}"
        )
    zone_alpha = validate_alpha(zone_alpha, name="zone_alpha")
    tp_alpha = zone_alpha if tp_alpha is None else validate_alpha(tp_alpha, name="tp_alpha")
    sl_alpha = zone_alpha if sl_alpha is None else validate_alpha(sl_alpha, name="sl_alpha")
    validate_positive_number(border_width, name="border_width")
    validate_positive_number(entry_line_width, name="entry_line_width")
    entry_line_style = validate_line_style(entry_line_style)
    validate_positive_number(line_width, name="line_width")
    price_format = _validate_price_format(price_format, position.entry_price)
    if show_zone_labels is None:
        show_zone_labels = show_labels
    if show_info_box is None:
        show_info_box = show_labels
    if show_exit_marker is None:
        show_exit_marker = show_labels

    start, end = position.entry_time, position.exit_time
    reward_color, risk_color = theme.bull_color, theme.bear_color
    tp_border = tp_border_color or reward_color
    sl_border = sl_border_color or risk_color
    entry_color = entry_line_color or theme.text
    render = PositionRender(position=position, source=ColumnDataSource())

    # ------------------------------------------------------------------
    # take-profit (green) and stop-loss (red) zones, entry -> exit
    # ------------------------------------------------------------------
    rows, zones = _zone_rows(
        position,
        start,
        end,
        theme,
        price_format,
        tp_alpha=tp_alpha,
        sl_alpha=sl_alpha,
        tp_border_color=tp_border,
        sl_border_color=sl_border,
    )
    if zones:
        render.source = ColumnDataSource(rows)
        render.zones = fig.quad(
            left="left",
            right="right",
            top="top",
            bottom="bottom",
            source=render.source,
            fill_color="fill_color",
            fill_alpha="fill_alpha",
            line_color="line_color",
            line_alpha=0.8,
            line_width=border_width,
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
                    ("Profit", "@profit_text"),
                    ("Loss", "@loss_text"),
                    ("PnL", "@pnl_text"),
                    ("Entry time", "@entry_time_text"),
                    ("Exit time", "@exit_time_text"),
                    ("Exit price", "@exit_text"),
                ],
            )
            fig.add_tools(render.hover)

    # ------------------------------------------------------------------
    # level lines: entry (distinct), SL, TP; dotted actual-exit level
    # ------------------------------------------------------------------
    def _level(price, color, dash, width):
        return fig.line(
            [start, end],
            [price, price],
            line_color=color,
            line_width=width,
            line_alpha=0.9,
            line_dash=dash,
            line_cap="round",
        )

    # The entry line separates the two zones: solid and slightly heavier.
    render.lines.append(_level(position.entry_price, entry_color, entry_line_style, entry_line_width))
    if position.sl is not None:
        render.lines.append(_level(position.sl, risk_color, "dashed", line_width))
    if position.tp is not None:
        render.lines.append(_level(position.tp, reward_color, "dashed", line_width))
    if position.exit_price is not None:
        render.lines.append(_level(position.exit_price, theme.crosshair_color, "dotted", line_width))

    # ------------------------------------------------------------------
    # labels: prices at the level lines, profit/loss inside the zones,
    # position information panel, exit marker + label
    # ------------------------------------------------------------------
    is_long = position.direction == "long"
    level_anchor_left = "bottom_left" if is_long else "top_left"
    if show_labels:
        # Entry price label sits on the SL side of the entry line so the
        # information panel can own the TP side.
        entry_anchor = "top_left" if is_long else "bottom_left"
        level_anchor_right = "bottom_right" if is_long else "top_right"

        render.labels.append(
            _add_label(
                fig,
                x=start,
                y=position.entry_price,
                text=_format_price(position.entry_price, price_format),
                anchor=entry_anchor,
                text_color=entry_color,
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

    # Potential profit / loss labels inside their respective zones, pinned
    # to the exit edge ("Target ... " in the green zone, "Stop ..." in red).
    if show_zone_labels:
        if position.tp is not None:
            zone_above = position.tp > position.entry_price
            render.labels.append(
                _add_label(
                    fig,
                    x=end,
                    y=position.tp,
                    text=f"Target {potential_text(position, 'profit', price_format)}",
                    anchor="top_right" if zone_above else "bottom_right",
                    text_color=reward_color,
                    theme=theme,
                    border_color=None,
                    bordered=False,
                    x_offset=-3,
                    y_offset=-2 if zone_above else 2,
                )
            )
        if position.sl is not None:
            zone_below = position.sl < position.entry_price
            render.labels.append(
                _add_label(
                    fig,
                    x=end,
                    y=position.sl,
                    text=f"Stop {potential_text(position, 'loss', price_format)}",
                    anchor="bottom_right" if zone_below else "top_right",
                    text_color=risk_color,
                    theme=theme,
                    border_color=None,
                    bordered=False,
                    x_offset=-3,
                    y_offset=2 if zone_below else -2,
                )
            )

    # Position information panel: direction, R:R, levels, potential
    # profit/loss, realized PnL, timestamps.
    if show_info_box:
        info = "\n".join(position_info_lines(position, price_format=price_format))
        box_anchor = "bottom_left" if is_long else "top_left"
        render.labels.append(
            _add_label(
                fig,
                x=start,
                y=position.entry_price,
                text=info,
                anchor=box_anchor,
                text_color=reward_color,
                theme=theme,
                border_color=reward_color,
                font_size="9px",
                x_offset=2,
            )
        )

    # Actual exit: distinct marker at (exit candle, exit price) plus label.
    # Planned TP/SL stay at their original levels, so an exit between them
    # remains visually distinguishable.
    if show_exit_marker and position.exit_price is not None:
        marker_source = ColumnDataSource(
            {
                "x": [end],
                "y": [position.exit_price],
                "label": [f"Exit {_format_price(position.exit_price, price_format)}"],
                "marker": ["circle"],
                "color": [theme.crosshair_color],
                "time_text": [f"{end:%Y-%m-%d %H:%M}"],
            }
        )
        render.markers.append(
            fig.scatter(
                "x",
                "y",
                source=marker_source,
                marker="marker",
                color="color",
                size=8,
                fill_alpha=0.9,
                line_color=theme.background,
                line_width=2,
            )
        )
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

    return render

