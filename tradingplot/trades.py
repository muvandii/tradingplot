"""Trade model and entry/exit marker rendering.

A :class:`Trade` wraps a :class:`tradingplot.Position` plus the
backtesting-specific metadata that does not belong in the position model:
signed size, cash PnL, return percentage and open/closed status.

The backtesting integration builds on the position tools: each trade becomes
a ``Position`` (zones/lines) and additionally gets **entry/exit markers**
arrows/triangles at the traded prices, colored to distinguish profitable
from losing trades.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from bokeh.models import ColumnDataSource, HoverTool
from bokeh.plotting import figure

from .positions import MISSING, Position, render_position
from .themes import Theme

DEFAULT_PCT_FORMAT = "{:+.2f}%"

MARKER_ROLES: dict[str, dict] = {
    # role -> (bokeh marker, semantic color key)
    "entry_long": {"marker": "triangle", "color": "bull"},
    "entry_short": {"marker": "inverted_triangle", "color": "bear"},
    "exit_win": {"marker": "circle", "color": "bull"},
    "exit_loss": {"marker": "circle", "color": "bear"},
}


@dataclass(frozen=True)
class Trade:
    """One executed trade: a :class:`Position` plus trade metadata.

    Attributes
    ----------
    position:
        The underlying position model (prices, times, SL/TP, direction).
    size:
        Signed trade size; positive for long, negative for short.
    pnl:
        Cash PnL of the trade, when known (``None`` for open trades or
        data without a PnL column).
    return_pct:
        Return as a fraction (e.g. ``0.05`` for +5%), when known.
    number:
        1-based trade number, in the order supplied.
    is_open:
        ``True`` when the trade has no exit bar yet.
    """

    position: Position
    size: int
    number: int
    pnl: "float | None" = None
    return_pct: "float | None" = None
    is_open: bool = False

    @property
    def direction(self) -> str:
        """``"long"`` or ``"short"`` (derived from ``position``)."""
        return self.position.direction

    @property
    def is_profitable(self) -> "bool | None":
        """``True``/``False`` when the outcome is known, ``None`` otherwise.

        Prefers the cash ``pnl`` when available; falls back to comparing
        entry and exit prices.
        """
        if self.pnl is not None:
            return self.pnl > 0
        if self.is_open:
            return None
        return self.position.is_profitable


# ----------------------------------------------------------------------
# marker frame
# ----------------------------------------------------------------------
def build_marker_frame(
    trades,
    *,
    price_format: str = "{:,.2f}",
    pct_format: str = DEFAULT_PCT_FORMAT,
) -> pd.DataFrame:
    """Build the entry/exit marker rows for *trades*.

    One row per entry marker and one per (closed) exit marker; open trades
    get no exit marker because there is no exit price to mark.  The returned
    frame feeds :func:`render_trade_markers`.
    """
    rows: dict[str, list] = {
        "x": [],
        "y": [],
        "role": [],
        "marker": [],
        "kind": [],
        "direction": [],
        "price_text": [],
        "size_text": [],
        "pnl_text": [],
        "return_text": [],
        "time_text": [],
        "status": [],
    }

    for trade in trades:
        position = trade.position
        profitable = trade.is_profitable

        def _pnl_text():
            if trade.pnl is None:
                return MISSING
            return f"{price_format.format(trade.pnl)} ({pct_format.format(trade.pnl)})"

        def _return_text():
            return MISSING if trade.return_pct is None else pct_format.format(trade.return_pct * 100.0)

        # ---- entry marker --------------------------------------------
        rows["x"].append(position.entry_time)
        rows["y"].append(position.entry_price)
        rows["role"].append("entry_long" if position.direction == "long" else "entry_short")
        rows["marker"].append(
            MARKER_ROLES["entry_long" if position.direction == "long" else "entry_short"]["marker"]
        )
        rows["kind"].append("Entry")
        rows["direction"].append(position.display_name)
        rows["price_text"].append(price_format.format(position.entry_price))
        rows["size_text"].append(f"{trade.size:+d}")
        rows["pnl_text"].append(_pnl_text())
        rows["return_text"].append(_return_text())
        rows["time_text"].append(f"{position.entry_time:%Y-%m-%d %H:%M}")
        if trade.is_open:
            rows["status"].append("Open")
        elif profitable is None:
            rows["status"].append("")
        else:
            rows["status"].append("Win" if profitable else "Loss")

        # ---- exit marker (closed trades with a known exit price) -----
        if not trade.is_open and position.exit_price is not None:
            rows["x"].append(position.exit_time)
            rows["y"].append(position.exit_price)
            role = "exit_win" if profitable else "exit_loss"
            rows["role"].append(role)
            rows["marker"].append(MARKER_ROLES[role]["marker"])
            rows["kind"].append("Exit")
            rows["direction"].append(position.display_name)
            rows["price_text"].append(price_format.format(position.exit_price))
            rows["size_text"].append(f"{trade.size:+d}")
            rows["pnl_text"].append(_pnl_text())
            rows["return_text"].append(_return_text())
            rows["time_text"].append(f"{position.exit_time:%Y-%m-%d %H:%M}")
            rows["status"].append("Win" if profitable else "Loss")

    return pd.DataFrame(rows)


def render_trade_markers(
    fig: figure,
    frame: pd.DataFrame,
    *,
    theme: Theme,
    marker_size: int = 9,
):
    """Draw trade entry/exit markers onto *fig*.

    Marker colors follow the theme: entry markers are colored by direction
    (long = bull color, short = bear color); exit markers by outcome
    (profitable = bull color, losing = bear color).  All markers share one
    renderer and one hover tool, so large backtests stay light.

    Returns ``(source, renderer, hover)``.
    """
    if frame.empty:
        return None, None, None

    color_map = {
        role: theme.bull_color if spec["color"] == "bull" else theme.bear_color
        for role, spec in MARKER_ROLES.items()
    }
    source = ColumnDataSource(
        {**{column: frame[column].tolist() for column in frame.columns},
         "color": [color_map[role] for role in frame["role"]]}
    )
    renderer = fig.scatter(
        "x",
        "y",
        source=source,
        marker="marker",
        color="color",
        size=marker_size,
        line_color=theme.background,
        line_width=1,
        fill_alpha=0.95,
    )
    hover = HoverTool(
        renderers=[renderer],
        tooltips=[
            ("Action", "@kind"),
            ("Position", "@direction"),
            ("Price", "@price_text"),
            ("Size", "@size_text"),
            ("PnL", "@pnl_text"),
            ("Return", "@return_text"),
            ("Time", "@time_text"),
            ("Status", "@status"),
        ],
    )
    fig.add_tools(hover)
    return source, renderer, hover


# Re-exported for convenience so integration code and users can import both
# pieces of the trade pipeline from one module.
__all__ = [
    "Trade",
    "MARKER_ROLES",
    "build_marker_frame",
    "render_trade_markers",
    "render_position",
]
