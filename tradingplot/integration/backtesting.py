"""Native integration with `backtesting.py <https://github.com/kernc/backtesting.py>`_.

Converts ``stats["_trades"]`` DataFrames into tradingplot
:class:`~tradingplot.trades.Trade` objects ready for
:meth:`Chart.add_trades() <tradingplot.chart.Chart.add_trades>`.

Behavior notes
--------------

* **Direction** comes from the sign of ``Size`` (positive = long, negative
  = short); ``Size`` must be non-zero.
* **Times**: ``EntryTime`` / ``ExitTime`` columns are used when present and
  parseable; otherwise ``EntryBar`` / ``ExitBar`` integers are mapped onto
  *index* (the chart data's ``DatetimeIndex`` -- pass ``chart.data.index``
  or let :meth:`Chart.add_trades <tradingplot.chart.Chart.add_trades>` do
  it).  Note that bar indices refer to the time-sorted chart data.
* **Missing SL/TP**: the ``SL`` / ``TP`` columns are optional and NaN values
  are tolerated -- trades simply render without zones for the missing
  levels.  No assumption is made that SL/TP exist.
* **Open trades**: rows with a missing/NaN ``ExitBar`` (and no usable
  ``ExitTime``) are treated as open: ``exit_price`` is ``None`` and
  ``exit_time`` is projected to the last bar of *index* (or half a bar past
  the entry when the entry is the last bar).
* **Exit prices**: the actual ``ExitPrice`` is used for exit markers and
  per-unit PnL, never the target prices.
* Extra columns (``Commission``, ``Duration``, ``Tag``, indicator columns,
  ...) are ignored.

This module contains **no plotting logic**.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..errors import DataValidationError
from ..positions import Position
from ..trades import Trade
from ..utils.datetime import infer_bar_width_ms

REQUIRED_COLUMNS = ("size", "entry_price")

# expected (lowercased) column name -> canonical internal name
_COLUMN_ALIASES = {
    "size": "size",
    "entrybar": "entry_bar",
    "exitbar": "exit_bar",
    "entryprice": "entry_price",
    "exitprice": "exit_price",
    "sl": "sl",
    "tp": "tp",
    "pnl": "pnl",
    "returnpct": "return_pct",
    "entrytime": "entry_time",
    "exittime": "exit_time",
}


def _resolve_columns(trades: pd.DataFrame) -> dict[str, str]:
    """Map canonical names to the actual (case-insensitive) column names."""
    lowered = {str(column).strip().lower(): column for column in trades.columns}
    resolved: dict[str, str] = {}
    for expected, canonical in _COLUMN_ALIASES.items():
        if expected in lowered:
            resolved[canonical] = lowered[expected]
    missing = [name for name in REQUIRED_COLUMNS if name not in resolved]
    if missing:
        raise DataValidationError(
            f"trades DataFrame is missing required column(s) {missing}; expected a "
            "backtesting.py stats['_trades'] frame with at least Size and EntryPrice "
            f"(found columns {list(trades.columns)})"
        )
    return resolved


def _as_number(value, name: str, trade_number: int):
    """Return ``float(value)`` or ``None`` for missing/NaN values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"trade {trade_number}: {name} must be a number, got {value!r}"
        ) from exc
    return None if math.isnan(number) else number


def _as_bar(value, name: str, trade_number: int) -> "int | None":
    """Return an integer bar index or ``None`` for missing/NaN values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"trade {trade_number}: {name} must be an integer bar index, got {value!r}"
        ) from exc
    if math.isnan(number):
        return None
    if not float(number).is_integer():
        raise DataValidationError(
            f"trade {trade_number}: {name} must be an integer bar index, got {value!r}"
        )
    return int(number)


def _map_bar(bar, index: pd.DatetimeIndex, name: str, trade_number: int) -> pd.Timestamp:
    if not 0 <= bar < len(index):
        raise DataValidationError(
            f"trade {trade_number}: {name}={bar} is out of range; the chart data has "
            f"{len(index)} bars (0-{len(index) - 1})"
        )
    return pd.Timestamp(index[bar])


def _coerce_series_time(value, index, name: str, trade_number: int) -> "pd.Timestamp | None":
    """Parse a time-column value; ``None`` when missing/unparseable."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(timestamp):
        return None
    if timestamp.tz is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp


def trades_to_positions(trades, *, index: "pd.DatetimeIndex | None" = None) -> list[Trade]:
    """Convert a ``backtesting.py`` ``stats["_trades"]`` frame to trades.

    Parameters
    ----------
    trades:
        A :class:`pandas.DataFrame` as produced by ``stats["_trades"]`` (or
        any frame with compatible, case-insensitive columns: ``Size``,
        ``EntryBar``, ``EntryPrice`` required; ``ExitBar``, ``ExitPrice``,
        ``SL``, ``TP``, ``PnL``, ``ReturnPct``, ``EntryTime``, ``ExitTime``
        optional).
    index:
        The ``DatetimeIndex`` of the chart data, used to map ``EntryBar`` /
        ``ExitBar`` integers to timestamps when the time columns are absent.
        Required unless every row supplies usable ``EntryTime`` /
        ``ExitTime`` values.

    Returns
    -------
    list[Trade]
        One :class:`~tradingplot.trades.Trade` per row, in order.  An empty
        DataFrame yields an empty list (a backtest may simply have no
        trades).
    """
    if isinstance(trades, pd.DataFrame):
        frame = trades
    elif trades is None:
        raise TypeError(
            "trades must be a pandas DataFrame (backtesting.py stats['_trades']), "
            "got None"
        )
    else:
        try:
            frame = pd.DataFrame(trades)
        except Exception as exc:
            raise TypeError(
                f"trades must be a pandas DataFrame (backtesting.py stats['_trades']), "
                f"got {type(trades).__name__}"
            ) from exc

    if frame.empty:
        return []

    columns = _resolve_columns(frame)
    half_bar = None

    result: list[Trade] = []
    for row_number, row in enumerate(frame.itertuples(index=False, name=None), start=1):
        series = dict(zip(frame.columns, row))

        size_value = _as_number(series[columns["size"]], "Size", row_number)
        if size_value is None or size_value == 0:
            raise DataValidationError(
                f"trade {row_number}: Size must be a non-zero number "
                f"(got {series[columns['size']]!r}); the sign of Size determines the "
                "trade direction"
            )
        size = int(size_value)

        entry_price = _as_number(series[columns["entry_price"]], "EntryPrice", row_number)
        if entry_price is None:
            raise DataValidationError(
                f"trade {row_number}: EntryPrice is missing"
            )

        sl = _as_number(series[columns["sl"]], "SL", row_number) if "sl" in columns else None
        tp = _as_number(series[columns["tp"]], "TP", row_number) if "tp" in columns else None
        exit_price = (
            _as_number(series[columns["exit_price"]], "ExitPrice", row_number)
            if "exit_price" in columns
            else None
        )
        pnl = _as_number(series[columns["pnl"]], "PnL", row_number) if "pnl" in columns else None
        return_pct = (
            _as_number(series[columns["return_pct"]], "ReturnPct", row_number)
            if "return_pct" in columns
            else None
        )

        entry_bar = (
            _as_bar(series[columns["entry_bar"]], "EntryBar", row_number)
            if "entry_bar" in columns
            else None
        )
        exit_bar = (
            _as_bar(series[columns["exit_bar"]], "ExitBar", row_number)
            if "exit_bar" in columns
            else None
        )

        entry_time = _coerce_series_time(
            series[columns["entry_time"]], None, "EntryTime", row_number
        ) if "entry_time" in columns else None
        exit_time = _coerce_series_time(
            series[columns["exit_time"]], None, "ExitTime", row_number
        ) if "exit_time" in columns else None

        needs_index = entry_time is None or exit_time is None
        if needs_index and index is None:
            raise DataValidationError(
                "mapping bar indices requires the chart data's DatetimeIndex; call "
                "chart.add_trades(trades) or pass index=chart.data.index"
            )
        if index is not None and half_bar is None:
            half_bar = pd.Timedelta(milliseconds=infer_bar_width_ms(index) / 2.0)

        if entry_time is None:
            if entry_bar is None:
                raise DataValidationError(
                    f"trade {row_number}: neither a usable EntryTime nor an EntryBar "
                    "was provided to place the trade on the time axis"
                )
            entry_time = _map_bar(entry_bar, index, "EntryBar", row_number)

        is_open = exit_bar is None and exit_time is None
        if exit_time is None:
            if exit_bar is not None:
                if exit_bar < entry_bar:
                    raise DataValidationError(
                        f"trade {row_number}: ExitBar ({exit_bar}) is before EntryBar "
                        f"({entry_bar})"
                    )
                exit_time = _map_bar(exit_bar, index, "ExitBar", row_number)
            else:
                # Open trade: project the exit to the end of the chart data.
                if pd.Timestamp(index[-1]) > entry_time:
                    exit_time = pd.Timestamp(index[-1])
                else:
                    exit_time = entry_time + half_bar

        # Same-bar entries/exits (EntryBar == ExitBar) would produce
        # zero-width zones; extend them half a bar so they stay visible.
        if exit_time <= entry_time:
            if half_bar is None:
                raise DataValidationError(
                    f"trade {row_number}: exit_time equals entry_time and no chart "
                    "index was provided to disambiguate the zero-span trade"
                )
            exit_time = entry_time + half_bar

        direction = "long" if size > 0 else "short"
        try:
            position = Position(
                direction=direction,
                entry_price=entry_price,
                sl=sl,
                tp=tp,
                entry_time=entry_time,
                exit_time=exit_time,
                exit_price=exit_price,
                label=f"Trade #{row_number}",
                size=abs(size_value),
            )
        except DataValidationError as exc:
            raise DataValidationError(f"trade {row_number}: {exc}") from exc

        result.append(
            Trade(
                position=position,
                size=size,
                number=row_number,
                pnl=pnl,
                return_pct=return_pct,
                is_open=is_open,
            )
        )
    return result
