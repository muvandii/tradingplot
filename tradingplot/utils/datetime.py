"""Datetime helpers: index coercion and bar-width inference.

The package never assumes a particular timeframe or market session: the
candle width used for rendering is derived from the median spacing of the
actual timestamps supplied by the user.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..errors import DataValidationError

DATE_COLUMN_CANDIDATES = ("date", "datetime", "time", "timestamp", "ts")

# Fallback bar width (1 day) used when the timestamp spacing cannot be
# inferred, e.g. a single-row frame or fully duplicated timestamps.
_FALLBACK_BAR_WIDTH_MS = 86_400_000.0


def _as_naive_utc(index_like) -> pd.DatetimeIndex:
    """Return a naive-UTC :class:`pandas.DatetimeIndex`.

    Bokeh's datetime axis is happiest with naive timestamps, so timezone-aware
    input is converted to UTC and the timezone is dropped.  The wall-clock
    values shown on the chart are therefore UTC.
    """
    index = pd.DatetimeIndex(index_like)
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return *df* with a naive-UTC ``DatetimeIndex``.

    Accepts, in order of preference:

    1. A frame already indexed by a ``DatetimeIndex`` (timezone-aware indexes
       are converted to naive UTC).
    2. A frame with a datetime column named one of ``date``, ``datetime``,
       ``time``, ``timestamp`` or ``ts`` (case-insensitive).  The column is
       parsed, promoted to the index and dropped.
    3. A frame with exactly one column of ``datetime64`` dtype.

    A copy is always returned; the input frame is left untouched.

    Raises
    ------
    DataValidationError
        If no datetime information can be located, the candidate column is
        numeric (unix timestamps must be converted by the caller), or the
        values cannot be parsed.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")

    if isinstance(df.index, pd.DatetimeIndex):
        out = df.copy(deep=False)
        out.index = _as_naive_utc(df.index)
        return out

    lowered = {str(column).strip().lower(): column for column in df.columns}
    chosen = next((lowered[name] for name in DATE_COLUMN_CANDIDATES if name in lowered), None)

    if chosen is None:
        datetime_columns = [
            column
            for column in df.columns
            if pd.api.types.is_datetime64_any_dtype(df[column])
        ]
        if len(datetime_columns) == 1:
            chosen = datetime_columns[0]

    if chosen is None:
        raise DataValidationError(
            "data needs either a pandas DatetimeIndex or a datetime column named one of "
            f"{list(DATE_COLUMN_CANDIDATES)} (case-insensitive); found columns {list(df.columns)}"
        )

    column = df[chosen]
    if pd.api.types.is_numeric_dtype(column):
        raise DataValidationError(
            f"column {chosen!r} is numeric and cannot be used as a time axis automatically; "
            f"convert it first, e.g. df[{chosen!r}] = pd.to_datetime(df[{chosen!r}], unit='s')"
        )

    try:
        parsed = pd.to_datetime(column, errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"could not parse column {chosen!r} as datetimes: {exc}") from exc

    if getattr(parsed.dtype, "tz", None) is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)

    parsed_index = _as_naive_utc(pd.DatetimeIndex(parsed))
    if parsed_index.hasnans:
        raise DataValidationError(f"column {chosen!r} contains missing or unparseable datetimes")

    out = df.drop(columns=[chosen])
    out.index = parsed_index
    return out


def infer_bar_width_ms(index: pd.Index) -> float:
    """Infer the spacing between bars, in milliseconds.

    The median of the positive differences between consecutive timestamps is
    used so that weekends / session gaps do not inflate the candle width.

    Returns the fallback width (one day) when it cannot be inferred.
    """
    if len(index) < 2:
        return _FALLBACK_BAR_WIDTH_MS
    values = np.asarray(index, dtype="datetime64[ns]").astype("int64")  # nanoseconds
    diffs_ms = np.diff(values) / 1e6
    positive = diffs_ms[diffs_ms > 0]
    if positive.size == 0:
        return _FALLBACK_BAR_WIDTH_MS
    return float(np.median(positive))
