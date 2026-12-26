"""OHLCV input validation.

``validate_ohlcv`` is the single entry point every plotting component relies
on.  It normalizes column names, coerces the time axis, checks data
integrity and always returns a **copy** -- the caller's DataFrame is never
modified.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataValidationError
from .datetime import ensure_datetime_index

OHLCV_REQUIRED = ("open", "high", "low", "close")
OHLCV_OPTIONAL = ("volume",)

LINE_STYLES = ("solid", "dashed", "dotted", "dotdash", "dashdot")

# Bokeh text-anchor positions (vertical_horizontal).
ANCHORS = (
    "top_left",
    "top_center",
    "top_right",
    "center_left",
    "center_center",
    "center_right",
    "bottom_left",
    "bottom_center",
    "bottom_right",
)


def validate_positive_number(value, *, name: str) -> float:
    """Validate that *value* is a finite, strictly positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    return value


def validate_alpha(value, *, name: str = "alpha") -> float:
    """Validate that *value* is an opacity in ``(0, 1]``."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    value = float(value)
    if not 0 < value <= 1:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return value


def validate_line_style(style) -> str:
    """Validate a dash style name against :data:`LINE_STYLES`."""
    if style not in LINE_STYLES:
        raise ValueError(f"style must be one of {LINE_STYLES}, got {style!r}")
    return style


def _lowered_columns(df: pd.DataFrame) -> dict[str, str]:
    """Map lowercased column names to their original names, rejecting ambiguity."""
    mapping: dict[str, str] = {}
    for column in df.columns:
        key = str(column).strip().lower()
        if key in mapping:
            raise DataValidationError(
                f"data has conflicting columns {mapping[key]!r} and {column!r}, "
                f"which both resolve to '{key}'"
            )
        mapping[key] = column
    return mapping


def validate_ohlcv(data: Any, *, require_volume: bool = False) -> pd.DataFrame:
    """Validate and normalize an OHLCV DataFrame.

    Parameters
    ----------
    data:
        A non-empty :class:`pandas.DataFrame` with ``open``, ``high``,
        ``low`` and ``close`` columns (case-insensitive) plus an optional
        ``volume`` column.  The time axis may be a ``DatetimeIndex`` or a
        datetime column (see :func:`tradingplot.utils.datetime.ensure_datetime_index`).
    require_volume:
        When ``True``, a ``volume`` column must be present.

    Returns
    -------
    pandas.DataFrame
        A copy of *data* with lowercase canonical column names, a naive-UTC
        ``DatetimeIndex`` in ascending order and float64 OHLCV columns.  The
        input frame is never modified.

    Raises
    ------
    TypeError
        If *data* is not a DataFrame.
    DataValidationError
        If the frame is empty, required columns are missing or ambiguous,
        values are non-numeric / non-finite, volume is negative, or OHLC
        relationships (``high >= max(open, close)``, ``low <= min(open,
        close)``) are violated.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")
    if data.empty:
        raise DataValidationError("data must contain at least one row")

    out = data.copy(deep=True)
    out = ensure_datetime_index(out)

    mapping = _lowered_columns(out)
    missing = [name for name in OHLCV_REQUIRED if name not in mapping]
    if missing:
        raise DataValidationError(
            f"data is missing required column(s) {missing}; found columns {list(out.columns)}"
        )

    has_volume = "volume" in mapping
    if require_volume and not has_volume:
        raise DataValidationError(
            "a 'volume' column is required when volume=True; add one to the data "
            "or construct the chart with volume=False"
        )

    keep = [mapping[name] for name in OHLCV_REQUIRED] + (
        [mapping["volume"]] if has_volume else []
    )
    out = out[keep]
    out.columns = list(OHLCV_REQUIRED) + (["volume"] if has_volume else [])

    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            try:
                out[column] = pd.to_numeric(out[column], errors="raise")
            except (TypeError, ValueError) as exc:
                raise DataValidationError(
                    f"column '{column}' must contain numeric values "
                    f"(example offending value: {out[column].iloc[0]!r})"
                ) from exc
        out[column] = out[column].astype("float64")
        values = out[column].to_numpy(dtype="float64")
        non_finite = ~np.isfinite(values)
        if non_finite.any():
            first = out.index[non_finite][0]
            raise DataValidationError(
                f"column '{column}' contains {int(non_finite.sum())} non-finite "
                f"(NaN/inf) value(s), first at index {first}"
            )

    if has_volume:
        negative = out["volume"] < 0
        if negative.any():
            first = out.index[negative][0]
            raise DataValidationError(
                f"column 'volume' contains {int(negative.sum())} negative value(s), "
                f"first at index {first}"
            )

    open_ = out["open"].to_numpy()
    close = out["close"].to_numpy()
    body_top = np.maximum(open_, close)
    body_bottom = np.minimum(open_, close)
    bad = (out["high"].to_numpy() < body_top) | (out["low"].to_numpy() > body_bottom)
    if bad.any():
        first = out.index[bad][0]
        raise DataValidationError(
            "invalid OHLC relationships: 'high' must be >= max(open, close) and "
            "'low' must be <= min(open, close) "
            f"({int(bad.sum())} row(s) violate this, first at index {first})"
        )

    if not out.index.is_monotonic_increasing:
        out = out.sort_index(kind="stable")
    return out
