"""Technical indicator computation and the indicator registry.

This module is pure pandas/NumPy -- it imports nothing from Bokeh, keeping
data processing separate from chart logic.  Every compute function:

* accepts a :class:`pandas.Series` or 1-D :class:`numpy.ndarray` per input,
* returns a :class:`pandas.DataFrame` whose columns are the rendered outputs,
* keeps NaN "warm-up" values in place instead of dropping rows, so the output
  always aligns 1:1 with the input index.

New indicators can be registered at runtime -- without touching package
source -- via :func:`register`::

    @register("HMA", placement="overlay")
    def hull_moving_average(source, period=16):
        ...

    chart.add_indicator("HMA", data["Close"], period=16)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .errors import DataValidationError

__all__ = [
    "RenderHints",
    "IndicatorSpec",
    "register",
    "get_indicator",
    "available_indicators",
    "sma",
    "ema",
    "bollinger",
    "vwap",
    "atr",
    "rsi",
    "macd",
]


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class RenderHints:
    """Declarative description of how an indicator's outputs are drawn.

    Attributes
    ----------
    lines:
        Output columns drawn as lines.  Empty tuple means "draw every output
        column as a line".
    histogram:
        Column rendered as a histogram (bars measured from zero), e.g. the
        MACD histogram.  Bars are colored by sign using the theme's bull /
        bear colors.
    band:
        ``(upper, lower)`` column pair filled between, e.g. Bollinger Bands.
    band_alpha:
        Fill opacity of ``band``.
    reference_lines:
        ``(value, dash)`` pairs drawn as horizontal guide lines, e.g. RSI
        70/30 levels.
    y_label:
        Default y-axis label when the indicator gets its own panel.
    y_range:
        Fixed ``(min, max)`` y-range for the panel (e.g. RSI 0-100).
    primary:
        The "main" output column; it receives the user-supplied color.
    """

    lines: tuple[str, ...] = ()
    histogram: "str | None" = None
    band: "tuple[str, str] | None" = None
    band_alpha: float = 0.08
    reference_lines: "tuple[tuple[float, str], ...]" = ()
    y_label: "str | None" = None
    y_range: "tuple[float, float] | None" = None
    primary: "str | None" = None


@dataclass(frozen=True)
class IndicatorSpec:
    """A registered indicator: its compute function plus render metadata.

    ``placement`` is the default target: ``"overlay"`` draws on the price
    chart, ``"panel"`` creates a separate indicator panel.
    """

    name: str
    func: Callable
    placement: str = "overlay"
    hints: RenderHints = RenderHints()


_REGISTRY: dict[str, IndicatorSpec] = {}
_ALIASES: dict[str, str] = {"BOLLINGER": "BB", "BOLL": "BB"}


def register(name, func=None, *, placement="overlay", hints=None):
    """Register an indicator compute function under *name*.

    Usable directly or as a decorator::

        @register("HMA", placement="overlay")
        def hull_moving_average(source, period=16):
            return pd.DataFrame({"hma": ...})

        chart.add_indicator("HMA", data["Close"], period=16)

    The function must accept one or more named inputs (``source``,
    ``close``, ``high``, ``low``, ``open``, ``volume`` -- names matching the
    chart's OHLCV columns are filled in automatically from the chart data)
    plus arbitrary scalar parameters, and return a :class:`pandas.DataFrame`
    (or Series / 1-D array) of output values.

    Parameters
    ----------
    name:
        Registry name; lookups are case-insensitive.
    func:
        The compute function.  Omit to use :func:`register` as a decorator.
    placement:
        ``"overlay"`` (default) or ``"panel"``.
    hints:
        Optional :class:`RenderHints` describing how to draw the outputs.

    Returns
    -------
    The function (unchanged), so the decorator pattern works.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("indicator name must be a non-empty string")

    def _register(function):
        if not callable(function):
            raise TypeError(f"indicator {name!r} must be a callable, got {type(function).__name__}")
        if placement not in ("overlay", "panel"):
            raise ValueError(
                f"placement must be 'overlay' or 'panel', got {placement!r}"
            )
        _REGISTRY[name.strip().upper()] = IndicatorSpec(
            name=name.strip().upper(),
            func=function,
            placement=placement,
            hints=hints if hints is not None else RenderHints(),
        )
        return function

    if func is None:
        return _register
    return _register(func)


def get_indicator(name) -> IndicatorSpec:
    """Look up a registered indicator by name (case-insensitive)."""
    if not isinstance(name, str):
        raise ValueError(f"indicator name must be a string, got {type(name).__name__}")
    key = name.strip().upper()
    key = _ALIASES.get(key, key)
    if key not in _REGISTRY:
        raise ValueError(
            f"unknown indicator {name!r}; available indicators: {available_indicators()} "
            "(custom indicators can be added with tradingplot.register)"
        )
    return _REGISTRY[key]


def available_indicators() -> list[str]:
    """Sorted list of registered indicator names."""
    return sorted(_REGISTRY)


# ----------------------------------------------------------------------
# input helpers
# ----------------------------------------------------------------------
def as_series(value, *, name="source", index=None) -> pd.Series:
    """Coerce *value* to a float64 :class:`pandas.Series`.

    Accepts a Series (passed through, coerced to float64) or 1-D array-like
    (aligned positionally to *index* when given).  Rejects DataFrames,
    non-numeric data and non-finite values with clear errors.
    """
    if isinstance(value, pd.Series):
        series = value
    elif isinstance(value, (np.ndarray, list, tuple, pd.Index)):
        array = np.asarray(value)
        if array.ndim != 1:
            raise DataValidationError(
                f"{name} must be one-dimensional, got shape {array.shape}; "
                "pass a column like df['Close']"
            )
        if index is not None and len(array) != len(index):
            raise DataValidationError(
                f"{name} has length {len(array)} but the chart data has {len(index)} rows; "
                "arrays are aligned positionally and must match"
            )
        series = pd.Series(array, index=index, name=name)
    else:
        raise DataValidationError(
            f"{name} must be a pandas Series or 1-D array-like, got {type(value).__name__}; "
            "pass a column like df['Close']"
        )

    if not pd.api.types.is_numeric_dtype(series.dtype):
        try:
            series = pd.to_numeric(series, errors="raise")
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"{name} must contain numeric values "
                f"(example offending value: {series.iloc[0]!r})"
            ) from exc

    values = series.to_numpy(dtype="float64")
    bad = ~np.isfinite(values)
    if bad.any():
        position = series.index[bad][0] if len(series.index) else 0
        raise DataValidationError(
            f"{name} contains {int(bad.sum())} non-finite (NaN/inf) value(s), first at "
            f"position {position}; indicator inputs must be complete price/volume data "
            "(warm-up NaNs are only produced in the output)"
        )

    return pd.Series(values, index=series.index, name=series.name if series.name else name)


def _validate_period(value, *, name="period", minimum=1) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise DataValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    if isinstance(value, float) and not float(value).is_integer():
        raise DataValidationError(f"{name} must be an integer >= {minimum}, got {value!r}")
    period = int(value)
    if period < minimum:
        raise DataValidationError(f"{name} must be an integer >= {minimum}, got {period}")
    return period


def _validate_positive_float(value, *, name) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise DataValidationError(f"{name} must be a positive number, got {value!r}")
    value = float(value)
    if not value > 0 or not np.isfinite(value):
        raise DataValidationError(f"{name} must be a positive number, got {value!r}")
    return value


def _check_same_length(*series: pd.Series) -> None:
    lengths = {str(series_.name or i): len(series_) for i, series_ in enumerate(series)}
    if len(set(lengths.values())) > 1:
        raise DataValidationError(f"indicator inputs must have the same length, got {lengths}")


# ----------------------------------------------------------------------
# built-in indicators
# ----------------------------------------------------------------------
def sma(source, period=20) -> pd.DataFrame:
    """Simple Moving Average.

    Returns a DataFrame with column ``sma``.  The first ``period - 1`` rows
    are NaN (warm-up).
    """
    period = _validate_period(period)
    series = as_series(source)
    return pd.DataFrame(
        {"sma": series.rolling(window=period, min_periods=period).mean()}
    )


def ema(source, period=20) -> pd.DataFrame:
    """Exponential Moving Average (``span=period``, ``adjust=False``).

    Returns a DataFrame with column ``ema``.
    """
    period = _validate_period(period)
    series = as_series(source)
    return pd.DataFrame(
        {"ema": series.ewm(span=period, adjust=False, min_periods=period).mean()}
    )


def bollinger(source, period=20, num_std=2.0) -> pd.DataFrame:
    """Bollinger Bands: rolling mean +/- ``num_std`` rolling standard deviations.

    Uses the population standard deviation (``ddof=0``), matching common
    TA-library behavior.  Returns columns ``bb_upper``, ``bb_middle``,
    ``bb_lower``.
    """
    period = _validate_period(period)
    num_std = _validate_positive_float(num_std, name="num_std")
    series = as_series(source)
    middle = series.rolling(window=period, min_periods=period).mean()
    deviation = series.rolling(window=period, min_periods=period).std(ddof=0)
    return pd.DataFrame(
        {
            "bb_upper": middle + num_std * deviation,
            "bb_middle": middle,
            "bb_lower": middle - num_std * deviation,
        }
    )


def vwap(high, low, close, volume, anchor="D") -> pd.DataFrame:
    """Volume Weighted Average Price over the typical price ``(H+L+C)/3``.

    ``anchor`` is a pandas offset alias controlling the reset period
    (``"D"`` = daily, the market convention; ``"W"``, ``"M"``, ... also work)
    or ``None`` for a single cumulative VWAP over the whole series.

    Returns a DataFrame with column ``vwap``.
    """
    high_s = as_series(high, name="high")
    low_s = as_series(low, name="low")
    close_s = as_series(close, name="close")
    volume_s = as_series(volume, name="volume")
    _check_same_length(high_s, low_s, close_s, volume_s)

    typical = (high_s + low_s + close_s) / 3.0
    if anchor is not None:
        try:
            groups = high_s.index.to_period(str(anchor))
        except Exception as exc:  # invalid offset alias
            raise DataValidationError(
                f"anchor {anchor!r} is not a valid pandas offset alias "
                "(examples: 'D', 'W', 'M', or None for no reset)"
            ) from exc
        cumulative_pv = (typical * volume_s).groupby(groups).cumsum()
        cumulative_volume = volume_s.groupby(groups).cumsum()
    else:
        cumulative_pv = (typical * volume_s).cumsum()
        cumulative_volume = volume_s.cumsum()

    pv = cumulative_pv.to_numpy(dtype="float64")
    vol = cumulative_volume.to_numpy(dtype="float64")
    values = np.where(vol > 0, pv / np.where(vol == 0, 1.0, vol), np.nan)
    return pd.DataFrame(
        {"vwap": pd.Series(values, index=high_s.index, name="vwap")}
    )


def atr(high, low, close, period=14) -> pd.DataFrame:
    """Average True Range with Wilder's smoothing.

    True Range is ``max(H-L, |H-prevC|, |L-prevC|)`` (first bar: ``H-L``).
    Returns a DataFrame with column ``atr``.
    """
    period = _validate_period(period)
    high_s = as_series(high, name="high")
    low_s = as_series(low, name="low")
    close_s = as_series(close, name="close")
    _check_same_length(high_s, low_s, close_s)

    previous_close = close_s.shift(1)
    true_range = pd.concat(
        [high_s - low_s, (high_s - previous_close).abs(), (low_s - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    true_range.iloc[0] = (high_s - low_s).iloc[0]
    return pd.DataFrame(
        {
            "atr": true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
        }
    )


def rsi(close, period=14) -> pd.DataFrame:
    """Relative Strength Index with Wilder's smoothing.

    Returns a DataFrame with column ``rsi`` in the range [0, 100].  Periods
    with zero average loss *and* zero average gain (perfectly flat) stay NaN
    rather than pretending to have a value.
    """
    period = _validate_period(period)
    series = as_series(close, name="close")

    delta = series.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)
    average_gain = gains.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    average_loss = losses.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    values = 100.0 - 100.0 / (1.0 + relative_strength)
    values = values.mask((average_loss == 0.0) & (average_gain > 0.0), 100.0)
    return pd.DataFrame({"rsi": values})


def macd(close, fast=12, slow=26, signal=9) -> pd.DataFrame:
    """Moving Average Convergence/Divergence.

    Returns columns ``macd`` (fast EMA - slow EMA), ``macd_signal`` (EMA of
    the MACD line) and ``macd_histogram`` (MACD - signal).
    """
    fast = _validate_period(fast, name="fast")
    slow = _validate_period(slow, name="slow")
    signal = _validate_period(signal, name="signal")
    series = as_series(close, name="close")

    ema_fast = series.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = series.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    return pd.DataFrame(
        {
            "macd": macd_line,
            "macd_signal": signal_line,
            "macd_histogram": macd_line - signal_line,
        }
    )


# ----------------------------------------------------------------------
# built-in registrations
# ----------------------------------------------------------------------
register("SMA", sma, placement="overlay", hints=RenderHints(lines=("sma",)))
register("EMA", ema, placement="overlay", hints=RenderHints(lines=("ema",)))
register(
    "BB",
    bollinger,
    placement="overlay",
    hints=RenderHints(
        lines=("bb_upper", "bb_lower", "bb_middle"),
        band=("bb_upper", "bb_lower"),
        primary="bb_middle",
    ),
)
register("VWAP", vwap, placement="overlay", hints=RenderHints(lines=("vwap",)))
register(
    "ATR",
    atr,
    placement="panel",
    hints=RenderHints(lines=("atr",), y_label="ATR"),
)
register(
    "RSI",
    rsi,
    placement="panel",
    hints=RenderHints(
        lines=("rsi",),
        y_label="RSI",
        y_range=(0.0, 100.0),
        reference_lines=((70.0, "dashed"), (30.0, "dashed")),
    ),
)
register(
    "MACD",
    macd,
    placement="panel",
    hints=RenderHints(
        lines=("macd", "macd_signal"),
        histogram="macd_histogram",
        y_label="MACD",
        primary="macd",
    ),
)
