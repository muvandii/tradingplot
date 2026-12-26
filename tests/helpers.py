"""Shared synthetic OHLCV builders for the test suite."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_ohlcv(rows=180, seed=42, index=None):
    """Deterministic daily OHLCV frame (uppercase columns, DatetimeIndex).

    The random walk guarantees a mix of bullish and bearish candles, and
    OHLC relationships always hold by construction.
    """
    rng = np.random.default_rng(seed)
    if index is None:
        index = pd.bdate_range("2025-01-06", periods=rows)
    n = len(index)
    close = 100.0 + np.cumsum(rng.normal(0, 1.2, n))
    open_ = close + rng.normal(-0.2, 0.5, n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.8, 0.3, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.8, 0.3, n))
    volume = rng.uniform(10_000, 100_000, n)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=pd.DatetimeIndex(index),
    )
