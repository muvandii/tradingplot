"""A small SMA-crossover strategy and deterministic OHLCV data for the example.

This project is intentionally an example, not a trading engine.  It uses
backtesting.py only to produce a real ``stats["_trades"]`` DataFrame for
tradingplot to visualize.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from backtesting import Strategy
from backtesting.lib import crossover
from backtesting.test import SMA


class SmaCross(Strategy):
    """Classic SMA crossover with hard stop-loss and take-profit levels."""

    n1, n2 = 10, 30
    sl_pct, tp_pct = 0.03, 0.08

    def init(self):
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)

    def next(self):
        price = self.data.Close[-1]
        if crossover(self.sma1, self.sma2):
            self.buy(
                size=10,
                sl=price * (1 - self.sl_pct),
                tp=price * (1 + self.tp_pct),
            )
        elif crossover(self.sma2, self.sma1):
            self.sell(
                size=10,
                sl=price * (1 + self.sl_pct),
                tp=price * (1 - self.tp_pct),
            )


def make_data(rows: int, seed: int) -> pd.DataFrame:
    """Return deterministic synthetic daily OHLCV in backtesting.py's format."""
    if rows < 40:
        raise ValueError("the SMA example needs at least 40 rows")
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2025-01-06", periods=rows)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1.2, rows)), index=index)
    open_ = close + rng.normal(0, 0.3, rows)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + np.abs(rng.normal(0.8, 0.3, rows)),
            "Low": np.minimum(open_, close) - np.abs(rng.normal(0.8, 0.3, rows)),
            "Close": close,
            "Volume": rng.uniform(10_000, 100_000, rows),
        },
        index=index,
    )
