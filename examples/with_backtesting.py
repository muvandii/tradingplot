"""Backtesting integration example: visualize real ``backtesting.py`` trades.

Requires the optional backtesting dependency::

    pip install "tradingplot[backtesting]"      # or: pip install backtesting

Run from the repository root::

    python examples/with_backtesting.py --save examples/_output/with_backtesting.html
    python examples/with_backtesting.py          # opens a browser
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import tradingplot as tp

try:
    from backtesting import Backtest, Strategy
    from backtesting.lib import crossover
    from backtesting.test import SMA
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "This example needs backtesting.py: pip install 'tradingplot[backtesting]'"
    ) from exc


class SmaCross(Strategy):
    """Classic SMA crossover with hard SL/TP levels."""

    n1, n2 = 10, 30
    sl_pct, tp_pct = 0.03, 0.08

    def init(self):
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)

    def next(self):
        price = self.data.Close[-1]
        if crossover(self.sma1, self.sma2):
            self.buy(size=10, sl=price * (1 - self.sl_pct), tp=price * (1 + self.tp_pct))
        elif crossover(self.sma2, self.sma1):
            self.sell(size=10, sl=price * (1 + self.sl_pct), tp=price * (1 - self.tp_pct))


def make_data(rows: int, seed: int) -> pd.DataFrame:
    """Synthetic daily OHLCV (the same data shape backtesting.py expects)."""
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument(
        "--save", metavar="PATH", help="save to an HTML file instead of opening a browser"
    )
    args = parser.parse_args()

    data = make_data(args.rows, args.seed)
    bt = Backtest(data, SmaCross, cash=10_000)
    stats = bt.run()
    trades = stats["_trades"]
    print(f"backtest executed {len(trades)} trades")

    chart = tp.Chart(
        data,
        theme=args.theme,
        title="tradingplot · backtesting.py trades",
        volume=True,
    )
    chart.add_indicator("EMA", data["Close"], color="orange", period=21)
    chart.add_trades(trades)  # zones + entry/exit markers from stats["_trades"]

    if args.save:
        path = chart.save(args.save)
        print(f"saved chart to {path}")
    else:
        chart.show()


if __name__ == "__main__":
    main()
