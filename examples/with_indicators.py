"""Indicators example: overlays, separate panels and a custom indicator.

Run from the repository root::

    python examples/with_indicators.py --save examples/_output/with_indicators.html
    python examples/with_indicators.py                # opens a browser
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import tradingplot as tp
from basic_candles import make_random_ohlcv


def weighted_moving_average(source, period=16):
    """Custom indicator registered at runtime -- no package changes needed."""
    weights = np.arange(1, period + 1, dtype=float)
    values = source.rolling(period).apply(
        lambda window: float(np.dot(window, weights) / weights.sum()), raw=True
    )
    return pd.DataFrame({"wma": values})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument(
        "--save", metavar="PATH", help="save to an HTML file instead of opening a browser"
    )
    args = parser.parse_args()

    # Register the custom indicator once (lookup is case-insensitive).
    tp.register("WMA", weighted_moving_average, placement="overlay")

    data = make_random_ohlcv(args.rows, args.seed)
    chart = tp.Chart(data, theme=args.theme, title="tradingplot · indicators")

    # Overlays on the price chart
    chart.add_indicator("EMA", data["Close"], color="orange", period=21)
    chart.add_indicator("SMA", data["Close"], color="#42a5f5", period=50)
    chart.add_indicator("WMA", data["Close"], color="cyan", style="dashed", period=16)
    chart.add_indicator("BB", data["Close"], period=20, num_std=2.0)
    chart.add_indicator("VWAP", anchor="W")  # weekly-anchored, from chart OHLCV

    # Separate panels
    chart.add_indicator("RSI", data["Close"], period=14)
    chart.add_indicator("MACD", data["Close"], fast=12, slow=26, signal=9)

    if args.save:
        path = chart.save(args.save)
        print(f"saved chart to {path}")
    else:
        chart.show()


if __name__ == "__main__":
    main()
