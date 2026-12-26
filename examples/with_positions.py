"""Position tool example: long/short position visualization on real bars.

Run from the repository root::

    python examples/with_positions.py --save examples/_output/with_positions.html
    python examples/with_positions.py                # opens a browser
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import tradingplot as tp
from basic_candles import make_random_ohlcv


def find_swing_points(close: pd.Series, window: int = 5):
    """Locate simple swing lows/highs to anchor example positions on.

    Include the candidate bar in both neighborhoods.  Excluding it made the
    original comparison needlessly strict and could return no swings at all.
    """
    lows, highs = [], []
    values = close.to_numpy()
    for i in range(window, len(values) - window):
        left = values[i - window : i + 1]
        right = values[i : i + window + 1]
        if values[i] <= left.min() and values[i] <= right.min():
            lows.append(i)
        if values[i] >= left.max() and values[i] >= right.max():
            highs.append(i)
    return lows, highs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument(
        "--save", metavar="PATH", help="save to an HTML file instead of opening a browser"
    )
    args = parser.parse_args()

    data = make_random_ohlcv(args.rows, args.seed)
    index = data.index
    lows, highs = find_swing_points(data["Close"])

    chart = tp.Chart(data, theme=args.theme, title="tradingplot · position tools")
    chart.add_indicator("EMA", data["Close"], color="orange", period=21)

    # Long position: entry at a swing low, SL below, TP above (1:2 R:R).
    # The size expresses potential profit/loss in account currency.
    valid_lows = [i for i in lows if i >= 14]
    if valid_lows:
        i = valid_lows[0]
        entry = float(data["Close"].iloc[i])
        atr_proxy = float((data["High"] - data["Low"]).rolling(14).mean().iloc[i])
        if atr_proxy > 0:
            chart.add_long_position(
                entry=entry,
                sl=round(entry - 3 * atr_proxy, 2),
                tp=round(entry + 6 * atr_proxy, 2),
                entry_time=index[i],
                exit_time=index[min(i + 20, len(index) - 1)],
                size=100.0,
                label="Swing long",
            )

    # Short position taken while the long is still open (overlapping trades).
    # Distinct per-zone opacity and border colors, like TradingView's tool.
    valid_highs = [i for i in highs if i >= 14]
    if valid_highs:
        i = valid_highs[-1]
        entry = float(data["Close"].iloc[i])
        atr_proxy = float((data["High"] - data["Low"]).rolling(14).mean().iloc[i])
        if atr_proxy > 0:
            chart.add_short_position(
                entry=entry,
                sl=round(entry + 1.5 * atr_proxy, 2),
                tp=round(entry - 3 * atr_proxy, 2),
                entry_time=index[i],
                exit_time=index[min(i + 12, len(index) - 1)],
                exit_price=round(entry - 1.8 * atr_proxy, 2),  # actual exit -> PnL + marker
                tp_alpha=0.25,
                sl_alpha=0.15,
            )

    # Entry-only position (no SL/TP yet): zones omitted, entry line only.
    chart.add_long_position(
        entry=round(float(data["Close"].iloc[-1]), 2),
        sl=None,
        tp=None,
        entry_time=index[-30],
        exit_time=index[-1],
        label="Open trade",
    )

    if args.save:
        path = chart.save(args.save)
        print(f"saved chart to {path}")
    else:
        chart.show()


if __name__ == "__main__":
    main()
