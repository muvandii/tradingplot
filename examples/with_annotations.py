"""Annotations example: signals, levels, trendlines, Fibonacci, FVG, BOS/CHoCH.

Run from the repository root::

    python examples/with_annotations.py --save examples/_output/with_annotations.html
    python examples/with_annotations.py          # opens a browser
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import tradingplot as tp
from basic_candles import make_random_ohlcv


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
    close = data["Close"]

    chart = tp.Chart(data, theme=args.theme, title="tradingplot · annotations")

    # Indicator for context, plus signals from a simple EMA cross rule.
    ema21 = tp.ema(close, period=21)["ema"]
    chart.add_indicator("EMA", close, color="orange", period=21)

    buy_mask = (close > ema21) & (close.shift(1) <= ema21.shift(1))
    sell_mask = (close < ema21) & (close.shift(1) >= ema21.shift(1))
    chart.add_signals(buy_mask, sell_mask, size=9)

    # Support / resistance levels around recent extremes.
    recent = data.iloc[-120:]
    chart.add_hline(float(recent["High"].max()), label="Resistance", style="dashed")
    chart.add_hline(float(recent["Low"].min()), label="Support", style="dotted")

    # Trendline across two swing lows, extended to the right.
    lows = (data["High"] + data["Low"]) / 2.0
    chart.add_trendline((index[10], float(lows.iloc[10])), (index[90], float(lows.iloc[90])),
                        extend="right", label="Swing trendline")

    # Fibonacci retracement over the biggest recent swing.
    swing_low_pos = int(np.argmin(recent["Low"].to_numpy()))
    swing_high_pos = int(np.argmax(recent["High"].to_numpy()))
    t1 = recent.index[min(swing_low_pos, swing_high_pos)]
    t2 = recent.index[max(swing_low_pos, swing_high_pos)]
    if swing_low_pos < swing_high_pos:
        fib = chart.add_fibonacci((t1, float(recent["Low"].iloc[swing_low_pos])),
                                  (t2, float(recent["High"].iloc[swing_high_pos])),
                                  legend=True)
    else:
        fib = chart.add_fibonacci((t1, float(recent["High"].iloc[swing_high_pos])),
                                  (t2, float(recent["Low"].iloc[swing_low_pos])),
                                  legend=True)
    chart.add_text(index[-40], float(fib.data["levels"]["0.618"]),
                   "0.618 golden pocket", anchor="center_left", background=True)

    # Fair Value Gaps detected mechanically, rendered as zones.
    gaps = tp.find_fvgs(data, min_gap_pct=0.25)
    chart.add_fvgs(gaps, fill_alpha=0.10)

    # Structure breaks anchored on the swing points used above.
    chart.add_bos((t1, float(recent["Low"].iloc[swing_low_pos])),
                  (index[-1], float(data["High"].iloc[-1])),
                  direction="bullish", legend=True)
    chart.add_choch((recent.index[swing_high_pos], float(recent["High"].iloc[swing_high_pos])),
                    (index[-1], float(data["Close"].iloc[-1])),
                    direction="bearish", legend=True)

    if args.save:
        path = chart.save(args.save)
        print(f"saved chart to {path}")
    else:
        chart.show()


if __name__ == "__main__":
    main()
