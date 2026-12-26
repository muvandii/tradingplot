"""Minimal tradingplot example: interactive candlestick chart with volume.

Run from the repository root::

    python examples/basic_candles.py                     # opens a browser
    python examples/basic_candles.py --save out.html     # write an HTML file
    python examples/basic_candles.py --theme light --no-volume
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import tradingplot as tp


def make_random_ohlcv(rows: int, seed: int) -> pd.DataFrame:
    """Synthetic daily OHLCV via a Gaussian random walk."""
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2025-01-06", periods=rows)
    close = 2_400 + np.cumsum(rng.normal(0, 14, rows))
    open_ = close + rng.normal(0, 7, rows)
    high = np.maximum(open_, close) + np.abs(rng.normal(9, 3, rows))
    low = np.minimum(open_, close) - np.abs(rng.normal(9, 3, rows))
    volume = rng.uniform(20_000, 120_000, rows)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=index,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument("--no-volume", action="store_true")
    parser.add_argument(
        "--save", metavar="PATH", help="save to an HTML file instead of opening a browser"
    )
    args = parser.parse_args()

    data = make_random_ohlcv(args.rows, args.seed)
    chart = tp.Chart(
        data,
        theme=args.theme,
        volume=not args.no_volume,
        title="tradingplot · basic candles",
    )

    if args.save:
        path = chart.save(args.save)
        print(f"saved chart to {path}")
    else:
        chart.show()


if __name__ == "__main__":
    main()
