"""Run the SMA-crossover backtest and visualize its trades with tradingplot.

From the repository root, after installing the optional dependency::

    python examples/backtesting_project/run.py --save examples/_output/with_backtesting.html
    python -m examples.backtesting_project.run --save examples/_output/with_backtesting.html

Omit ``--save`` to open the chart in a browser instead.
"""

from __future__ import annotations

import argparse

try:
    from backtesting import Backtest
except ImportError as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "This example needs backtesting.py: "
        "python -m pip install 'tradingplot[backtesting]'"
    ) from exc

import tradingplot as tp

if __package__:  # Support both direct script execution and ``python -m``.
    from .strategy import SmaCross, make_data
else:
    from strategy import SmaCross, make_data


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
    stats = Backtest(data, SmaCross, cash=10_000).run()
    trades = stats["_trades"]
    print(f"backtest executed {len(trades)} trades")

    chart = tp.Chart(
        data,
        theme=args.theme,
        title="tradingplot · backtesting.py trades",
        volume=True,
    )
    chart.add_indicator("EMA", data["Close"], color="orange", period=21)
    chart.add_trades(trades)

    if args.save:
        path = chart.save(args.save)
        print(f"saved chart to {path}")
    else:
        chart.show()


if __name__ == "__main__":
    main()
