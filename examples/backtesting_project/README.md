# Backtesting.py example project

This is a complete, runnable example of the **visualization-only** integration:
a small SMA-crossover strategy produces a real `stats["_trades"]` DataFrame,
and tradingplot renders its positions and entry/exit markers.

## Run

From the repository root, install the optional dependency in the same
environment as tradingplot:

```bash
python -m pip install -e ".[backtesting]"
python examples/backtesting_project/run.py \
  --save examples/_output/with_backtesting.html
```

You can also run it as a module:

```bash
python -m examples.backtesting_project.run \
  --save examples/_output/with_backtesting.html
```

Omit `--save` to open the chart in a browser. Useful options are `--rows`,
`--seed` and `--theme {dark,light}`. The runner prints the number of executed
trades and, with `--save`, the output path. The original convenience command
`python examples/with_backtesting.py` remains available and uses this same
project implementation.

## Files

- `strategy.py` — deterministic OHLCV generation and the `SmaCross` strategy.
- `run.py` — backtest execution, chart construction and optional HTML export.
- `../with_backtesting.py` — compatibility entry point for the gallery.

The generated HTML is written to `examples/_output/`, which is ignored by Git.
The example requires `backtesting.py`; tradingplot itself does not require it.
