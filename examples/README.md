# Examples

Run commands from the repository root after installing the package (and the
optional backtesting extra for the backtesting example):

```bash
python -m pip install -e ".[dev,backtesting]"
python examples/render_all.py
```

`render_all.py` executes each example with `--save`, writes self-contained
HTML files to `examples/_output/`, and creates an `index.html` gallery. The
output directory is intentionally ignored by Git; regenerate it whenever you
want to preview the examples.

Individual examples:

```bash
python examples/basic_candles.py --save examples/_output/basic_candles_dark.html
python examples/with_indicators.py
python examples/with_positions.py
python examples/with_annotations.py
python examples/with_backtesting.py
```

The full backtesting project lives in [`backtesting_project/`](backtesting_project/README.md).
All examples use synthetic data; no market data or credentials are required.
