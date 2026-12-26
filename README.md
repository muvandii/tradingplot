# tradingplot

TradingView-inspired **interactive candlestick charts** for Python, built on
[Bokeh](https://bokeh.org).

Made for algorithmic traders, quantitative researchers and backtesting
developers who want to inspect OHLCV market data, indicators, signals and
trades without leaving Python.  Charts work in standalone scripts (open in a
browser) and in Jupyter notebooks (inline rendering).

> **Status:** Milestone 1 of 6 — core candlestick + volume charting.  The
> higher-level API (`add_indicator`, `add_positions`, `add_signals`, ...)
> arrives in the following milestones; see the [roadmap](#roadmap).

## Installation

Requires **Python 3.10+**.  Once published to PyPI: `pip install tradingplot`.
For now, install from a checkout of this repository:

```bash
pip install -e .            # library only
pip install -e ".[dev]"     # + pytest for the test suite
```

Core dependencies: `bokeh>=3.4`, `pandas>=1.5`, `numpy>=1.23`.

## Quick start

```python
import tradingplot as tp

chart = tp.Chart(
    data,              # OHLCV pandas.DataFrame
    theme="dark",      # or "light", or a tp.Theme instance
    volume=True,       # volume subplot sharing the x-axis
)
chart.show()           # browser in scripts, inline in Jupyter
chart.save("out.html") # self-contained HTML file
```

`data` must have `open`, `high`, `low`, `close` columns (case-insensitive)
plus `volume` when `volume=True`.  The time axis may be a `DatetimeIndex` or
a datetime column such as `Date`.  The input frame is **never modified** —
validation works on a copy.

```python
chart = tp.Chart(
    data,
    theme="light",
    title="BTCUSDT 1D",
    width=1400,
    height=560,
    bull_color="#089981",   # custom candle colors
    bear_color="#f23645",
    wick_color=None,        # default: wick uses the body color
)
```

### Interactions

Pan, box zoom, wheel zoom (active by default), crosshair, reset and save are
in the toolbar.  The price and volume panels share the x-axis, so panning or
zooming either one keeps both in sync.  Hovering shows a vertical-line
readout with OHLCV values.

## Architecture

```
tradingplot/
├── tradingplot/
│   ├── chart.py        # Chart orchestration
│   ├── candles.py      # candlestick glyphs + hover
│   ├── volume.py       # volume subplot glyphs + hover
│   ├── themes.py       # Theme dataclass, dark/light palettes, figure styling
│   ├── errors.py       # exception hierarchy
│   └── utils/
│       ├── validation.py   # OHLCV validation (never mutates the input)
│       └── datetime.py     # datetime-index coercion, bar-width inference
├── examples/
├── tests/
├── docs/               # added in the documentation milestone
├── pyproject.toml
└── README.md
```

Candle width adapts to the data: it is derived from the *median* spacing of
the actual timestamps, so session gaps and weekends do not distort the bars,
and no assumption is made about the instrument or timeframe.

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## Roadmap

- [x] **Milestone 1 — Core chart**: validation, candlesticks, volume,
      zoom/pan, dark & light themes
- [ ] **Milestone 2 — Technical indicators**: overlays, sub-panels, custom
      indicators (SMA, EMA, Bollinger Bands, VWAP, ATR, RSI, MACD)
- [ ] **Milestone 3 — Position visualization**: long/short position tools
      with risk/reward zones and labels
- [ ] **Milestone 4 — Backtesting integration**: `backtesting.py` trades
      (`stats["_trades"]`), entry/exit markers, missing SL/TP and open trades
- [ ] **Milestone 5 — Advanced annotations**: signals, S/R levels,
      trendlines, rectangles, Fibonacci, FVG, BOS/CHoCH, text
- [ ] **Milestone 6 — Testing & documentation**: docs site, examples,
      example backtesting project
