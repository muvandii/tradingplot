# tradingplot

TradingView-inspired **interactive candlestick charts** for Python, built on
[Bokeh](https://bokeh.org).

Made for algorithmic traders, quantitative researchers and backtesting
developers who want to inspect OHLCV market data, indicators, signals and
trades without leaving Python.  Charts work in standalone scripts (open in a
browser) and in Jupyter notebooks (inline rendering).

> **Status:** Milestone 4 of 6 — backtesting integration.  Advanced
> annotations, tests and docs arrive in the following milestones; see the
> [roadmap](#roadmap).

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

## Technical indicators

```python
chart.add_indicator("EMA", data["Close"], color="orange", period=21)
chart.add_indicator("BB", data["Close"], period=20)     # overlay + filled band
chart.add_indicator("VWAP")                              # built from chart OHLCV
chart.add_indicator("RSI", data["Close"], period=14)     # separate panel
chart.add_indicator("MACD", data["Close"])               # separate panel
chart.add_indicator("ATR", data["Close"])                # separate panel
```

**Built-ins:** `SMA`, `EMA`, `BB` (Bollinger Bands), `VWAP`, `ATR`, `RSI`,
`MACD`.  Names are case-insensitive (`"bb"` / `"bollinger"` also work).

- **Placement**: overlay indicators (`SMA`, `EMA`, `BB`, `VWAP`) draw on the
  price chart; oscillator indicators (`RSI`, `MACD`, `ATR`) get their own
  panel.  Override with `panel=False` / `panel=True` (or `"main"` / `"new"`).
  Panels stack below the chart and share its x-axis and interactions.
- **Inputs**: pass a `pandas.Series` (indexed like the chart data) or a 1-D
  NumPy array of matching length.  When omitted, inputs are taken from the
  chart's OHLCV columns (so `VWAP` needs a `volume` column).
- **Styling**: `color`, `width`, `style` (`"solid"`, `"dashed"`, ...),
  `alpha`, `label`, `legend=False`.  Without an explicit color, lines cycle
  through a readable palette.
- **Warm-up**: outputs keep leading NaN values (e.g. SMA has `period - 1`
  NaNs) and simply don't render there — rows are never dropped, so values
  always align 1:1 with the chart data.
- **Hover & legend**: every figure gets a vertical-line hover readout that
  includes indicator values; legend entries group an indicator's glyphs and
  click-toggle them.

### Custom indicators

Register a compute function at runtime — no package modifications:

```python
import numpy as np
import pandas as pd
import tradingplot as tp

@tp.register("WMA", placement="overlay")
def weighted_moving_average(source, period=16):
    weights = np.arange(1, period + 1, dtype=float)
    values = source.rolling(period).apply(
        lambda window: float(np.dot(window, weights) / weights.sum()), raw=True
    )
    return pd.DataFrame({"wma": values})

chart.add_indicator("WMA", data["Close"], period=16, color="cyan")
```

Compute functions accept named inputs that match OHLCV columns (`source`,
`open`, `high`, `low`, `close`, `volume` — matching columns are filled in
from the chart automatically) plus arbitrary scalar parameters, and return a
`DataFrame` (or `Series` / 1-D array) of outputs.  `tp.register(name, func,
placement=..., hints=RenderHints(...))` also supports declarative hints for
histograms, bands, reference lines, fixed y-ranges and labels — see
`tradingplot.RenderHints`.

For one-off lines there is a lower-level escape hatch:

```python
chart.add_line(my_series, label="My score", color="white", panel=True)
```

The computation layer is also usable standalone, without any chart:

```python
from tradingplot import indicators

rsi = indicators.rsi(data["Close"], period=14)   # DataFrame aligned to data.index
```

## Position tools

TradingView-style **Long Position** / **Short Position** tools:

```python
chart.add_long_position(
    entry=2450,
    sl=2440,
    tp=2470,
    entry_time=entry_time,   # or an integer bar index into the chart data
    exit_time=exit_time,
)
chart.add_short_position(entry=101.5, sl=104, tp=97,
                         entry_time="2025-03-10", exit_time="2025-03-24")
```

Each position draws:

- a translucent **risk zone** (red, entry → SL) and **reward zone** (green,
  entry → TP), spanning from the entry candle to the exit candle,
- horizontal **entry / SL / TP lines** (and a dotted exit line when
  `exit_price` is given),
- **price labels** plus a direction box with the risk-to-reward ratio
  (`LONG · 1:2.00`) and the entry → exit timestamps,
- a hover readout over the zones with entry/SL/TP, R:R, per-unit PnL and
  times.

Rules: for longs `sl < entry < tp`; for shorts `tp < entry < sl`; either may
be `None` (entry-only positions simply omit the missing zone/line).  Levels
can also be given as integer **bar indices** into the chart data.  Multiple
overlapping positions are supported.  Rendering options: `zone_alpha`,
`line_width`, `price_format` (e.g. `"{:.0f}"`), `show_labels`, `label`.

Lower-level usage passes a `tradingplot.Position` instance to
`chart.add_position(...)`; the model exposes `risk`, `reward`, `rr`, `pnl`
and `is_profitable` properties, ready for reuse in analysis code.

## Backtesting integration

Native support for [`backtesting.py`](https://github.com/kernc/backtesting.py)
— pass `stats["_trades"]` straight to the chart:

```python
from backtesting import Backtest

stats = Backtest(data, MyStrategy, cash=10_000).run()

chart = tp.Chart(data, theme="dark", volume=True)
chart.add_trades(stats["_trades"])   # or: chart.add_positions(stats["_trades"])
chart.show()
```

Each trade renders as a position (risk/reward zones when SL/TP are known)
plus a shared set of **entry/exit markers**: entry arrows colored by
direction (▲ long, ▼ short) and exit dots colored by outcome (win = green,
loss = red).  Hovering a marker shows the trade's PnL, return, size, times
and status — one hover tool serves all trades, so large backtests stay
light.

Conversion rules (`tradingplot.trades_to_positions`):

- **Direction** from the `Size` sign (positive = long, negative = short).
- **Times**: `EntryTime`/`ExitTime` columns are used when present;
  otherwise `EntryBar`/`ExitBar` integers are mapped onto the chart data's
  time axis.
- **Missing SL/TP** are tolerated — trades render without the missing
  zones; no assumption is made that SL/TP exist.
- **Open trades** (no `ExitBar`): no exit marker, `exit_price` is `None`,
  and the position spans to the last bar of the chart.
- **Same-bar exits** (`EntryBar == ExitBar`) are extended half a bar so
  zones and markers stay visible.
- **Actual `ExitPrice`** is used for exit markers and per-unit PnL — never
  the target prices.  Profitable vs losing trades are distinguished by
  marker color (and by `Trade.is_profitable` in code).
- Extra columns (`Commission`, `Duration`, `Tag`, indicator columns, ...)
  are ignored; an empty trades frame is a no-op.

Install the optional dependency with `pip install "tradingplot[backtesting]"`.
For other trade sources, convert your records to a compatible DataFrame —
only `Size`, `EntryPrice` and (`EntryBar` or `EntryTime`) are required.

### Interactions

Pan, box zoom, wheel zoom (active by default), crosshair, reset and save are
in the toolbar.  The price, volume and indicator panels share the x-axis, so
panning or zooming any panel keeps all of them in sync.  Dates are shown
only under the bottom-most panel, TradingView-style.

## Architecture

```
tradingplot/
├── tradingplot/
│   ├── chart.py        # Chart orchestration + panel/layout management
│   ├── candles.py      # candlestick glyphs + hover
│   ├── volume.py       # volume subplot glyphs + hover
│   ├── indicators.py   # indicator computation + registry (pure pandas/NumPy)
│   ├── panels.py       # indicator rendering (overlays + panels)
│   ├── positions.py    # Position model + long/short position tool rendering
│   ├── trades.py       # Trade model + entry/exit marker rendering
│   ├── integration/
│   │   └── backtesting.py  # stats['_trades'] -> Trade conversion
│   ├── themes.py       # Theme dataclass, palettes, figure/legend styling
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
- [x] **Milestone 2 — Technical indicators**: overlays, sub-panels, custom
      indicators (SMA, EMA, Bollinger Bands, VWAP, ATR, RSI, MACD)
- [x] **Milestone 3 — Position visualization**: long/short position tools
      with risk/reward zones and labels
- [x] **Milestone 4 — Backtesting integration**: `backtesting.py` trades
      (`stats["_trades"]`), entry/exit markers, missing SL/TP and open trades
- [ ] **Milestone 5 — Advanced annotations**: signals, S/R levels,
      trendlines, rectangles, Fibonacci, FVG, BOS/CHoCH, text
- [ ] **Milestone 6 — Testing & documentation**: docs site, examples,
      example backtesting project
