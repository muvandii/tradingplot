# tradingplot

TradingView-inspired **interactive candlestick charts** for Python, built on
[Bokeh](https://bokeh.org).

Made for algorithmic traders, quantitative researchers and backtesting
developers who want to inspect OHLCV market data, indicators, signals and
trades without leaving Python.  Charts work in standalone scripts (open in a
browser) and in Jupyter notebooks (inline rendering).

> **Status:** Complete — all six milestones are implemented, tested and
> documented.  See the [documentation site](docs/index.html), [API
> reference](docs/api.html) and [roadmap](#roadmap).

## Installation

Requires **Python 3.10+**.  For a published release, use
`python -m pip install tradingplot`; this checkout can be installed directly
from the repository root:

```bash
python -m pip install -e .             # library only
python -m pip install -e ".[dev]"      # + pytest for the test suite
python -m pip install -e ".[backtesting]"  # + backtesting.py integration
```

Core dependencies: `bokeh>=3.4`, `pandas>=1.5`, `numpy>=1.23`.
The [installation guide](docs/installation.html) also covers the OHLCV data
contract, Jupyter/standalone output and troubleshooting.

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
    size=100,                # optional -> account-currency profit/loss amounts
)
chart.add_short_position(entry=101.5, sl=104, tp=97,
                         entry_time="2025-03-10", exit_time="2025-03-24")
```

Each position replicates the TradingView tool:

- **Take-profit zone** — green translucent rectangle from entry to TP,
  spanning entry candle → exit candle, labeled `Target +20.00 (+0.82%)`
  (potential profit in account currency when a `size` is given, otherwise
  price units, plus the percentage reward).
- **Stop-loss zone** — red translucent rectangle from entry to SL over the
  same span, labeled `Stop -10.00 (-0.41%)` (potential loss + percentage
  risk).
- **Entry line** — a distinct solid horizontal line separating the two
  zones, showing the entry price.
- **Position information panel** — LONG/SHORT, R:R ratio, entry, SL and TP
  prices, potential profit, potential loss, the realized PnL when an exit
  price is known, and the entry → exit timestamps.
- **Exit handling** — both rectangles always end at the actual exit candle;
  the actual exit price gets its own marker and label.  Planned TP/SL
  levels are preserved at their original prices, so an exit between them
  stays visually distinguishable.
- For **longs** the TP zone is above and the SL zone below the entry; for
  **shorts** they mirror.  Positions without SL/TP simply omit the missing
  zone (entry-only positions draw the entry line and info panel only).
  Multiple overlapping positions are supported.

Appearance options: `zone_alpha` / `tp_alpha` / `sl_alpha` (per-zone
opacity), `tp_border_color` / `sl_border_color` / `border_width`,
`entry_line_color` / `entry_line_style` / `entry_line_width`, `line_width`,
`price_format` (e.g. `"{:.0f}"`), `label`, and layer switches
`show_labels`, `show_zone_labels`, `show_info_box`, `show_exit_marker`.
Hovering a zone shows the full trade readout.

Lower-level usage passes a `tradingplot.Position` instance to
`chart.add_position(...)`; the model exposes `risk`, `reward`, `rr`,
`risk_pct`, `reward_pct`, `risk_amount`, `reward_amount`, `pnl`,
`pnl_amount` and `is_profitable`, ready for reuse in analysis code.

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

Install the optional dependency with `python -m pip install "tradingplot[backtesting]"`.
A complete runnable project is in
[`examples/backtesting_project/`](examples/backtesting_project/README.md);
regenerate all charts and the gallery with `python examples/render_all.py`.
For other trade sources, convert your records to a compatible DataFrame —
only `Size`, `EntryPrice` and (`EntryBar` or `EntryTime`) are required.

## Annotations

Every annotation is drawn explicitly from your coordinates and is
independently configurable (`color`, `style`, `width`, `alpha`, `label`,
hover, legend).  Times accept datetimes or integer bar indices.

```python
# Buy/sell signals: boolean masks, price Series, times/bar indices,
# or (time, price) pairs -- all accepted.
buy = (data["Close"] > ema) & (data["Close"].shift(1) <= ema.shift(1))
chart.add_signals(buy, sell, size=9)            # up-triangles below / above candles

# Single markers (entry/exit events, custom shapes)
chart.add_marker(data.index[30], 2450.0, marker="diamond", label="News")

# Support / resistance: infinite horizontal levels with labels
chart.add_hline(2470.0, label="Resistance")
chart.add_hline(2420.0, label="Support", style="dotted", label_position="left")

# Trendlines with ray projection ("none" / "right" / "both")
chart.add_trendline((data.index[10], 2430.0), (data.index[90], 2460.0), extend="right")

# Rectangles / zones
chart.add_rectangle(data.index[20], data.index[40], top=2465, bottom=2440, label="Range")

# Fibonacci retracement (0 at the swing end, 1 at the start)
fib = chart.add_fibonacci((t_low, 2420.0), (t_high, 2480.0))
fib.data["levels"]["0.618"]                     # resolved prices

# Fair Value Gaps -- explicit zones or detected ones
chart.add_fvg(data.index[30], data.index[-1], top=2452, bottom=2448, direction="bullish")
gaps = tp.find_fvgs(data, min_gap_pct=0.2)      # 3-candle imbalance detector
chart.add_fvgs(gaps)

# Market structure
chart.add_bos((t_swing, 2440.0), (t_break, 2465.0), direction="bullish")
chart.add_choch((t_swing, 2465.0), (t_break, 2442.0), direction="bearish")

# Text
chart.add_text(data.index[50], 2470.0, "Golden pocket", background=True)
```

All methods return an `tradingplot.Annotation` handle (`kind`, `label`,
`renderers`, `layouts`, optional `data` payload); `chart.annotations`
collects them.  Hover readouts are attached where meaningful (signals,
trendlines, rectangles, FVGs, BOS/CHoCH, markers), and legend entries are
opt-in via `legend=True`.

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
│   ├── annotations.py  # signals, levels, trendlines, fib, FVG, BOS/CHoCH, text
│   ├── integration/
│   │   └── backtesting.py  # stats['_trades'] -> Trade conversion
│   ├── themes.py       # Theme dataclass, palettes, figure/legend styling
│   ├── errors.py       # exception hierarchy
│   └── utils/
│       ├── validation.py   # OHLCV validation (never mutates the input)
│       └── datetime.py     # datetime-index coercion, bar-width inference
├── examples/
│   ├── render_all.py   # regenerate all charts + HTML gallery
│   └── backtesting_project/  # runnable strategy + backtest runner
├── tests/
├── docs/               # static site: overview, installation, API reference
├── pyproject.toml
└── README.md
```

Candle width adapts to the data: it is derived from the *median* spacing of
the actual timestamps, so session gaps and weekends do not distort the bars,
and no assumption is made about the instrument or timeframe.

## Testing

```bash
python -m pip install -e ".[dev,backtesting]"
python -m pytest
python examples/render_all.py   # optional: regenerate the HTML gallery
```

The documentation site can be previewed from the repository root with
`python -m http.server 8000 --directory .` and opening `docs/`.

## Roadmap

- [x] **Milestone 1 — Core chart**: validation, candlesticks, volume,
      zoom/pan, dark & light themes
- [x] **Milestone 2 — Technical indicators**: overlays, sub-panels, custom
      indicators (SMA, EMA, Bollinger Bands, VWAP, ATR, RSI, MACD)
- [x] **Milestone 3 — Position visualization**: long/short position tools
      with risk/reward zones and labels
- [x] **Milestone 4 — Backtesting integration**: `backtesting.py` trades
      (`stats["_trades"]`), entry/exit markers, missing SL/TP and open trades
- [x] **Milestone 5 — Advanced annotations**: signals, S/R levels,
      trendlines, rectangles, Fibonacci, FVG, BOS/CHoCH, text
- [x] **Milestone 6 — Testing & documentation**: docs site, API reference,
      installation guide, polished docstrings, examples and verified
      backtesting project
