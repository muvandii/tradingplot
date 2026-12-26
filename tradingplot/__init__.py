"""tradingplot -- TradingView-inspired interactive charts for Python.

Built on Bokeh.  Visualize OHLCV market data, technical indicators, trading
signals and executed trades with a small, composable API::

    import tradingplot as tp

    chart = tp.Chart(data, theme="dark", volume=True)
    chart.add_indicator("EMA", data["Close"], color="orange")
    chart.add_indicator("RSI")          # separate panel
    chart.add_indicator("MACD")         # separate panel
    chart.show()

Works in standalone Python scripts (opens a browser) and Jupyter notebooks
(inline rendering).  Custom indicators can be registered at runtime with
:func:`register` -- no package modifications required.
"""

from .annotations import FIB_COLOR, FIB_LEVELS, Annotation, find_fvgs
from .chart import Chart, Indicator
from .errors import DataValidationError, TradingPlotError
from .integration.backtesting import trades_to_positions
from .positions import Position
from .trades import Trade
from .indicators import (
    IndicatorSpec,
    RenderHints,
    as_series,
    atr,
    available_indicators,
    bollinger,
    ema,
    get_indicator,
    macd,
    register,
    rsi,
    sma,
    vwap,
)
from .themes import DARK, LIGHT, LINE_PALETTE, Theme, get_theme
from .utils.datetime import ensure_datetime_index, infer_bar_width_ms
from .utils.validation import validate_ohlcv

__version__ = "0.6.0"

__all__ = [
    "Chart",
    "Indicator",
    "Position",
    "Trade",
    "Annotation",
    "find_fvgs",
    "FIB_LEVELS",
    "FIB_COLOR",
    "trades_to_positions",
    "Theme",
    "DARK",
    "LIGHT",
    "LINE_PALETTE",
    "get_theme",
    # indicators
    "IndicatorSpec",
    "RenderHints",
    "register",
    "get_indicator",
    "available_indicators",
    "sma",
    "ema",
    "bollinger",
    "vwap",
    "atr",
    "rsi",
    "macd",
    "as_series",
    # validation & datetime helpers
    "validate_ohlcv",
    "ensure_datetime_index",
    "infer_bar_width_ms",
    # errors
    "TradingPlotError",
    "DataValidationError",
    "__version__",
]
