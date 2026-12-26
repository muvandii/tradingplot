"""tradingplot -- TradingView-inspired interactive charts for Python.

Built on Bokeh.  Visualize OHLCV market data, technical indicators, trading
signals and executed trades with a small, composable API::

    import tradingplot as tp

    chart = tp.Chart(data, theme="dark", volume=True)
    chart.add_indicator("EMA", data["Close"], color="orange")  # milestone 2
    chart.show()

Works in standalone Python scripts (opens a browser) and Jupyter notebooks
(inline rendering).
"""

from .chart import Chart
from .errors import DataValidationError, TradingPlotError
from .themes import DARK, LIGHT, Theme, get_theme
from .utils.datetime import ensure_datetime_index, infer_bar_width_ms
from .utils.validation import validate_ohlcv

__version__ = "0.1.0"

__all__ = [
    "Chart",
    "Theme",
    "DARK",
    "LIGHT",
    "get_theme",
    "validate_ohlcv",
    "ensure_datetime_index",
    "infer_bar_width_ms",
    "TradingPlotError",
    "DataValidationError",
    "__version__",
]
