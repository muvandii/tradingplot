"""Exception hierarchy for tradingplot.

All errors raised intentionally by tradingplot derive from
:class:`TradingPlotError`, so callers can catch a single exception type.
"""


class TradingPlotError(Exception):
    """Base class for all tradingplot errors."""


class DataValidationError(TradingPlotError):
    """Raised for invalid OHLCV data, indicator inputs or drawing coordinates.

    Errors include the offending field and, where useful, the accepted
    alternative (for example, passing a bar index instead of a timestamp).
    """
