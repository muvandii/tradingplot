"""Exception hierarchy for tradingplot.

All errors raised intentionally by tradingplot derive from
:class:`TradingPlotError`, so callers can catch a single exception type.
"""


class TradingPlotError(Exception):
    """Base class for all tradingplot errors."""


class DataValidationError(TradingPlotError):
    """Raised when user-supplied market data fails validation."""
