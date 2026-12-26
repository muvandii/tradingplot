import pytest

from helpers import make_ohlcv


@pytest.fixture
def ohlcv():
    """A valid daily OHLCV frame used across chart tests."""
    return make_ohlcv()
