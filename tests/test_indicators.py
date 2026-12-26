import numpy as np
import pandas as pd
import pytest

import tradingplot as tp
from helpers import make_ohlcv
from tradingplot.errors import DataValidationError
from tradingplot.indicators import (
    available_indicators,
    get_indicator,
    register,
)


# ----------------------------------------------------------------------
# SMA / EMA
# ----------------------------------------------------------------------
def test_sma_matches_pandas_rolling(ohlcv):
    close = ohlcv["Close"]
    result = tp.sma(close, 20)["sma"]
    pd.testing.assert_series_equal(result, close.rolling(20, min_periods=20).mean(), check_names=False)


def test_sma_warmup_is_nan(ohlcv):
    result = tp.sma(ohlcv["Close"], 20)["sma"]
    assert result.iloc[:19].isna().all()
    assert result.iloc[19:].notna().all()


def test_sma_accepts_numpy_arrays(ohlcv):
    result = tp.sma(ohlcv["Close"].to_numpy(), 10)["sma"]
    assert isinstance(result.index, pd.RangeIndex)
    assert result.notna().sum() == len(ohlcv) - 9


def test_ema_matches_pandas_ewm(ohlcv):
    close = ohlcv["Close"]
    result = tp.ema(close, 21)["ema"]
    expected = close.ewm(span=21, adjust=False, min_periods=21).mean()
    pd.testing.assert_series_equal(result, expected, check_names=False)


# ----------------------------------------------------------------------
# Bollinger Bands
# ----------------------------------------------------------------------
def test_bollinger_is_symmetric_around_middle(ohlcv):
    bands = tp.bollinger(ohlcv["Close"], 20, 2.0)
    pd.testing.assert_series_equal(
        bands["bb_upper"] - bands["bb_middle"],
        bands["bb_middle"] - bands["bb_lower"],
        check_names=False,
    )


def test_bollinger_middle_is_sma(ohlcv):
    bands = tp.bollinger(ohlcv["Close"], 20, 2.0)
    pd.testing.assert_series_equal(bands["bb_middle"], tp.sma(ohlcv["Close"], 20)["sma"], check_names=False)


def test_bollinger_uses_population_std(ohlcv):
    close = ohlcv["Close"]
    bands = tp.bollinger(close, 20, 2.0)
    expected_spread = 2.0 * close.rolling(20, min_periods=20).std(ddof=0)
    pd.testing.assert_series_equal(bands["bb_upper"] - bands["bb_middle"], expected_spread, check_names=False)


# ----------------------------------------------------------------------
# VWAP
# ----------------------------------------------------------------------
def test_vwap_without_anchor_is_cumulative():
    index = pd.bdate_range("2025-01-06", periods=5)
    high = pd.Series([11.0, 12.0, 13.0, 14.0, 15.0], index=index)
    low = pd.Series([9.0, 10.0, 11.0, 12.0, 13.0], index=index)
    close = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0], index=index)
    volume = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0], index=index)

    result = tp.vwap(high, low, close, volume, anchor=None)["vwap"]
    typical = (high + low + close) / 3.0
    expected = (typical * volume).cumsum() / volume.cumsum()
    pd.testing.assert_series_equal(result, expected, check_names=False)


def test_vwap_resets_daily():
    index = pd.date_range("2025-01-06 09:00", periods=4, freq="h")
    index = index.append(pd.date_range("2025-01-07 09:00", periods=2, freq="h"))
    high = pd.Series([11.0, 12.0, 13.0, 14.0, 10.0, 11.0], index=index)
    low = pd.Series([9.0, 10.0, 11.0, 12.0, 8.0, 9.0], index=index)
    close = pd.Series([10.0, 11.0, 12.0, 13.0, 9.0, 10.0], index=index)
    volume = pd.Series([10.0, 10.0, 10.0, 10.0, 10.0, 10.0], index=index)

    result = tp.vwap(high, low, close, volume, anchor="D")["vwap"]
    typical = (high + low + close) / 3.0
    # day 1
    assert result.iloc[0] == pytest.approx(typical.iloc[0])
    assert result.iloc[1] == pytest.approx(typical.iloc[:2].mean())
    # day 2 restarts from its own bars
    assert result.iloc[4] == pytest.approx(typical.iloc[4])
    assert result.iloc[5] == pytest.approx(typical.iloc[4:6].mean())


def test_vwap_zero_volume_is_nan_not_error():
    index = pd.bdate_range("2025-01-06", periods=3)
    flat = pd.Series([10.0, 10.0, 10.0], index=index)
    result = tp.vwap(flat + 1, flat - 1, flat, flat * 0.0, anchor=None)["vwap"]
    assert result.isna().all()


def test_vwap_invalid_anchor_raises():
    index = pd.bdate_range("2025-01-06", periods=4)
    flat = pd.Series([10.0, 11.0, 12.0, 13.0], index=index)
    with pytest.raises(DataValidationError, match="anchor"):
        tp.vwap(flat + 1, flat - 1, flat, flat, anchor="fortnight")


# ----------------------------------------------------------------------
# ATR
# ----------------------------------------------------------------------
def test_atr_period_one_equals_true_range():
    index = pd.bdate_range("2025-01-06", periods=8)
    rng = np.random.default_rng(11)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 8)), index=index)
    high, low = close + 0.7, close - 0.7

    result = tp.atr(high, low, close, period=1)["atr"]
    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()], axis=1
    ).max(axis=1)
    true_range.iloc[0] = (high - low).iloc[0]
    pd.testing.assert_series_equal(result, true_range, check_names=False)


def test_atr_warmup_and_positivity(ohlcv):
    result = tp.atr(ohlcv["High"], ohlcv["Low"], ohlcv["Close"], 14)["atr"]
    assert result.iloc[:13].isna().all()
    assert (result.iloc[13:] > 0).all()


# ----------------------------------------------------------------------
# RSI
# ----------------------------------------------------------------------
def test_rsi_all_gains_is_100():
    index = pd.bdate_range("2025-01-06", periods=40)
    close = pd.Series(np.linspace(100, 140, 40), index=index)
    result = tp.rsi(close, 14)["rsi"]
    assert result.iloc[14:].eq(100.0).all()


def test_rsi_all_losses_is_0():
    index = pd.bdate_range("2025-01-06", periods=40)
    close = pd.Series(np.linspace(140, 100, 40), index=index)
    result = tp.rsi(close, 14)["rsi"]
    assert result.iloc[14:].eq(0.0).all()


def test_rsi_stays_within_bounds(ohlcv):
    result = tp.rsi(ohlcv["Close"], 14)["rsi"]
    finite = result.dropna()
    assert ((finite >= 0) & (finite <= 100)).all()


def test_rsi_warmup_is_period(ohlcv):
    result = tp.rsi(ohlcv["Close"], 14)["rsi"]
    assert result.iloc[:14].isna().all()
    assert result.iloc[14:].notna().all()


def test_rsi_flat_series_is_nan():
    index = pd.bdate_range("2025-01-06", periods=30)
    result = tp.rsi(pd.Series(100.0, index=index), 14)["rsi"]
    assert result.isna().all()


# ----------------------------------------------------------------------
# MACD
# ----------------------------------------------------------------------
def test_macd_histogram_is_line_minus_signal(ohlcv):
    result = tp.macd(ohlcv["Close"], 12, 26, 9)
    difference = result["macd"] - result["macd_signal"]
    pd.testing.assert_series_equal(result["macd_histogram"], difference, check_names=False)


def test_macd_line_is_ema_difference(ohlcv):
    close = ohlcv["Close"]
    result = tp.macd(close, 12, 26, 9)
    expected = tp.ema(close, 12)["ema"] - tp.ema(close, 26)["ema"]
    pd.testing.assert_series_equal(result["macd"], expected, check_names=False)


def test_macd_warmup(ohlcv):
    result = tp.macd(ohlcv["Close"], 12, 26, 9)
    assert result["macd"].iloc[:25].isna().all()
    assert result["macd"].iloc[25:].notna().all()
    assert result["macd_signal"].iloc[:33].isna().all()
    assert result["macd_signal"].iloc[33:].notna().all()


# ----------------------------------------------------------------------
# input validation
# ----------------------------------------------------------------------
def test_dataframe_input_rejected():
    df = make_ohlcv(30)
    with pytest.raises(DataValidationError, match="df\\['Close'\\]"):
        tp.sma(df, 20)


def test_nan_input_rejected():
    index = pd.bdate_range("2025-01-06", periods=30)
    series = pd.Series(np.linspace(1, 2, 30), index=index)
    series.iloc[5] = np.nan
    with pytest.raises(DataValidationError, match="non-finite"):
        tp.sma(series, 5)


def test_inf_input_rejected():
    index = pd.bdate_range("2025-01-06", periods=30)
    series = pd.Series(np.linspace(1, 2, 30), index=index)
    series.iloc[5] = np.inf
    with pytest.raises(DataValidationError, match="non-finite"):
        tp.sma(series, 5)


def test_non_numeric_input_rejected():
    with pytest.raises(DataValidationError, match="numeric"):
        tp.sma(["a", "b", "c"], 2)


@pytest.mark.parametrize(
    "call",
    [
        lambda ohlcv: tp.sma(ohlcv["Close"], 0),
        lambda ohlcv: tp.sma(ohlcv["Close"], 2.5),
        lambda ohlcv: tp.ema(ohlcv["Close"], -3),
        lambda ohlcv: tp.bollinger(ohlcv["Close"], 20, 0.0),
        lambda ohlcv: tp.macd(ohlcv["Close"], fast=0),
    ],
)
def test_invalid_parameters_rejected(call, ohlcv):
    with pytest.raises(DataValidationError):
        call(ohlcv)


def test_mismatched_lengths_rejected(ohlcv):
    with pytest.raises(DataValidationError, match="same length"):
        tp.vwap(ohlcv["High"], ohlcv["Low"], ohlcv["Close"], ohlcv["Volume"].iloc[:-3])
    with pytest.raises(DataValidationError, match="same length"):
        tp.atr(ohlcv["High"], ohlcv["Low"], ohlcv["Close"].iloc[:-3], 14)


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
def test_builtin_indicators_registered():
    names = available_indicators()
    for name in ("SMA", "EMA", "BB", "VWAP", "ATR", "RSI", "MACD"):
        assert name in names


def test_lookup_is_case_insensitive():
    assert get_indicator("ema").name == "EMA"
    assert get_indicator(" Ema ").name == "EMA"


def test_alias_lookup():
    assert get_indicator("BOLLINGER").name == "BB"
    assert get_indicator("boll").name == "BB"


def test_unknown_indicator_lists_available():
    with pytest.raises(ValueError, match="SMA"):
        get_indicator("NOPE")


def test_register_rejects_bad_placement():
    with pytest.raises(ValueError, match="placement"):
        register("BAD", lambda source: source, placement="sideways")


def test_register_rejects_empty_name():
    with pytest.raises(ValueError, match="non-empty"):
        register("   ", lambda source: source)


def test_register_rejects_non_callable():
    with pytest.raises(TypeError):
        register("WORSE", 42)


def test_register_as_decorator():
    @register("TESTDEC", placement="overlay")
    def test_indicator(source, period=5):
        return pd.DataFrame({"test": source.rolling(period).mean()})

    try:
        spec = get_indicator("testdec")
        assert spec.placement == "overlay"
    finally:
        pass  # registry cleanup not required for the test run


def test_register_replaces_existing():
    register("TESTRPL", lambda source: pd.DataFrame({"a": source}), placement="overlay")
    spec_before = get_indicator("TESTRPL")
    register("TESTRPL", lambda source: pd.DataFrame({"b": source}), placement="panel")
    spec_after = get_indicator("TESTRPL")
    assert spec_before is not spec_after
    assert spec_after.placement == "panel"
