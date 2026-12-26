import pandas as pd
import pytest

from helpers import make_ohlcv
from tradingplot import DataValidationError, ensure_datetime_index, infer_bar_width_ms


def test_datetime_index_kept():
    df = make_ohlcv()
    result = ensure_datetime_index(df)
    assert isinstance(result.index, pd.DatetimeIndex)


def test_tz_aware_index_made_naive_utc():
    index = pd.date_range("2025-03-01 09:00", periods=5, freq="h", tz="Africa/Nairobi")
    df = make_ohlcv(index=index)
    result = ensure_datetime_index(df)
    assert result.index.tz is None
    assert result.index[0] == pd.Timestamp("2025-03-01 06:00")


def test_date_column_used_and_dropped():
    index = pd.bdate_range("2025-01-06", periods=20)
    df = make_ohlcv(index=index).reset_index(names="Date")
    result = ensure_datetime_index(df)
    assert isinstance(result.index, pd.DatetimeIndex)
    assert "Date" not in result.columns
    assert result.index[0] == index[0]


def test_datetime64_column_used_without_exact_name():
    index = pd.bdate_range("2025-01-06", periods=10)
    df = make_ohlcv(index=index).reset_index(drop=True)
    df["session_start"] = index
    result = ensure_datetime_index(df)
    assert isinstance(result.index, pd.DatetimeIndex)
    assert "session_start" not in result.columns


def test_numeric_date_column_rejected_with_hint():
    df = make_ohlcv().reset_index(drop=True)
    df["timestamp"] = [1_700_000_000 + i * 60 for i in range(len(df))]
    with pytest.raises(DataValidationError, match="pd.to_datetime"):
        ensure_datetime_index(df)


def test_unparseable_column_rejected():
    df = make_ohlcv().reset_index(drop=True)
    df["time"] = ["yesterday"] * len(df)
    with pytest.raises(DataValidationError, match="time"):
        ensure_datetime_index(df)


def test_missing_date_info_rejected():
    df = make_ohlcv().reset_index(drop=True)
    with pytest.raises(DataValidationError, match="DatetimeIndex"):
        ensure_datetime_index(df)


def test_original_frame_not_modified():
    index = pd.bdate_range("2025-01-06", periods=10)
    df = make_ohlcv(index=index)
    snapshot = df.copy(deep=True)
    ensure_datetime_index(df)
    pd.testing.assert_frame_equal(df, snapshot)


def test_infer_bar_width_daily():
    index = pd.bdate_range("2025-01-06", periods=10)
    assert infer_bar_width_ms(index) == pytest.approx(86_400_000.0)


def test_infer_bar_width_ignores_gaps():
    # 1-minute bars followed by a long gap; the median spacing wins.
    index = pd.DatetimeIndex(
        ["2025-01-06 09:00", "2025-01-06 09:01", "2025-01-06 09:02", "2025-01-06 12:00"]
    )
    assert infer_bar_width_ms(index) == pytest.approx(60_000.0)


def test_infer_bar_width_single_row_fallback():
    index = pd.DatetimeIndex(["2025-01-06"])
    assert infer_bar_width_ms(index) == pytest.approx(86_400_000.0)


def test_infer_bar_width_intraday():
    index = pd.date_range("2025-01-06 09:30", periods=8, freq="5min")
    assert infer_bar_width_ms(index) == pytest.approx(5 * 60_000.0)
