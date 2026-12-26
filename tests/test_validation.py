import numpy as np
import pandas as pd
import pytest

from helpers import make_ohlcv
from tradingplot import DataValidationError, validate_ohlcv


def test_valid_frame_passes(ohlcv):
    result = validate_ohlcv(ohlcv)
    assert list(result.columns) == ["open", "high", "low", "close", "volume"]
    assert isinstance(result.index, pd.DatetimeIndex)
    assert len(result) == len(ohlcv)
    assert (result.dtypes == "float64").all()


def test_column_names_case_insensitive():
    df = make_ohlcv().rename(
        columns={"Open": "OPEN", "High": "High", "Low": "low", "Close": "cLoSe", "Volume": "VOLUME"}
    )
    result = validate_ohlcv(df)
    assert list(result.columns) == ["open", "high", "low", "close", "volume"]


def test_missing_column_lists_problem():
    df = make_ohlcv().drop(columns=["Close"])
    with pytest.raises(DataValidationError, match="close"):
        validate_ohlcv(df)


def test_conflicting_duplicate_columns_rejected():
    df = make_ohlcv()
    df["close"] = df["Close"]
    with pytest.raises(DataValidationError, match="conflicting"):
        validate_ohlcv(df)


def test_non_numeric_column_rejected():
    df = make_ohlcv().astype({"Close": object})
    df["Close"] = "not-a-number"
    with pytest.raises(DataValidationError, match="close"):
        validate_ohlcv(df)


def test_nan_values_rejected(ohlcv):
    df = ohlcv.copy()
    df.iloc[3, df.columns.get_loc("High")] = np.nan
    with pytest.raises(DataValidationError, match="high"):
        validate_ohlcv(df)


def test_inf_values_rejected(ohlcv):
    df = ohlcv.copy()
    df.iloc[0, df.columns.get_loc("Low")] = np.inf
    with pytest.raises(DataValidationError, match="low"):
        validate_ohlcv(df)


def test_invalid_high_relationship(ohlcv):
    df = ohlcv.copy()
    df.iloc[5, df.columns.get_loc("High")] = df["Close"].iloc[5] - 1.0
    with pytest.raises(DataValidationError, match=r"max\(open, close\)"):
        validate_ohlcv(df)


def test_invalid_low_relationship(ohlcv):
    df = ohlcv.copy()
    df.iloc[2, df.columns.get_loc("Low")] = df["High"].iloc[2] + 1.0
    with pytest.raises(DataValidationError, match=r"min\(open, close\)"):
        validate_ohlcv(df)


def test_negative_volume_rejected(ohlcv):
    df = ohlcv.copy()
    df.iloc[2, df.columns.get_loc("Volume")] = -5.0
    with pytest.raises(DataValidationError, match="volume"):
        validate_ohlcv(df)


def test_volume_required_when_requested(ohlcv):
    df = ohlcv.drop(columns=["Volume"])
    with pytest.raises(DataValidationError, match="volume"):
        validate_ohlcv(df, require_volume=True)


def test_volume_optional_otherwise(ohlcv):
    df = ohlcv.drop(columns=["Volume"])
    result = validate_ohlcv(df)
    assert "volume" not in result.columns


def test_unsorted_rows_are_sorted():
    index = pd.bdate_range("2025-01-06", periods=30)
    df = make_ohlcv(index=index).iloc[::-1]
    result = validate_ohlcv(df)
    assert result.index.is_monotonic_increasing
    assert result.index[0] == index[0]


def test_empty_frame_rejected():
    with pytest.raises(DataValidationError, match="at least one row"):
        validate_ohlcv(pd.DataFrame())


def test_non_dataframe_rejected():
    with pytest.raises(TypeError, match="DataFrame"):
        validate_ohlcv({"open": [1, 2]})


def test_original_frame_not_modified(ohlcv):
    snapshot = ohlcv.copy(deep=True)
    validate_ohlcv(ohlcv)
    pd.testing.assert_frame_equal(ohlcv, snapshot)


def test_string_date_column_accepted():
    index = pd.bdate_range("2025-01-06", periods=40)
    df = make_ohlcv(index=index).reset_index().rename(columns={"index": "Date"})
    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
    result = validate_ohlcv(df)
    assert isinstance(result.index, pd.DatetimeIndex)
    assert list(result.columns) == ["open", "high", "low", "close", "volume"]
    assert result.index[0] == index[0]
