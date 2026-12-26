"""Integration tests against a real backtesting.py run plus hand-built edge cases."""

import numpy as np
import pandas as pd
import pytest
from bokeh.models import Scatter

import tradingplot as tp
from helpers import make_ohlcv
from tradingplot.errors import DataValidationError
from tradingplot.integration.backtesting import trades_to_positions

bt = pytest.importorskip("backtesting")


# ----------------------------------------------------------------------
# a real backtesting.py run, executed once for the whole module
# ----------------------------------------------------------------------
def _build_data(rows=400, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2025-01-06", periods=rows)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1.2, rows)), index=index)
    open_ = close + rng.normal(0, 0.3, rows)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) + np.abs(rng.normal(0.8, 0.3, rows)),
            "Low": np.minimum(open_, close) - np.abs(rng.normal(0.8, 0.3, rows)),
            "Close": close,
            "Volume": rng.uniform(10_000, 100_000, rows),
        },
        index=index,
    )


@pytest.fixture(scope="module")
def backtest_run():
    from backtesting import Backtest, Strategy
    from backtesting.lib import crossover
    from backtesting.test import SMA

    class SmaCross(Strategy):
        n1, n2 = 10, 30
        sl_pct, tp_pct = 0.03, 0.08

        def init(self):
            self.sma1 = self.I(SMA, self.data.Close, self.n1)
            self.sma2 = self.I(SMA, self.data.Close, self.n2)

        def next(self):
            price = self.data.Close[-1]
            if crossover(self.sma1, self.sma2):
                self.buy(size=10, sl=price * (1 - self.sl_pct), tp=price * (1 + self.tp_pct))
            elif crossover(self.sma2, self.sma1):
                self.sell(size=10, sl=price * (1 + self.sl_pct), tp=price * (1 - self.tp_pct))

    data = _build_data()
    bt = Backtest(data, SmaCross, cash=10_000)
    with pytest.warns(UserWarning):
        stats = bt.run()
    return {"data": data, "stats": stats, "trades": stats["_trades"]}


def test_real_trades_convert(backtest_run):
    trades = backtest_run["trades"]
    converted = trades_to_positions(trades, index=backtest_run["data"].index)
    assert len(converted) == len(trades)
    assert len(converted) > 0


def test_real_direction_from_size(backtest_run):
    trades = backtest_run["trades"]
    converted = trades_to_positions(trades, index=backtest_run["data"].index)
    for trade, size in zip(converted, trades["Size"]):
        assert trade.direction == ("long" if size > 0 else "short")
    assert {trade.direction for trade in converted} == {"long", "short"}  # both sides occur


def test_real_times_and_prices(backtest_run):
    data = backtest_run["data"]
    trades = backtest_run["trades"]
    converted = trades_to_positions(trades, index=data.index)
    for trade, row in zip(converted, trades.itertuples(index=False)):
        assert trade.position.entry_time == pd.Timestamp(row.EntryTime)
        assert trade.position.entry_price == pytest.approx(row.EntryPrice)
        assert trade.position.exit_price == pytest.approx(row.ExitPrice)
        # same-bar exits are extended half a bar for visibility
        if row.ExitBar == row.EntryBar:
            pass
        else:
            assert trade.position.exit_time == pd.Timestamp(row.ExitTime)
        assert trade.position.sl == pytest.approx(row.SL)
        assert trade.position.tp == pytest.approx(row.TP)
        assert trade.pnl == pytest.approx(row.PnL)
        assert trade.return_pct == pytest.approx(row.ReturnPct)


def test_real_bar_index_mapping(backtest_run):
    data = backtest_run["data"]
    trades = backtest_run["trades"]
    converted = trades_to_positions(trades, index=data.index)
    for trade, row in zip(converted, trades.itertuples(index=False)):
        assert trade.position.entry_time == pd.Timestamp(data.index[int(row.EntryBar)])


def test_real_chart_end_to_end(backtest_run):
    chart = tp.Chart(backtest_run["data"], volume=True, title="backtest")
    converted = chart.add_trades(backtest_run["trades"])

    assert len(chart.trades) == len(converted)
    assert len(chart.positions) == len(converted)
    scatters = [r for r in chart.figure.renderers if isinstance(r.glyph, Scatter)]
    assert len(scatters) == 1
    markers = scatters[0].data_source.data
    # one entry + one exit marker per trade
    assert len(markers["x"]) == 2 * len(converted)
    assert set(markers["kind"]) == {"Entry", "Exit"}
    assert set(markers["status"]) <= {"Win", "Loss"}
    # profitable and losing trades are distinguished
    assert "Win" in set(markers["status"]) and "Loss" in set(markers["status"])


def test_real_add_positions_alias(backtest_run):
    chart = tp.Chart(backtest_run["data"], volume=False)
    converted = chart.add_positions(backtest_run["stats"]["_trades"])
    assert len(converted) == len(backtest_run["trades"])
    assert len(chart.positions) == len(backtest_run["trades"])


# ----------------------------------------------------------------------
# hand-built frames: edge cases
# ----------------------------------------------------------------------
@pytest.fixture
def index():
    return pd.bdate_range("2025-01-06", periods=30)


def make_trades(**overrides):
    rows = {
        "Size": [100, -100],
        "EntryBar": [2, 8],
        "ExitBar": [6, 12],
        "EntryPrice": [100.0, 102.0],
        "ExitPrice": [104.0, 103.5],
        "SL": [98.0, 104.0],
        "TP": [106.0, 98.0],
        "PnL": [400.0, -300.0],
        "ReturnPct": [0.04, -0.029],
        "EntryTime": pd.NaT,
        "ExitTime": pd.NaT,
    }
    rows.update(overrides)
    return pd.DataFrame(rows)


def test_basic_conversion(index):
    converted = trades_to_positions(make_trades(), index=index)
    assert len(converted) == 2
    first, second = converted
    assert first.direction == "long"
    assert second.direction == "short"
    assert first.position.entry_time == index[2]
    assert first.position.exit_time == index[6]
    assert first.position.sl == 98.0
    assert first.position.tp == 106.0
    assert first.pnl == 400.0
    assert first.return_pct == 0.04
    assert first.is_open is False
    assert first.is_profitable is True
    assert second.is_profitable is False


def test_empty_trades_return_empty_list(index):
    assert trades_to_positions(make_trades().iloc[:0], index=index) == []


def test_missing_sl_tp_columns(index):
    frame = make_trades().drop(columns=["SL", "TP"])
    converted = trades_to_positions(frame, index=index)
    assert all(trade.position.sl is None for trade in converted)
    assert all(trade.position.tp is None for trade in converted)


def test_nan_sl_tp_tolerated(index):
    frame = make_trades(SL=[np.nan, 104.0], TP=[106.0, np.nan])
    converted = trades_to_positions(frame, index=index)
    assert converted[0].position.sl is None
    assert converted[0].position.tp == 106.0
    assert converted[1].position.sl == 104.0
    assert converted[1].position.tp is None


def test_open_trade_no_exit_bar(index):
    frame = make_trades(
        ExitBar=[6, np.nan], ExitPrice=[104.0, np.nan],
        PnL=[400.0, np.nan], ReturnPct=[0.04, np.nan],
    )
    converted = trades_to_positions(frame, index=index)
    assert converted[0].is_open is False
    assert converted[1].is_open is True
    assert converted[1].position.exit_time == index[-1]
    assert converted[1].position.exit_price is None
    assert converted[1].pnl is None
    assert converted[1].is_profitable is None


def test_open_trade_entered_on_last_bar(index):
    frame = pd.DataFrame(
        {
            "Size": [10],
            "EntryBar": [29],
            "ExitBar": [np.nan],
            "EntryPrice": [100.0],
            "ExitPrice": [np.nan],
            "SL": [np.nan],
            "TP": [np.nan],
            "PnL": [np.nan],
            "ReturnPct": [np.nan],
        }
    )
    converted = trades_to_positions(frame, index=index)
    trade = converted[0]
    assert trade.is_open is True
    assert trade.position.exit_time > trade.position.entry_time  # half-bar projection


def test_same_bar_entry_exit_extended(index):
    frame = make_trades(EntryBar=[2, 8], ExitBar=[2, 12])
    converted = trades_to_positions(frame, index=index)
    assert converted[0].position.exit_time > converted[0].position.entry_time


def test_time_columns_preferred(index):
    frame = make_trades(
        EntryTime=[pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-16")],
        ExitTime=[pd.Timestamp("2025-01-16"), pd.Timestamp("2025-01-24")],
    )
    converted = trades_to_positions(frame, index=index)
    assert converted[0].position.entry_time == pd.Timestamp("2025-01-10")
    assert converted[0].position.exit_time == pd.Timestamp("2025-01-16")


def test_nat_time_columns_fall_back_to_bars(index):
    frame = make_trades(EntryTime=[pd.NaT, pd.NaT], ExitTime=[pd.NaT, pd.NaT])
    converted = trades_to_positions(frame, index=index)
    assert converted[0].position.entry_time == index[2]
    assert converted[1].position.exit_time == index[12]


def test_no_time_columns_at_all(index):
    frame = make_trades().drop(columns=["EntryTime", "ExitTime"])
    converted = trades_to_positions(frame, index=index)
    assert converted[0].position.entry_time == index[2]


def test_index_required_for_bar_mapping():
    frame = make_trades(EntryTime=[pd.NaT, pd.NaT], ExitTime=[pd.NaT, pd.NaT])
    with pytest.raises(DataValidationError, match="DatetimeIndex"):
        trades_to_positions(frame)


def test_index_not_required_with_full_times(index):
    frame = make_trades(
        EntryTime=[pd.Timestamp("2025-01-10"), pd.Timestamp("2025-01-16")],
        ExitTime=[pd.Timestamp("2025-01-16"), pd.Timestamp("2025-01-24")],
    ).drop(columns=["EntryBar", "ExitBar"])
    converted = trades_to_positions(frame)
    assert converted[0].position.entry_time == pd.Timestamp("2025-01-10")
    assert converted[0].position.exit_time == pd.Timestamp("2025-01-16")


def test_missing_required_columns(index):
    with pytest.raises(DataValidationError, match="neither a usable EntryTime"):
        trades_to_positions(make_trades().drop(columns=["EntryBar"]), index=index)
    with pytest.raises(DataValidationError, match="Size"):
        trades_to_positions(make_trades().drop(columns=["Size"]), index=index)
    with pytest.raises(DataValidationError, match="EntryPrice"):
        trades_to_positions(make_trades().drop(columns=["EntryPrice"]), index=index)


def test_case_insensitive_columns(index):
    frame = make_trades().rename(
        columns={"Size": "SIZE", "EntryBar": "entry_bar_x" if False else "EntryBar"}
    )
    frame.columns = [column.upper() if column in ("Size", "EntryBar", "EntryPrice") else column for column in frame.columns]
    converted = trades_to_positions(frame, index=index)
    assert len(converted) == 2


def test_zero_size_rejected(index):
    frame = make_trades(Size=[0, -100])
    with pytest.raises(DataValidationError, match="Size"):
        trades_to_positions(frame, index=index)


def test_nan_size_rejected(index):
    frame = make_trades(Size=[np.nan, -100])
    with pytest.raises(DataValidationError, match="Size"):
        trades_to_positions(frame, index=index)


def test_missing_entry_price_rejected(index):
    frame = make_trades(EntryPrice=[np.nan, 102.0])
    with pytest.raises(DataValidationError, match="EntryPrice"):
        trades_to_positions(frame, index=index)


def test_entry_bar_out_of_range(index):
    frame = make_trades(EntryBar=[30, 8])
    with pytest.raises(DataValidationError, match="out of range"):
        trades_to_positions(frame, index=index)
    frame = make_trades(EntryBar=[-1, 8])
    with pytest.raises(DataValidationError, match="out of range"):
        trades_to_positions(frame, index=index)


def test_exit_bar_before_entry_bar(index):
    frame = make_trades(EntryBar=[8, 2])
    with pytest.raises(DataValidationError, match="before EntryBar"):
        trades_to_positions(frame, index=index)


def test_non_integral_bar_rejected(index):
    frame = make_trades(EntryBar=[2.5, 8])
    with pytest.raises(DataValidationError, match="integer bar index"):
        trades_to_positions(frame, index=index)


def test_integral_float_bars_accepted(index):
    frame = make_trades(EntryBar=[2.0, 8.0], ExitBar=[6.0, 12.0])
    converted = trades_to_positions(frame, index=index)
    assert converted[0].position.entry_time == index[2]


def test_wrong_side_sl_from_bad_data(index):
    # a long whose SL sits above entry is invalid and names the trade
    frame = make_trades(SL=[105.0, 104.0])
    with pytest.raises(DataValidationError, match="trade 1"):
        trades_to_positions(frame, index=index)


def test_not_a_dataframe():
    with pytest.raises(TypeError):
        trades_to_positions("not-a-frame")
    with pytest.raises(TypeError):
        trades_to_positions(None)


def test_extra_columns_ignored(index):
    frame = make_trades()
    frame["Commission"] = [1.0, 2.0]
    frame["Duration"] = pd.to_timedelta(["4D", "4D"])
    frame["Tag"] = ["a", "b"]
    frame["Indicator_X"] = [1.0, 2.0]
    converted = trades_to_positions(frame, index=index)
    assert len(converted) == 2


def test_no_pnl_columns(index):
    frame = make_trades().drop(columns=["PnL", "ReturnPct"])
    converted = trades_to_positions(frame, index=index)
    assert converted[0].pnl is None
    assert converted[0].return_pct is None
    # profitability still derivable from prices
    assert converted[0].is_profitable is True
    assert converted[1].is_profitable is False


def test_real_trades_carry_size_for_amounts(backtest_run):
    trades = backtest_run["trades"]
    converted = trades_to_positions(trades, index=backtest_run["data"].index)
    for trade, row in zip(converted, trades.itertuples(index=False)):
        assert trade.position.size == pytest.approx(abs(row.Size))
        if trade.position.tp is not None:
            assert trade.position.reward_amount == pytest.approx(abs(row.Size) * trade.position.reward)
