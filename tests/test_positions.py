import numpy as np
import pandas as pd
import pytest
from bokeh.models import HoverTool, Label, Line, Quad

import tradingplot as tp
from helpers import make_ohlcv
from tradingplot.errors import DataValidationError
from tradingplot.positions import Position


def _glyphs(fig, glyph_type):
    return [r for r in fig.renderers if isinstance(r.glyph, glyph_type)]


def _labels(fig):
    return [m for m in fig.center if isinstance(m, Label)]


def _dash_is(value, name):
    """Bokeh normalizes dash names to on/off lists ('solid' -> [])."""
    lengths = {"solid": [], "dashed": [6], "dotted": [2, 4], "dotdash": [2, 4, 6, 4],
               "dashdot": [6, 4, 2, 4]}
    return value == name or value == list(lengths[name])


def _label_texts(fig):
    return [label.text for label in _labels(fig)]


# ----------------------------------------------------------------------
# Position model
# ----------------------------------------------------------------------
def test_long_position_derived_quantities():
    position = Position(
        direction="long",
        entry_price=2450.0,
        sl=2440.0,
        tp=2470.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
    )
    assert position.risk == pytest.approx(10.0)
    assert position.reward == pytest.approx(20.0)
    assert position.rr == pytest.approx(2.0)
    assert position.rr_text() == "1:2.00"
    assert position.pnl is None
    assert position.is_profitable is None
    assert position.display_name == "LONG"


def test_short_position_derived_quantities():
    position = Position(
        direction="short",
        entry_price=100.0,
        sl=103.0,
        tp=97.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
    )
    assert position.risk == pytest.approx(3.0)
    assert position.reward == pytest.approx(3.0)
    assert position.rr == pytest.approx(1.0)
    assert position.pnl is None


def test_pnl_and_profitability_long():
    position = Position(
        direction="long",
        entry_price=100.0,
        sl=95.0,
        tp=110.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
        exit_price=108.0,
    )
    assert position.pnl == pytest.approx(8.0)
    assert position.is_profitable is True


def test_pnl_and_profitability_short():
    position = Position(
        direction="short",
        entry_price=100.0,
        sl=None,
        tp=None,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
        exit_price=90.0,
    )
    assert position.pnl == pytest.approx(10.0)
    assert position.is_profitable is True


def test_losing_trade_profitability():
    position = Position(
        direction="long",
        entry_price=100.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
        exit_price=95.0,
    )
    assert position.pnl == pytest.approx(-5.0)
    assert position.is_profitable is False


def test_label_overrides_direction_text():
    position = Position(
        direction="long",
        entry_price=100.0,
        sl=95.0,
        tp=110.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
        label="Scalp #1",
    )
    assert position.display_name == "Scalp #1"


def test_position_times_coerced():
    position = Position(
        direction="long",
        entry_price=1.0,
        sl=0.5,
        tp=2.0,
        entry_time="2025-01-06 09:00",
        exit_time=np.datetime64("2025-01-07 12:00"),
    )
    assert position.entry_time == pd.Timestamp("2025-01-06 09:00")
    assert position.exit_time == pd.Timestamp("2025-01-07 12:00")


def test_tz_aware_times_made_naive_utc():
    position = Position(
        direction="long",
        entry_price=1.0,
        sl=0.5,
        tp=2.0,
        entry_time=pd.Timestamp("2025-01-06 09:00", tz="Africa/Nairobi"),
        exit_time=pd.Timestamp("2025-01-07 17:00", tz="Africa/Nairobi"),
    )
    assert position.entry_time.tz is None
    assert position.entry_time == pd.Timestamp("2025-01-06 06:00")


def test_direction_normalization():
    position = Position(
        direction=" LONG ",
        entry_price=1.0,
        sl=0.5,
        tp=2.0,
        entry_time="2025-01-06",
        exit_time="2025-01-07",
    )
    assert position.direction == "long"


def test_missing_rr_text():
    position = Position(
        direction="long",
        entry_price=1.0,
        sl=None,
        tp=None,
        entry_time="2025-01-06",
        exit_time="2025-01-07",
    )
    assert position.rr is None
    assert "—" in position.rr_text()


# ----------------------------------------------------------------------
# Position validation
# ----------------------------------------------------------------------
def _make(direction="long", entry=100.0, sl=None, tp=None, entry_time="2025-01-06",
          exit_time="2025-01-20", **kwargs):
    # direction-appropriate defaults so validation cases test what they intend
    if sl is None:
        sl = 95.0 if direction == "long" else 105.0
    if tp is None:
        tp = 110.0 if direction == "long" else 90.0
    return Position(
        direction=direction,
        entry_price=entry,
        sl=sl,
        tp=tp,
        entry_time=entry_time,
        exit_time=exit_time,
        **kwargs,
    )


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"direction": "down"}, "direction"),
        ({"direction": 42}, "direction"),
        ({"entry": None}, "entry price is required"),
        ({"entry": "100"}, "must be a number"),
        ({"entry": float("nan")}, "must be finite"),
        ({"entry": float("inf")}, "must be finite"),
        ({"entry": True}, "must be a number"),
        ({"sl": 100.0}, "must differ from the entry"),
        ({"tp": 100.0}, "must differ from the entry"),
        ({"direction": "long", "sl": 105.0}, "must be below the entry"),
        ({"direction": "long", "tp": 95.0}, "must be above the entry"),
        ({"direction": "short", "sl": 95.0}, "must be above the entry"),
        ({"direction": "short", "tp": 105.0}, "must be below the entry"),
        ({"exit_time": "2025-01-06"}, "must be after entry_time"),
        ({"entry_time": "not-a-date"}, "could not be parsed"),
        ({"exit_time": None}, "exit_time is missing"),
    ],
)
def test_position_validation_errors(kwargs, match):
    with pytest.raises(DataValidationError, match=match):
        _make(**kwargs)


def test_position_without_sl_and_tp_is_valid():
    position = Position(
        direction="long",
        entry_price=100.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
    )
    assert position.sl is None and position.tp is None
    assert position.risk is None and position.reward is None


def test_position_is_immutable():
    position = _make()
    with pytest.raises(Exception):
        position.entry_price = 1.0


def test_position_repr():
    position = _make()
    assert "long" in repr(position) and "2025-01-06" in repr(position)


# ----------------------------------------------------------------------
# add_long_position rendering
# ----------------------------------------------------------------------
def test_add_long_position_renders_zones_lines_labels(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    index = ohlcv.index
    position = chart.add_long_position(
        entry=101.0, sl=98.0, tp=107.0,
        entry_time=index[10], exit_time=index[20],
    )

    quads = _glyphs(chart.figure, Quad)
    assert len(quads) == 1  # one source-backed renderer with both zones
    source = quads[0].data_source
    assert sorted(source.data["zone"]) == ["reward", "risk"]
    # risk zone: entry -> sl; reward zone: entry -> tp
    risk_row = source.data["zone"].index("risk")
    assert source.data["top"][risk_row] == pytest.approx(101.0)
    assert source.data["bottom"][risk_row] == pytest.approx(98.0)
    reward_row = source.data["zone"].index("reward")
    assert source.data["top"][reward_row] == pytest.approx(107.0)
    assert source.data["bottom"][reward_row] == pytest.approx(101.0)
    assert source.data["left"][risk_row] == index[10]
    assert source.data["right"][risk_row] == index[20]

    lines = _glyphs(chart.figure, Line)[-3:]
    assert [line.data_source.data["y"][0] for line in lines] == [101.0, 98.0, 107.0]

    texts = _label_texts(chart.figure)
    assert any("LONG" in text and "1:2.00" in text for text in texts)
    assert any("101.00" == text for text in texts)
    assert any("SL 98.00" in text for text in texts)
    assert any("TP 107.00" in text for text in texts)
    assert any("2025-01-20" in text for text in texts)  # exit timestamp shown

    assert position in chart.positions
    assert isinstance(position, Position)


def test_long_position_zone_colors(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    source = _glyphs(chart.figure, Quad)[0].data_source
    colors = dict(zip(source.data["zone"], source.data["fill_color"]))
    assert colors["risk"] == tp.DARK.bear_color  # red
    assert colors["reward"] == tp.DARK.bull_color  # green


def test_short_position_zone_geometry_mirrored(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_short_position(entry=100.0, sl=104.0, tp=96.0,
                             entry_time=ohlcv.index[5], exit_time=ohlcv.index[15])
    source = _glyphs(chart.figure, Quad)[0].data_source
    risk_row = source.data["zone"].index("risk")
    assert source.data["top"][risk_row] == pytest.approx(104.0)  # above entry
    assert source.data["bottom"][risk_row] == pytest.approx(100.0)
    reward_row = source.data["zone"].index("reward")
    assert source.data["top"][reward_row] == pytest.approx(100.0)
    assert source.data["bottom"][reward_row] == pytest.approx(96.0)  # below entry


def test_short_position_label_reads_SHORT(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_short_position(entry=100.0, sl=104.0, tp=96.0,
                             entry_time=ohlcv.index[5], exit_time=ohlcv.index[15])
    assert any("SHORT" in text for text in _label_texts(chart.figure))


def test_bar_index_times_map_to_timestamps(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    position = chart.add_long_position(entry=101.0, sl=99.0, tp=103.0,
                                       entry_time=5, exit_time=12)
    assert position.entry_time == ohlcv.index[5]
    assert position.exit_time == ohlcv.index[12]


def test_invalid_bar_index_rejected(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="bar index"):
        chart.add_long_position(entry=101.0, sl=99.0, tp=103.0,
                                entry_time=len(ohlcv), exit_time=len(ohlcv) + 1)
    with pytest.raises(DataValidationError, match="bar index"):
        chart.add_long_position(entry=101.0, sl=99.0, tp=103.0,
                                entry_time=-1, exit_time=5)


def test_unparseable_time_rejected(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="entry_time"):
        chart.add_long_position(entry=101.0, sl=99.0, tp=103.0,
                                entry_time="sometime", exit_time=10)


def test_tz_aware_time_converted(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    position = chart.add_long_position(
        entry=101.0, sl=99.0, tp=103.0,
        entry_time=pd.Timestamp("2025-01-10 12:00", tz="Africa/Nairobi"),
        exit_time=pd.Timestamp("2025-01-13 12:00", tz="Africa/Nairobi"),
    )
    assert position.entry_time == pd.Timestamp("2025-01-10 09:00")
    assert position.entry_time.tz is None


def test_entry_only_position(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    position = chart.add_long_position(entry=101.0, sl=None, tp=None,
                                       entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    assert len(_glyphs(chart.figure, Quad)) == 0  # no zones
    assert len(_glyphs(chart.figure, Line)) == 1  # entry line only
    texts = _label_texts(chart.figure)
    assert any("LONG" in text for text in texts)
    # info panel shows placeholders, but no real SL/TP price labels or zones
    assert not any("SL 98" in text for text in texts)
    assert not any("TP 107" in text for text in texts)
    assert not any(text.startswith("Stop ") for text in texts)
    assert not any(text.startswith("Target ") for text in texts)


def test_entry_only_rr_is_dash(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=None, tp=104.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    assert any("—" in text for text in _label_texts(chart.figure))


def test_exit_price_draws_exit_line_and_label(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0, exit_price=105.5,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    exit_lines = [
        line for line in _glyphs(chart.figure, Line)
        if line.data_source.data["y"][0] == pytest.approx(105.5)
    ]
    assert len(exit_lines) == 1
    assert any("Exit 105.50" in text for text in _label_texts(chart.figure))


def test_position_hover_tool(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    position_hovers = [
        tool for tool in chart.figure.tools
        if isinstance(tool, HoverTool)
        and any(name == "Position" for name, _ in tool.tooltips)
    ]
    assert len(position_hovers) == 1
    names = [name for name, _ in position_hovers[0].tooltips]
    assert {"Position", "Entry", "Stop", "Target", "R:R", "Profit", "Loss", "PnL",
            "Entry time", "Exit time", "Exit price"} <= set(names)


def test_custom_label_option(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            label="Breakout long")
    assert any("Breakout long" in text for text in _label_texts(chart.figure))


def test_show_labels_false(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            show_labels=False)
    assert not _labels(chart.figure)
    assert len(_glyphs(chart.figure, Line)) == 3  # lines still drawn


def test_custom_price_format(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            price_format="{:.0f}")
    assert any(text == "101" for text in _label_texts(chart.figure))


def test_invalid_render_options(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="zone_alpha"):
        chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                                entry_time=1, exit_time=2, zone_alpha=0)
    with pytest.raises(ValueError, match="line_width"):
        chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                                entry_time=1, exit_time=2, line_width=-1)
    with pytest.raises(ValueError, match="price_format"):
        chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                                entry_time=1, exit_time=2, price_format="{oops}")


def test_invalid_times_for_direct_add(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="after entry_time"):
        chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                                entry_time=ohlcv.index[20], exit_time=ohlcv.index[10])


# ----------------------------------------------------------------------
# multiple / overlapping positions
# ----------------------------------------------------------------------
def test_multiple_overlapping_positions(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    index = ohlcv.index
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=index[10], exit_time=index[30])
    chart.add_short_position(entry=101.5, sl=104.0, tp=97.0,
                             entry_time=index[20], exit_time=index[25])
    chart.add_long_position(entry=102.0, sl=100.0, tp=None,
                            entry_time=index[35], exit_time=index[40])

    assert len(chart.positions) == 3
    assert len(_glyphs(chart.figure, Quad)) == 3  # third position: risk zone only
    # level lines: 3 + 3 + 2 (entry + SL)
    assert len(_glyphs(chart.figure, Line)) == 8


def test_add_position_with_position_instance(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    position = _make(entry_time=ohlcv.index[3], exit_time=ohlcv.index[9])
    returned = chart.add_position(position)
    assert returned is position
    assert chart.positions == (position,)
    assert len(_glyphs(chart.figure, Quad)) == 1


def test_add_position_rejects_non_position(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(TypeError, match="Position"):
        chart.add_position({"entry": 1})


def test_positions_property_is_tuple(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    assert chart.positions == ()
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=1, exit_time=2)
    assert isinstance(chart.positions, tuple)


# ----------------------------------------------------------------------
# integrity & persistence
# ----------------------------------------------------------------------
def test_input_frame_not_modified_after_positions(ohlcv):
    snapshot = ohlcv.copy(deep=True)
    chart = tp.Chart(ohlcv)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=1, exit_time=10)
    chart.add_short_position(entry=101.5, sl=104.0, tp=97.0,
                             entry_time=11, exit_time=20)
    pd.testing.assert_frame_equal(ohlcv, snapshot)


def test_repr_counts_positions(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=1, exit_time=2)
    assert "positions=1" in repr(chart)


def test_save_with_positions(tmp_path, ohlcv):
    chart = tp.Chart(ohlcv, title="with positions")
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=1, exit_time=10)
    chart.add_short_position(entry=101.5, sl=104.0, tp=97.0,
                             entry_time=11, exit_time=20)
    path = chart.save(tmp_path / "positions.html")
    assert path.exists()
    assert "bokeh" in path.read_text(encoding="utf-8").lower()


def test_positions_work_alongside_indicators(ohlcv):
    chart = tp.Chart(ohlcv, title="combo")
    chart.add_indicator("EMA", ohlcv["Close"], color="orange", period=21)
    chart.add_indicator("RSI", ohlcv["Close"], panel=True)
    chart.add_long_position(entry=101.0, sl=98.0, tp=107.0,
                            entry_time=1, exit_time=10)
    assert len(chart.positions) == 1
    assert len(chart.layout.children) == 3  # price, volume, RSI


# ======================================================================
# TradingView-parity: zones, amounts, info panel, exit handling
# ======================================================================
from tradingplot.positions import (
    position_info_lines,
    potential_text,
    realized_pnl_text,
)


def _position_record():
    return Position(
        direction="long",
        entry_price=100.0,
        sl=95.0,
        tp=110.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
        size=10.0,
    )


def test_take_profit_zone_label_shows_profit_and_pct(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    texts = _label_texts(chart.figure)
    # reward = 10 price units = +10% of entry
    assert any(text.startswith("Target +10.00 (+10.00%)") for text in texts)
    assert any(text.startswith("Stop -5.00 (-5.00%)") for text in texts)


def test_zone_labels_are_separate_from_price_labels(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    texts = _label_texts(chart.figure)
    assert any(text == "TP 110.00" for text in texts)      # price label
    assert any(text.startswith("Target ") for text in texts)  # amount label
    assert any(text == "SL 95.00" for text in texts)
    assert any(text.startswith("Stop ") for text in texts)


def test_short_zone_labels_mirror(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_short_position(entry=100.0, sl=104.0, tp=96.0,
                             entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    texts = _label_texts(chart.figure)
    # potential profit/risk are signed amounts: gains positive, losses negative
    assert any(text.startswith("Target +4.00 (+4.00%)") for text in texts)
    assert any(text.startswith("Stop -4.00 (-4.00%)") for text in texts)


def test_zone_amounts_use_account_currency_when_sized(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    position = Position(
        direction="long", entry_price=100.0, sl=95.0, tp=110.0,
        entry_time=ohlcv.index[10], exit_time=ohlcv.index[20], size=25.0,
    )
    chart.add_position(position)
    texts = _label_texts(chart.figure)
    # 25 units * 10 reward = 250; 25 units * 5 risk = 125
    assert any(text.startswith("Target +250.00 (+10.00%)") for text in texts)
    assert any(text.startswith("Stop -125.00 (-5.00%)") for text in texts)


def test_position_size_validation():
    with pytest.raises(DataValidationError, match="size"):
        _make(size=-5)
    with pytest.raises(DataValidationError, match="size"):
        _make(size=0)
    with pytest.raises(DataValidationError, match="size"):
        _make(size="lots")


def test_info_panel_contains_all_required_fields(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_position(
        Position(direction="long", entry_price=100.0, sl=95.0, tp=110.0,
                 exit_price=107.5, size=10.0,
                 entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    )
    box = next(text for text in _label_texts(chart.figure) if "\n" in text)
    lines = box.split("\n")
    assert lines[0].startswith("LONG · 1:2.00")
    assert "Entry 100.00" in lines
    assert "SL 95.00" in lines
    assert "TP 110.00" in lines
    # amounts in account currency (size=10): 10 units x +10 reward, x -5 risk
    assert "Profit +100.00 (+10.00%)" in lines
    assert "Loss -50.00 (-5.00%)" in lines
    assert "PnL +7.50 (+75.00)" in lines  # per-unit and account currency
    assert any("2025-01-20" in line for line in lines)  # exit timestamp


def test_info_panel_pnl_per_unit_without_size(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0, exit_price=103.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    box = next(text for text in _label_texts(chart.figure) if "\n" in text)
    assert "PnL +3.00" in box
    assert "(" not in [line for line in box.split("\n") if line.startswith("PnL")][0]


def test_short_info_panel(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_short_position(entry=100.0, sl=104.0, tp=96.0, exit_price=97.0,
                             entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    box = next(text for text in _label_texts(chart.figure) if "\n" in text)
    assert box.startswith("SHORT · 1:1.00")
    assert "Profit -" not in box  # potential profit is shown as positive amount
    assert "Profit +4.00 (+4.00%)" in box
    assert "Loss -4.00 (-4.00%)" in box
    assert "PnL +3.00" in box


def test_per_zone_alphas(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            tp_alpha=0.4, sl_alpha=0.1)
    source = _glyphs(chart.figure, Quad)[0].data_source
    alphas = dict(zip(source.data["zone"], source.data["fill_alpha"]))
    assert alphas["risk"] == pytest.approx(0.1)
    assert alphas["reward"] == pytest.approx(0.4)


def test_zone_alpha_default_applies_to_both(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            zone_alpha=0.3)
    source = _glyphs(chart.figure, Quad)[0].data_source
    assert set(float(a) for a in source.data["fill_alpha"]) == {0.3}


def test_zone_border_colors(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            tp_border_color="#00ff00", sl_border_color="#ff0000")
    source = _glyphs(chart.figure, Quad)[0].data_source
    borders = dict(zip(source.data["zone"], source.data["line_color"]))
    assert borders["reward"] == "#00ff00"
    assert borders["risk"] == "#ff0000"


def test_default_zone_borders_follow_theme(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    source = _glyphs(chart.figure, Quad)[0].data_source
    borders = dict(zip(source.data["zone"], source.data["line_color"]))
    assert borders["reward"] == tp.DARK.bull_color
    assert borders["risk"] == tp.DARK.bear_color


def test_entry_line_distinct_styling(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    lines = _glyphs(chart.figure, Line)
    entry = next(line for line in lines if line.data_source.data["y"][0] == pytest.approx(100.0))
    assert _dash_is(entry.glyph.line_dash, "solid")
    assert entry.glyph.line_color == tp.DARK.text
    assert entry.glyph.line_width == pytest.approx(1.5)
    # SL/TP stay dashed and thinner
    sl = next(line for line in lines if line.data_source.data["y"][0] == pytest.approx(95.0))
    assert _dash_is(sl.glyph.line_dash, "dashed")


def test_custom_entry_line(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            entry_line_color="#ffffff", entry_line_style="dotdash",
                            entry_line_width=2.5)
    entry = next(
        line for line in _glyphs(chart.figure, Line)
        if line.data_source.data["y"][0] == pytest.approx(100.0)
    )
    assert entry.glyph.line_color == "#ffffff"
    assert _dash_is(entry.glyph.line_dash, "dotdash")
    assert entry.glyph.line_width == pytest.approx(2.5)


def test_exit_marker_rendered(ohlcv):
    from bokeh.models import Scatter

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0, exit_price=105.5,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    scatters = _glyphs(chart.figure, Scatter)
    assert len(scatters) == 1
    source = scatters[0].data_source
    assert source.data["y"][0] == pytest.approx(105.5)
    assert source.data["x"][0] == ohlcv.index[20]  # at the actual exit candle
    assert "Exit 105.50" in source.data["label"][0]


def test_exit_marker_suppressible(ohlcv):
    from bokeh.models import Scatter

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0, exit_price=105.5,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            show_exit_marker=False)
    assert _glyphs(chart.figure, Scatter) == []
    chart2 = tp.Chart(ohlcv, volume=False)
    chart2.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                             entry_time=ohlcv.index[10], exit_time=ohlcv.index[20])
    assert _glyphs(chart2.figure, Scatter) == []  # no exit price -> no marker


def test_show_labels_gates_all_layers(ohlcv):
    from bokeh.models import Label as BokehLabel, Scatter

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0, exit_price=105.5,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            show_labels=False)
    assert _labels(chart.figure) == []
    assert _glyphs(chart.figure, Scatter) == []
    # zones and lines remain
    assert len(_glyphs(chart.figure, Quad)) == 1
    assert len(_glyphs(chart.figure, Line)) == 4


def test_selective_layers(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                            entry_time=ohlcv.index[10], exit_time=ohlcv.index[20],
                            show_zone_labels=True, show_info_box=False)
    texts = _label_texts(chart.figure)
    assert any(text.startswith("Target ") for text in texts)
    assert not any("\n" in text for text in texts)  # no info panel


def test_invalid_zone_style_options(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="tp_alpha"):
        chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                                entry_time=1, exit_time=2, tp_alpha=1.5)
    with pytest.raises(ValueError, match="sl_alpha"):
        chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                                entry_time=1, exit_time=2, sl_alpha=0)
    with pytest.raises(ValueError, match="border_width"):
        chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                                entry_time=1, exit_time=2, border_width=0)
    with pytest.raises(ValueError, match="style must be one of"):
        chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                                entry_time=1, exit_time=2, entry_line_style="wavy")
    with pytest.raises(ValueError, match="entry_line_width"):
        chart.add_long_position(entry=100.0, sl=95.0, tp=110.0,
                                entry_time=1, exit_time=2, entry_line_width=-1)


# ----------------------------------------------------------------------
# text helpers
# ----------------------------------------------------------------------
def test_potential_text_fallbacks():
    position = Position(direction="long", entry_price=100.0,
                        entry_time="2025-01-06", exit_time="2025-01-20")
    assert potential_text(position, "profit", "{:,.2f}") is None
    assert potential_text(position, "loss", "{:,.2f}") is None
    with pytest.raises(ValueError):
        potential_text(position, "bogus", "{:,.2f}")


def test_realized_pnl_text_none_without_exit():
    position = Position(direction="long", entry_price=100.0,
                        entry_time="2025-01-06", exit_time="2025-01-20")
    assert realized_pnl_text(position, "{:,.2f}") is None


def test_info_lines_helper():
    lines = position_info_lines(_position_record())
    assert lines[0] == "LONG · 1:2.00"
    assert "Profit +100.00 (+10.00%)" in lines  # size=10 -> currency amounts
    assert "Loss -50.00 (-5.00%)" in lines


def test_convenience_position_accepts_size(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    position = chart.add_long_position(
        entry=100.0, sl=95.0, tp=110.0,
        entry_time=ohlcv.index[10], exit_time=ohlcv.index[20], size=12.5,
    )
    assert position.size == pytest.approx(12.5)
    assert position.reward_amount == pytest.approx(125.0)
    short = chart.add_short_position(
        entry=100.0, sl=105.0, tp=90.0,
        entry_time=ohlcv.index[10], exit_time=ohlcv.index[20], size=2,
    )
    assert short.size == pytest.approx(2.0)
