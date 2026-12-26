import numpy as np
import pandas as pd
import pytest
from bokeh.models import HoverTool, Scatter

import tradingplot as tp
from helpers import make_ohlcv
from tradingplot.trades import (
    MARKER_ROLES,
    Trade,
    build_marker_frame,
    render_trade_markers,
)


# ----------------------------------------------------------------------
# Trade model
# ----------------------------------------------------------------------
def _position(**kwargs):
    direction = kwargs.get("direction", "long")
    defaults = dict(
        direction=direction,
        entry_price=100.0,
        sl=95.0 if direction == "long" else 105.0,
        tp=110.0 if direction == "long" else 90.0,
        entry_time="2025-01-06",
        exit_time="2025-01-20",
    )
    defaults.update(kwargs)
    return tp.Position(**defaults)


def test_trade_open_no_outcome():
    trade = Trade(position=_position(), size=10, number=1, is_open=True)
    assert trade.direction == "long"
    assert trade.is_profitable is None


def test_trade_profitable_from_pnl():
    trade = Trade(position=_position(exit_price=104.0), size=10, number=1, pnl=-5.0)
    # cash PnL takes precedence over per-unit price difference
    assert trade.is_profitable is False


def test_trade_profitable_from_prices():
    trade = Trade(position=_position(exit_price=104.0), size=10, number=1)
    assert trade.is_profitable is True


def test_trade_short_direction():
    trade = Trade(position=_position(direction="short"), size=-10, number=1)
    assert trade.direction == "short"


# ----------------------------------------------------------------------
# marker frame
# ----------------------------------------------------------------------
def _closed_trade(number=1, direction="long", size=10, pnl=50.0, return_pct=0.05):
    return Trade(
        position=_position(direction=direction, exit_price=104.0 if direction == "long" else 96.0),
        size=size,
        number=number,
        pnl=pnl,
        return_pct=return_pct,
        is_open=False,
    )


def _trades_frame():
    return pd.DataFrame(
        {
            "Size": [100, -100],
            "EntryBar": [2, 8],
            "ExitBar": [6, 12],
            "EntryPrice": [100.0, 102.0],
            "ExitPrice": [104.0, 103.5],
            "SL": [98.0, 104.0],
            "TP": [106.0, 98.0],
            "PnL": [400.0, -300.0],
            "ReturnPct": [0.04, -0.029],
        }
    )


def test_marker_frame_closed_trade_rows():
    frame = build_marker_frame([_closed_trade()])
    assert len(frame) == 2
    entry, exit_row = frame.iloc[0], frame.iloc[1]
    assert entry["kind"] == "Entry" and exit_row["kind"] == "Exit"
    assert entry["marker"] == "triangle"  # long entry -> arrow up
    assert exit_row["marker"] == "circle"
    assert entry["role"] == "entry_long"
    assert exit_row["role"] == "exit_win"
    assert entry["status"] == "Win" and exit_row["status"] == "Win"
    assert entry["size_text"] == "+10"
    assert "50.00" in entry["pnl_text"] and "+5.00%" in entry["return_text"]


def test_marker_frame_short_entry_points_down():
    trade = _closed_trade(direction="short", size=-10, pnl=-30.0, return_pct=-0.03)
    frame = build_marker_frame([trade])
    assert frame.iloc[0]["marker"] == "inverted_triangle"
    assert frame.iloc[0]["role"] == "entry_short"
    assert frame.iloc[1]["role"] == "exit_loss"
    assert frame.iloc[0]["size_text"] == "-10"
    assert frame.iloc[0]["status"] == "Loss"


def test_marker_frame_open_trade_has_no_exit():
    trade = Trade(position=_position(), size=10, number=1, is_open=True)
    frame = build_marker_frame([trade])
    assert len(frame) == 1
    assert frame.iloc[0]["kind"] == "Entry"
    assert frame.iloc[0]["status"] == "Open"


def test_marker_frame_open_trade_without_pnl():
    trade = Trade(position=_position(exit_price=None), size=10, number=1, pnl=None, is_open=True)
    frame = build_marker_frame([trade])
    assert frame.iloc[0]["pnl_text"] == "—"
    assert frame.iloc[0]["return_text"] == "—"


def test_marker_frame_positions_loss_color_key():
    losing = _closed_trade(pnl=-50.0, return_pct=-0.05)
    frame = build_marker_frame([losing])
    assert frame.iloc[1]["role"] == "exit_loss"
    assert frame.iloc[0]["status"] == "Loss"


def test_marker_frame_empty():
    assert build_marker_frame([]).empty


def test_marker_roles_all_defined():
    for role, spec in MARKER_ROLES.items():
        assert spec["marker"] in ("triangle", "inverted_triangle", "circle")
        assert spec["color"] in ("bull", "bear")


# ----------------------------------------------------------------------
# marker rendering
# ----------------------------------------------------------------------
def test_render_trade_markers(ohlcv):
    trade = _closed_trade()
    frame = build_marker_frame([trade])
    chart = tp.Chart(ohlcv, volume=False)
    source, renderer, hover = render_trade_markers(chart.figure, frame, theme=chart.theme)

    assert isinstance(source.data["x"][0], pd.Timestamp)
    assert renderer is not None
    assert isinstance(hover, HoverTool)
    scatter = [r for r in chart.figure.renderers if isinstance(r.glyph, Scatter)]
    assert len(scatter) == 1
    assert "color" in source.data  # theme-derived color column added
    names = [name for name, _ in hover.tooltips]
    assert {"Action", "Position", "Price", "Size", "PnL", "Return", "Time", "Status"} <= set(names)


def test_render_trade_markers_empty_frame(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    source, renderer, hover = render_trade_markers(
        chart.figure, build_marker_frame([]), theme=chart.theme
    )
    assert source is None and renderer is None and hover is None


def test_marker_colors_follow_theme(ohlcv):
    chart = tp.Chart(ohlcv, volume=False, bull_color="#00ff00", bear_color="#ff00ff")
    frame = build_marker_frame([_closed_trade(), _closed_trade(number=2, direction="short", size=-10, pnl=-30.0, return_pct=-0.03)])
    source, _, _ = render_trade_markers(chart.figure, frame, theme=chart.theme)
    colors = dict(zip(source.data["role"], source.data["color"]))
    assert colors["entry_long"] == "#00ff00"
    assert colors["exit_win"] == "#00ff00"
    assert colors["entry_short"] == "#ff00ff"
    assert colors["exit_loss"] == "#ff00ff"


# ----------------------------------------------------------------------
# Chart.add_trades options
# ----------------------------------------------------------------------
def test_add_trades_markers_only(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    converted = chart.add_trades(_trades_frame(), show_zones=False)
    assert len(converted) == 2
    assert chart.positions == ()  # zones skipped
    assert len(chart.trades) == 2
    scatters = [r for r in chart.figure.renderers if isinstance(r.glyph, Scatter)]
    assert len(scatters) == 1
    assert len(scatters[0].data_source.data["x"]) == 4


def test_add_trades_no_markers(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trades(_trades_frame(), show_markers=False)
    assert not [r for r in chart.figure.renderers if isinstance(r.glyph, Scatter)]
    assert len(chart.positions) == 2


def test_add_trades_labels_optional(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trades(_trades_frame(), show_labels=True)
    from bokeh.models import Label

    labels = [m for m in chart.figure.center if isinstance(m, Label)]
    assert labels
    chart2 = tp.Chart(ohlcv, volume=False)
    chart2.add_trades(_trades_frame())
    labels2 = [m for m in chart2.figure.center if isinstance(m, Label)]
    assert not labels2


def test_add_trades_single_marker_hover(ohlcv):
    from bokeh.models import HoverTool

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trades(_trades_frame())
    marker_hovers = [
        tool
        for tool in chart.figure.tools
        if isinstance(tool, HoverTool)
        and tool.renderers
        and not isinstance(tool.renderers, str)
        and len(tool.renderers) == 1
        and isinstance(tool.renderers[0].glyph, Scatter)
    ]
    assert len(marker_hovers) == 1


def test_add_trades_custom_marker_size(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trades(_trades_frame(), marker_size=14)
    scatter = next(r for r in chart.figure.renderers if isinstance(r.glyph, Scatter))
    assert scatter.glyph.size == 14


def test_add_trades_zone_hovers_disabled_by_default(ohlcv):
    from bokeh.models import HoverTool, Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trades(_trades_frame())
    zone_hovers = [
        tool
        for tool in chart.figure.tools
        if isinstance(tool, HoverTool)
        and tool.renderers
        and not isinstance(tool.renderers, str)
        and isinstance(tool.renderers[0].glyph, Quad)
    ]
    assert zone_hovers == []


def test_add_positions_with_position_list(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    positions = [
        tp.Position(direction="long", entry_price=101.0, sl=98.0, tp=107.0,
                    entry_time=ohlcv.index[1], exit_time=ohlcv.index[5]),
        tp.Position(direction="short", entry_price=102.0, sl=105.0, tp=98.0,
                    entry_time=ohlcv.index[6], exit_time=ohlcv.index[9]),
    ]
    chart.add_positions(positions)
    assert len(chart.positions) == 2


def test_add_positions_with_trade_list(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    trades = tp.trades_to_positions(_trades_frame(), index=ohlcv.index)
    chart.add_positions(trades)
    assert len(chart.positions) == 2


def test_add_positions_rejects_other_types(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(TypeError, match="add_positions"):
        chart.add_positions({"trade": 1})
    with pytest.raises(TypeError, match="add_positions"):
        chart.add_positions([{"trade": 1}])


def test_trades_property_immutable(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trades(_trades_frame())
    trades = chart.trades
    assert isinstance(trades, tuple)
    assert len(trades) == len(chart.trades)
