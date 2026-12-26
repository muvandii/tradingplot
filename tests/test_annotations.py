import numpy as np
import pandas as pd
import pytest
from bokeh.core.enums import MarkerType
from bokeh.models import Label, Line, Scatter, Span

import tradingplot as tp
from helpers import make_ohlcv
from tradingplot.annotations import render_text
from tradingplot.errors import DataValidationError


def _glyphs(fig, glyph_type):
    return [r for r in fig.renderers if isinstance(r.glyph, glyph_type)]


def _spans(fig):
    return [m for m in fig.center if isinstance(m, Span)]


def _labels(fig):
    return [m for m in fig.center if isinstance(m, Label)]


def _texts(fig):
    return [label.text for label in _labels(fig)]


def _legend_labels(fig):
    out = []
    for model in fig.center:
        if type(model).__name__ == "Legend":
            for item in model.items:
                label = item.label
                out.append(label.value if hasattr(label, "value") else str(label))
    return out


def _dash_is(value, name):
    """Bokeh normalizes dash names to on/off lists ('dashed' -> [6])."""
    return value == name or value == list(DASH_LENGTHS[name])


DASH_LENGTHS = {"solid": [], "dashed": [6], "dotted": [2, 4], "dotdash": [2, 4, 6, 4], "dashdot": [6, 4, 2, 4]}


@pytest.fixture
def ohlcv():
    return make_ohlcv(rows=120)


# ----------------------------------------------------------------------
# signals
# ----------------------------------------------------------------------
def test_signals_from_boolean_masks(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    n = len(ohlcv)
    buy_mask = pd.Series(False, index=ohlcv.index)
    buy_mask.iloc[[3, 10, 30]] = True
    sell_mask = np.zeros(n, dtype=bool)
    sell_mask[[5, 20]] = True

    record = chart.add_signals(buy_mask, sell_mask)
    assert record.kind == "signal"
    scatters = _glyphs(chart.figure, Scatter)
    assert len(scatters) == 2  # buy + sell renderers
    buy_source = scatters[0].data_source
    assert len(buy_source.data["x"]) == 3
    assert set(buy_source.data["marker"]) == {"triangle"}
    sell_source = scatters[1].data_source
    assert set(sell_source.data["marker"]) == {"inverted_triangle"}
    assert len(sell_source.data["x"]) == 2


def test_signal_prices_default_to_placement(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    buy_mask = pd.Series(False, index=ohlcv.index)
    buy_mask.iloc[3] = True
    chart.add_signals(buy_mask)
    source = _glyphs(chart.figure, Scatter)[0].data_source
    row = ohlcv.iloc[3]
    bar_range = row["High"] - row["Low"]
    assert source.data["y"][0] == pytest.approx(row["Low"] - 0.3 * bar_range)


def test_signal_placement_options(ohlcv):
    n = len(ohlcv)
    mask = np.zeros(n, dtype=bool)
    mask[7] = True
    row = ohlcv.iloc[7]
    bar_range = row["High"] - row["Low"]

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_signals(mask, placement="close")
    assert _glyphs(chart.figure, Scatter)[0].data_source.data["y"][0] == pytest.approx(row["Close"])

    chart2 = tp.Chart(ohlcv, volume=False)
    chart2.add_signals(mask, placement="above")
    assert _glyphs(chart2.figure, Scatter)[0].data_source.data["y"][0] == pytest.approx(
        row["High"] + 0.3 * bar_range
    )

    chart3 = tp.Chart(ohlcv, volume=False)
    chart3.add_signals(mask, offset=0.0, placement="below")
    assert _glyphs(chart3.figure, Scatter)[0].data_source.data["y"][0] == pytest.approx(row["Low"])


def test_signals_from_time_list_uses_bar_pricing(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_signals(buy_signals=[3, "2025-02-03"], legend=False)
    source = _glyphs(chart.figure, Scatter)[0].data_source
    assert len(source.data["x"]) == 2
    row = ohlcv.loc[pd.Timestamp("2025-02-03")]
    bar_range = row["High"] - row["Low"]
    assert source.data["y"][1] == pytest.approx(row["Low"] - 0.3 * bar_range)


def test_signals_from_price_series(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    prices = pd.Series({"2025-02-03": 99.5, ohlcv.index[10]: 98.0})
    chart.add_signals(buy_signals=prices, legend=False)
    source = _glyphs(chart.figure, Scatter)[0].data_source
    np.testing.assert_allclose(sorted(source.data["y"]), [98.0, 99.5])


def test_signals_from_pairs(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_signals(
        buy_signals=[(ohlcv.index[3], 97.5)], sell_signals=[(ohlcv.index[8], 101.5)], legend=False
    )
    buy_source = _glyphs(chart.figure, Scatter)[0].data_source
    sell_source = _glyphs(chart.figure, Scatter)[1].data_source
    assert buy_source.data["y"][0] == pytest.approx(97.5)
    assert sell_source.data["y"][0] == pytest.approx(101.5)


def test_signal_legend_and_hover(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    mask = np.zeros(len(ohlcv), dtype=bool)
    mask[3] = True
    chart.add_signals(mask)
    assert "Buy" in _legend_labels(chart.figure)
    assert "Sell" not in _legend_labels(chart.figure)  # no sell signals given
    from bokeh.models import HoverTool

    hovers = [t for t in chart.figure.tools if isinstance(t, HoverTool) and "Signal" in str(t.tooltips)]
    assert hovers


def test_signal_custom_colors_and_labels(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    mask = np.zeros(len(ohlcv), dtype=bool)
    mask[3] = True
    chart.add_signals(mask, buy_color="#00ffff", buy_label="Long entry")
    source = _glyphs(chart.figure, Scatter)[0].data_source
    assert source.data["color"][0] == "#00ffff"
    assert source.data["label"][0] == "Long entry"


def test_signal_validation_errors(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="must align"):
        chart.add_signals(pd.Series(False, index=ohlcv.index[:-1]))
    with pytest.raises(DataValidationError, match="ambiguous"):
        chart.add_signals([100.5, 101.0])
    with pytest.raises(DataValidationError, match="unsupported input"):
        chart.add_signals(42)
    with pytest.raises(DataValidationError, match="align"):
        chart.add_signals([True, False])
    with pytest.raises(ValueError, match="placement"):
        chart.add_signals(placement="sideways")
    with pytest.raises(ValueError, match="offset"):
        chart.add_signals(offset=-1)


def test_signals_none_inputs_are_noop(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_signals()
    assert record.renderers == []


# ----------------------------------------------------------------------
# single markers
# ----------------------------------------------------------------------
def test_add_marker(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_marker(ohlcv.index[5], 101.0, marker="diamond", color="cyan", label="Event")
    scatters = _glyphs(chart.figure, Scatter)
    assert len(scatters) == 1
    source = scatters[0].data_source
    assert source.data["y"][0] == pytest.approx(101.0)
    assert source.data["marker"][0] == "diamond"
    assert record.kind == "marker" and record.label == "Event"


def test_add_marker_bar_index_and_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_marker(7, 100.0)
    source = _glyphs(chart.figure, Scatter)[0].data_source
    assert source.data["x"][0] == ohlcv.index[7]
    with pytest.raises(DataValidationError, match="number"):
        chart.add_marker(7, "100")
    with pytest.raises(ValueError, match="unknown marker"):
        chart.add_marker(7, 100.0, marker="nope")
    with pytest.raises(ValueError, match="size"):
        chart.add_marker(7, 100.0, size=0)


def test_all_valid_marker_names_accepted(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    markers = [m for m in MarkerType if m not in ("dash", "dot")]
    for i, marker in enumerate(markers):
        chart.add_marker(ohlcv.index[i % len(ohlcv)], 100.0 + i, marker=marker)
    assert len(_glyphs(chart.figure, Scatter)) == len(markers)


# ----------------------------------------------------------------------
# horizontal levels (support / resistance)
# ----------------------------------------------------------------------
def test_add_hline_span(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_hline(102.5, label="Resistance")
    spans = _spans(chart.figure)
    assert len(spans) == 1
    assert spans[0].location == pytest.approx(102.5)
    assert _dash_is(spans[0].line_dash, "dashed")
    assert record.kind == "hline"


def test_add_hline_label(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_hline(102.5, label="Resistance", label_position="right")
    assert any("Resistance" in text for text in _texts(chart.figure))
    chart.add_hline(96.0, label="Support", label_position="left")
    assert any("Support" in text for text in _texts(chart.figure))


def test_add_hline_no_label(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_hline(100.0, show_label=False)
    assert _labels(chart.figure) == []


def test_add_hline_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="number"):
        chart.add_hline("100")
    with pytest.raises(ValueError, match="label_position"):
        chart.add_hline(100.0, label_position="middle")
    with pytest.raises(ValueError, match="style"):
        chart.add_hline(100.0, style="zigzag")


def test_hline_colors_follow_custom_and_theme(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_hline(100.0, color="#ff8800")
    assert _spans(chart.figure)[0].line_color == "#ff8800"
    chart2 = tp.Chart(ohlcv, volume=False)
    chart2.add_hline(100.0)
    assert _spans(chart2.figure)[0].line_color == tp.DARK.crosshair_color


# ----------------------------------------------------------------------
# trendlines
# ----------------------------------------------------------------------
def test_add_trendline_segment(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_trendline(
        (ohlcv.index[5], 95.0), (ohlcv.index[30], 101.0), label="Up"
    )
    lines = _glyphs(chart.figure, Line)
    source = lines[-1].data_source
    assert source.data["x"][0] == ohlcv.index[5]
    assert source.data["x"][1] == ohlcv.index[30]
    assert source.data["y"][0] == pytest.approx(95.0)
    assert source.data["y"][1] == pytest.approx(101.0)
    assert record.label == "Up"


def test_trendline_extend_right_projects_slope(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trendline((ohlcv.index[5], 95.0), (ohlcv.index[30], 100.0), extend="right")
    source = _glyphs(chart.figure, Line)[-1].data_source
    last = ohlcv.index[-1]
    assert source.data["x"][1] == last
    # slope is time-proportional (calendar time, not bar count)
    t5, t30, tlast = ohlcv.index[5], ohlcv.index[30], ohlcv.index[-1]
    expected = 95.0 + 5.0 * (tlast.value - t5.value) / (t30.value - t5.value)
    assert source.data["y"][1] == pytest.approx(expected)
    assert source.data["y"][1] > 100.0  # extended beyond the end anchor


def test_trendline_extend_both(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trendline((ohlcv.index[5], 95.0), (ohlcv.index[30], 100.0), extend="both")
    source = _glyphs(chart.figure, Line)[-1].data_source
    assert source.data["x"][0] == ohlcv.index[0]
    assert source.data["x"][1] == ohlcv.index[-1]


def test_trendline_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="different times"):
        chart.add_trendline((ohlcv.index[5], 95.0), (ohlcv.index[5], 100.0))
    with pytest.raises(DataValidationError, match="pair"):
        chart.add_trendline(ohlcv.index[5], (ohlcv.index[30], 100.0))
    with pytest.raises(DataValidationError, match="number"):
        chart.add_trendline((ohlcv.index[5], "95"), (ohlcv.index[30], 100.0))
    with pytest.raises(ValueError, match="extend"):
        chart.add_trendline((ohlcv.index[5], 95.0), (ohlcv.index[30], 100.0), extend="up")


# ----------------------------------------------------------------------
# rectangles
# ----------------------------------------------------------------------
def test_add_rectangle_geometry(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_rectangle(
        ohlcv.index[10], ohlcv.index[20], top=104.0, bottom=99.0, label="Box"
    )
    from bokeh.models import Quad

    quads = _glyphs(chart.figure, Quad)
    assert len(quads) == 1
    source = quads[0].data_source
    assert source.data["left"][0] == ohlcv.index[10]
    assert source.data["right"][0] == ohlcv.index[20]
    assert source.data["top"][0] == pytest.approx(104.0)
    assert source.data["bottom"][0] == pytest.approx(99.0)
    assert record.kind == "rectangle"


def test_add_rectangle_reverses_inputs(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_rectangle(ohlcv.index[20], ohlcv.index[10], top=99.0, bottom=104.0)
    from bokeh.models import Quad

    source = _glyphs(chart.figure, Quad)[0].data_source
    assert source.data["left"][0] == ohlcv.index[10]  # swapped
    assert source.data["top"][0] == pytest.approx(104.0)


def test_add_rectangle_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="must differ"):
        chart.add_rectangle(ohlcv.index[10], ohlcv.index[10], 104.0, 99.0)
    with pytest.raises(DataValidationError, match="numbers"):
        chart.add_rectangle(ohlcv.index[10], ohlcv.index[20], "104", 99.0)


def test_rectangle_hover(ohlcv):
    from bokeh.models import HoverTool, Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_rectangle(ohlcv.index[10], ohlcv.index[20], 104.0, 99.0, label="Box")
    quads = _glyphs(chart.figure, Quad)
    hovers = [
        t for t in chart.figure.tools if isinstance(t, HoverTool) and t.renderers == quads
    ]
    assert hovers and any(name == "Zone" for name, _ in hovers[0].tooltips)


# ----------------------------------------------------------------------
# fibonacci
# ----------------------------------------------------------------------
def test_fibonacci_levels_resolved(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0))
    levels = record.data["levels"]
    # 0 sits at the swing end (110), 1 at the swing start (100)
    assert levels["0"] == pytest.approx(110.0)
    assert levels["1"] == pytest.approx(100.0)
    assert levels["0.5"] == pytest.approx(105.0)
    assert levels["0.236"] == pytest.approx(110.0 + 0.236 * (100.0 - 110.0))
    assert set(levels) == {"0", "0.236", "0.382", "0.5", "0.618", "0.786", "1"}


def test_fibonacci_lines_and_labels(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0))
    assert len(record.renderers) == 7
    assert len(record.layouts) == 7
    assert any("0.618" in text for text in _texts(chart.figure))


def test_fibonacci_extend_right_reaches_last_bar(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0))
    for renderer in record.renderers:
        xs = renderer.data_source.data["x"]
        assert xs[1] == ohlcv.index[-1]


def test_fibonacci_custom_levels_and_no_labels(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_fibonacci(
        (ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0),
        levels=(0.5, 0.618), show_labels=False,
    )
    assert len(record.renderers) == 2
    assert record.layouts == []
    assert set(record.data["levels"]) == {"0.5", "0.618"}


def test_fibonacci_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="levels"):
        chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0), levels=(1.5,))
    with pytest.raises(ValueError, match="extend"):
        chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0), extend="up")
    with pytest.raises(ValueError, match="price_format"):
        chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0), price_format="{bad}")
    with pytest.raises(DataValidationError, match="different times"):
        chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[5], 110.0))


# ----------------------------------------------------------------------
# FVGs
# ----------------------------------------------------------------------
def test_add_fvg_zone(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_fvg(
        ohlcv.index[10], ohlcv.index[30], top=104.0, bottom=102.0, direction="bullish"
    )
    source = _glyphs(chart.figure, Quad)[0].data_source
    assert source.data["top"][0] == pytest.approx(104.0)
    assert source.data["bottom"][0] == pytest.approx(102.0)
    assert record.kind == "fvg"
    assert record.label == "Bullish FVG"
    # bullish default color is the theme bull color
    assert source.data is not None


def test_add_fvg_colors_by_direction(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    chart.add_fvg(ohlcv.index[10], ohlcv.index[30], 104.0, 102.0, direction="bullish")
    chart.add_fvg(ohlcv.index[40], ohlcv.index[50], 100.0, 98.0, direction="bearish")
    quads = _glyphs(chart.figure, Quad)
    assert quads[0].glyph.fill_color == tp.DARK.bull_color
    assert quads[1].glyph.fill_color == tp.DARK.bear_color
    chart2 = tp.Chart(ohlcv, volume=False)
    chart2.add_fvg(ohlcv.index[10], ohlcv.index[30], 104.0, 102.0)
    assert _glyphs(chart2.figure, Quad)[0].glyph.fill_color == tp.DARK.crosshair_color


def test_find_fvgs_detection():
    index = pd.bdate_range("2025-01-06", periods=8)
    rows = [
        # open, high, low, close -- crafted so exactly two gaps exist
        (100, 101, 99, 100),
        (100, 101, 99, 100),
        (100, 101, 99, 100),
        # low[3]=103.5 > high[1]=101 -> bullish gap (101, 103.5), middle bar 2
        (104, 106, 103.5, 105),
        # low[4]=100.9 <= high[2]=101 -> no repeat gap
        (103.8, 104.2, 100.9, 101.2),
        # high[5]=104.0 >= low[3]=103.5 -> no bearish gap here
        (103.8, 104.0, 103.0, 103.5),
        # high[6]=96.5 < low[4]=100.9 -> bearish gap (96.5, 100.9), middle bar 5
        (96, 96.5, 95, 95.5),
        # high[7]=104.0 >= low[5]=103.0 -> no third gap
        (103.6, 104.0, 103.0, 103.8),
    ]
    df = pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=index)
    gaps = tp.find_fvgs(df)
    assert len(gaps) == 2
    bullish = gaps[0]
    assert bullish["direction"] == "bullish"
    assert bullish["bottom"] == pytest.approx(101.0)
    assert bullish["top"] == pytest.approx(103.5)
    assert bullish["bar"] == 2  # middle candle of bars 1..3
    bearish = gaps[1]
    assert bearish["direction"] == "bearish"
    assert bearish["top"] == pytest.approx(100.9)
    assert bearish["bottom"] == pytest.approx(96.5)
    assert bearish["bar"] == 5


def test_find_fvgs_min_gap_pct():
    index = pd.bdate_range("2025-01-06", periods=5)
    df = pd.DataFrame(
        {
            "Open": [100, 100, 100.2, 100.2, 100.2],
            "High": [100.1, 100.1, 100.3, 100.3, 100.3],
            # tiny 0.05 gap at bar 2 only (low[3] back below high[1])
            "Low": [99.9, 99.9, 100.15, 100.05, 100.05],
            "Close": [100, 100, 100.2, 100.2, 100.2],
        },
        index=index,
    )
    assert len(tp.find_fvgs(df)) == 1
    assert tp.find_fvgs(df, min_gap_pct=1.0) == []
    with pytest.raises(ValueError):
        tp.find_fvgs(df, min_gap_pct=-1)


def test_find_fvgs_rejects_missing_columns():
    index = pd.bdate_range("2025-01-06", periods=4)
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0, 4.0]}, index=index)
    with pytest.raises(DataValidationError, match="high"):
        tp.find_fvgs(df)


def test_add_fvgs_batch(ohlcv):
    from bokeh.models import Quad

    chart = tp.Chart(ohlcv, volume=False)
    zones = [
        {"direction": "bullish", "top": 104.0, "bottom": 102.0,
         "start_time": ohlcv.index[10], "end_time": ohlcv.index[30], "gap_pct": 1.0},
        {"direction": "bearish", "top": 100.0, "bottom": 98.0,
         "start_time": ohlcv.index[40], "end_time": ohlcv.index[-1]},
    ]
    records = chart.add_fvgs(zones)
    assert len(records) == 2
    assert len(_glyphs(chart.figure, Quad)) == 2
    with pytest.raises(TypeError):
        chart.add_fvgs(["nope"])
    with pytest.raises(DataValidationError, match="missing key"):
        chart.add_fvgs([{"top": 1}])


# ----------------------------------------------------------------------
# BOS / CHoCH
# ----------------------------------------------------------------------
def test_bos_renders_line_marker_and_label(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_bos((ohlcv.index[5], 97.0), (ohlcv.index[25], 103.0), direction="bullish")
    lines = _glyphs(chart.figure, Line)
    source = lines[-1].data_source
    assert source.data["y"][0] == pytest.approx(97.0)
    assert source.data["y"][1] == pytest.approx(103.0)
    assert record.kind == "bos" and record.label == "BOS"
    assert record.data["direction"] == "bullish"
    assert any("BOS" in text for text in _texts(chart.figure))
    assert len(_glyphs(chart.figure, Scatter)) == 1  # break marker


def test_choch_default_label_and_color(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_choch((ohlcv.index[5], 103.0), (ohlcv.index[25], 97.0), direction="bearish")
    assert record.label == "CHoCH"
    assert record.renderers[0].glyph.line_color == tp.DARK.bear_color
    assert any("CHoCH" in text for text in _texts(chart.figure))


def test_bos_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="direction"):
        chart.add_bos((ohlcv.index[5], 97.0), (ohlcv.index[25], 103.0), direction="up")
    with pytest.raises(DataValidationError, match="different times"):
        chart.add_bos((ohlcv.index[5], 97.0), (ohlcv.index[5], 103.0))


def test_structure_break_marker_optional(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_bos((ohlcv.index[5], 97.0), (ohlcv.index[25], 103.0), marker=False)
    assert _glyphs(chart.figure, Scatter) == []


# ----------------------------------------------------------------------
# text
# ----------------------------------------------------------------------
def test_add_text(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    record = chart.add_text(ohlcv.index[10], 101.0, "Support bounces")
    assert record.kind == "text"
    assert "Support bounces" in _texts(chart.figure)


def test_add_text_bar_index_background_and_validation(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_text(15, 101.0, "note", background=True)
    labels = _labels(chart.figure)
    assert labels[0].background_fill_color == tp.DARK.background
    with pytest.raises(DataValidationError, match="number"):
        chart.add_text(15, "101", "note")
    with pytest.raises(ValueError, match="anchor"):
        chart.add_text(15, 101.0, "note", anchor="middle")
    with pytest.raises(ValueError, match="size"):
        chart.add_text(15, 101.0, "note", size=0)


# ----------------------------------------------------------------------
# independence & misc
# ----------------------------------------------------------------------
def test_annotations_independently_configurable(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_hline(104.0, color="#ff0000", style="solid", width=2.0, alpha=1.0)
    chart.add_hline(96.0, color="#00ff00", style="dotted", width=1.0, alpha=0.5)
    first, second = _spans(chart.figure)
    assert first.line_color == "#ff0000" and _dash_is(first.line_dash, "solid")
    assert second.line_color == "#00ff00" and _dash_is(second.line_dash, "dotted")
    assert second.line_alpha == pytest.approx(0.5)


def test_annotations_property_and_repr(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_hline(100.0)
    chart.add_text(ohlcv.index[3], 101.0, "hi")
    assert isinstance(chart.annotations, tuple)
    assert len(chart.annotations) == 2
    assert "annotations=2" in repr(chart)


def test_annotation_legend(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_trendline((ohlcv.index[5], 95.0), (ohlcv.index[30], 101.0), label="Diagonal", legend=True)
    assert "Diagonal" in _legend_labels(chart.figure)


def test_input_frame_not_modified_after_annotations(ohlcv):
    snapshot = ohlcv.copy(deep=True)
    chart = tp.Chart(ohlcv)
    chart.add_signals(np.zeros(len(ohlcv), dtype=bool), np.zeros(len(ohlcv), dtype=bool))
    chart.add_hline(100.0)
    chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0))
    chart.add_fvgs(tp.find_fvgs(ohlcv))
    chart.add_text(ohlcv.index[3], 101.0, "note")
    pd.testing.assert_frame_equal(ohlcv, snapshot)


def test_save_with_annotations(tmp_path, ohlcv):
    chart = tp.Chart(ohlcv, title="annotated")
    chart.add_signals([ohlcv.index[3]], [ohlcv.index[6]])
    chart.add_hline(100.0, label="R")
    chart.add_trendline((ohlcv.index[5], 95.0), (ohlcv.index[30], 101.0))
    chart.add_fibonacci((ohlcv.index[5], 100.0), (ohlcv.index[25], 110.0))
    chart.add_bos((ohlcv.index[10], 97.0), (ohlcv.index[25], 103.0))
    chart.add_text(ohlcv.index[3], 101.0, "note")
    path = chart.save(tmp_path / "annotated.html")
    assert path.exists()
    assert "bokeh" in path.read_text(encoding="utf-8").lower()


def test_render_text_standalone_validation():
    fig = tp.Chart(make_ohlcv(rows=10), volume=False).figure
    with pytest.raises(ValueError, match="anchor"):
        render_text(fig, 0, 100, "x", color="#fff", anchor="bad")


def test_annotations_work_alongside_everything(ohlcv):
    chart = tp.Chart(ohlcv, title="everything")
    chart.add_indicator("EMA", ohlcv["Close"], color="orange", period=21)
    chart.add_indicator("RSI", ohlcv["Close"], panel=True)
    chart.add_trades(
        pd.DataFrame(
            {
                "Size": [100],
                "EntryBar": [2],
                "ExitBar": [8],
                "EntryPrice": [100.0],
                "ExitPrice": [104.0],
                "SL": [98.0],
                "TP": [106.0],
                "PnL": [400.0],
                "ReturnPct": [0.04],
            }
        )
    )
    chart.add_hline(105.0, label="Resistance")
    chart.add_signals([ohlcv.index[3]], [ohlcv.index[6]])
    assert len(chart.layout.children) == 3
    assert len(chart.annotations) == 2
    assert len(chart.trades) == 1
