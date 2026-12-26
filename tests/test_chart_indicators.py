import numpy as np
import pandas as pd
import pytest
from bokeh.layouts import GridPlot
from bokeh.models import HoverTool, Legend, Line, Range1d, VArea, VBar

import tradingplot as tp
from helpers import make_ohlcv
from tradingplot.errors import DataValidationError


def _glyphs(fig, glyph_type):
    return [r for r in fig.renderers if isinstance(r.glyph, glyph_type)]


def _legends(fig):
    containers = (fig.center, fig.left, fig.right, fig.above, fig.below)
    return [model for group in containers for model in group if isinstance(model, Legend)]


def _labels(legend):
    out = []
    for item in legend.items:
        label = item.label
        # Bokeh coerces string labels into a Value(...) wrapper
        out.append(label.value if hasattr(label, "value") else str(label))
    return out


# ----------------------------------------------------------------------
# overlays
# ----------------------------------------------------------------------
def test_overlay_adds_line_renderer(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    before = len(chart.figure.renderers)
    indicator = chart.add_indicator("EMA", ohlcv["Close"], period=21, color="orange")

    assert isinstance(indicator, tp.Indicator)
    assert indicator.label == "EMA(21)"
    assert indicator.panel is False
    assert len(chart.figure.renderers) == before + 1
    assert "ema" in chart.source.data
    lines = _glyphs(chart.figure, Line)
    assert lines[-1].glyph.line_color == "orange"


def test_indicator_accepts_numpy_array(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("SMA", ohlcv["Close"].to_numpy(), period=10)
    assert "sma" in chart.source.data


def test_wrong_length_array_raises(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="length"):
        chart.add_indicator("SMA", ohlcv["Close"].to_numpy()[:-3], period=5)


def test_foreign_index_raises(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    shifted = ohlcv["Close"].copy()
    shifted.index = shifted.index + pd.Timedelta(days=3650)
    with pytest.raises(DataValidationError, match="do not match"):
        chart.add_indicator("EMA", shifted)


def test_subset_index_reindexes(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("SMA", ohlcv["Close"].iloc[10:], period=5)
    assert len(indicator.data) == len(ohlcv)
    assert indicator.data["sma"].iloc[:10].isna().all()


def test_duplicate_indicators_get_unique_columns(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("SMA", ohlcv["Close"], period=10)
    chart.add_indicator("SMA", ohlcv["Close"], period=30)
    assert {"sma", "sma_2"} <= set(chart.source.data.keys())
    assert len(_glyphs(chart.figure, Line)) == 2


def test_vwap_uses_chart_columns(ohlcv):
    chart = tp.Chart(ohlcv)
    indicator = chart.add_indicator("VWAP")
    assert indicator.label == "VWAP"
    assert "vwap" in chart.source.data


def test_vwap_requires_volume_column(ohlcv):
    df = ohlcv.drop(columns=["Volume"])
    chart = tp.Chart(df, volume=False)
    with pytest.raises(DataValidationError, match="volume"):
        chart.add_indicator("VWAP")


def test_explicit_params_reach_indicator(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("SMA", ohlcv["Close"], period=7)
    pd.testing.assert_series_equal(
        indicator.data["sma"], ohlcv["Close"].rolling(7, min_periods=7).mean(), check_names=False
    )


def test_unknown_param_raises(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="does not accept"):
        chart.add_indicator("EMA", ohlcv["Close"], bogus=1)


def test_unknown_indicator_raises(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="available indicators"):
        chart.add_indicator("NOPE", ohlcv["Close"])


def test_invalid_style_raises(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="style"):
        chart.add_indicator("EMA", ohlcv["Close"], style="zigzag")


def test_invalid_alpha_raises(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="alpha"):
        chart.add_indicator("EMA", ohlcv["Close"], alpha=0.0)


def test_custom_palette_colors_cycle(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    first = chart.add_indicator("EMA", ohlcv["Close"], period=10)
    second = chart.add_indicator("EMA", ohlcv["Close"], period=20)
    first_line = _glyphs(chart.figure, Line)[-2].glyph
    second_line = _glyphs(chart.figure, Line)[-1].glyph
    assert first_line.line_color == tp.LINE_PALETTE[0]
    assert second_line.line_color == tp.LINE_PALETTE[1]


def test_indicator_colors_still_work_after_adding_line(ohlcv):
    # regression: explicit colors must not depend on palette consumption order
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("EMA", ohlcv["Close"], color="orange")
    line = _glyphs(chart.figure, Line)[-1].glyph
    assert line.line_color == "orange"


# ----------------------------------------------------------------------
# Bollinger Bands
# ----------------------------------------------------------------------
def test_bollinger_renders_lines_and_band(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("BB", ohlcv["Close"], period=20)
    assert len(_glyphs(chart.figure, Line)) == 3
    assert len(_glyphs(chart.figure, VArea)) == 1
    colors = {line.glyph.line_color for line in _glyphs(chart.figure, Line)}
    assert len(colors) == 1  # all three bands share one color
    assert indicator.data["bb_upper"].iloc[19] > indicator.data["bb_lower"].iloc[19]


# ----------------------------------------------------------------------
# indicator panels
# ----------------------------------------------------------------------
def test_rsi_creates_panel(ohlcv):
    chart = tp.Chart(ohlcv)
    indicator = chart.add_indicator("RSI", ohlcv["Close"], period=14)

    assert indicator.panel is True
    assert isinstance(chart.layout, GridPlot)
    assert chart.figure.xaxis.visible is False
    assert chart.volume_figure.xaxis.visible is False
    assert indicator.figure.xaxis.visible is True
    assert indicator.figure.x_range is chart.figure.x_range
    assert isinstance(indicator.figure.y_range, Range1d)
    assert (indicator.figure.y_range.start, indicator.figure.y_range.end) == (0, 100)
    assert indicator.figure.yaxis.axis_label == "RSI"


def test_rsi_reference_lines_drawn(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("RSI", ohlcv["Close"], panel=True)
    spans = [m for m in indicator.figure.center if type(m).__name__ == "Span"]
    assert {span.location for span in spans} == {70.0, 30.0}


def test_macd_panel_renders_histogram(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("MACD", ohlcv["Close"])
    assert indicator.panel is True
    assert len(_glyphs(indicator.figure, Line)) == 2
    assert len(_glyphs(indicator.figure, VBar)) == 1
    assert "macd_histogram_color" in indicator.source.data


def test_macd_histogram_colors_match_sign(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("MACD", ohlcv["Close"])
    values = np.asarray(indicator.source.data["macd_histogram"])
    colors = np.asarray(indicator.source.data["macd_histogram_color"])
    finite = ~np.isnan(values)
    bullish = values[finite] >= 0
    assert (colors[finite][bullish] == tp.DARK.bull_color).all()
    assert (colors[finite][~bullish] == tp.DARK.bear_color).all()


def test_panel_true_forces_separate_panel(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("SMA", ohlcv["Close"], period=10, panel=True)
    assert indicator.panel is True
    assert isinstance(chart.layout, GridPlot)
    assert chart.figure.xaxis.visible is False


def test_panel_false_keeps_overlay(ohlcv):
    chart = tp.Chart(ohlcv)
    indicator = chart.add_indicator("RSI", ohlcv["Close"], panel=False)
    assert indicator.panel is False
    assert indicator.figure is chart.figure


@pytest.mark.parametrize("value", ["sideways", 0, ""])
def test_invalid_panel_value_raises(ohlcv, value):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(ValueError, match="panel"):
        chart.add_indicator("SMA", ohlcv["Close"], panel=value)


def test_multiple_panels_stack(ohlcv):
    chart = tp.Chart(ohlcv)
    rsi = chart.add_indicator("RSI", ohlcv["Close"])
    macd = chart.add_indicator("MACD", ohlcv["Close"])
    assert len(chart.layout.children) == 4  # price, volume, RSI, MACD
    assert macd.figure.xaxis.visible is True
    assert rsi.figure.xaxis.visible is False  # superseded by MACD below it
    assert macd.figure.x_range is chart.figure.x_range


def test_panels_use_custom_height(ohlcv):
    chart = tp.Chart(ohlcv, volume=False, indicator_height=222)
    indicator = chart.add_indicator("RSI", ohlcv["Close"])
    assert indicator.figure.height == 222


def test_custom_panel_height_per_indicator(ohlcv):
    chart = tp.Chart(ohlcv)
    indicator = chart.add_indicator("RSI", ohlcv["Close"], panel_height=300)
    assert indicator.figure.height == 300


# ----------------------------------------------------------------------
# legends & hover
# ----------------------------------------------------------------------
def test_overlay_creates_legend(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("SMA", ohlcv["Close"], period=20)
    legends = _legends(chart.figure)
    assert legends and _labels(legends[0]) == ["SMA(20)"]


def test_legend_disabled(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("SMA", ohlcv["Close"], period=20, legend=False)
    assert not _legends(chart.figure)


def test_multi_output_legend_groups_renderers(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("BB", ohlcv["Close"], period=20)
    legends = _legends(chart.figure)
    assert len(_labels(legends[0])) == 1
    # one entry toggles all three lines + the fill area
    assert len(legends[0].items[0].renderers) == 4


def test_price_hover_gains_indicator_entries(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    chart.add_indicator("EMA", ohlcv["Close"], period=21)
    hover = next(t for t in chart.figure.tools if isinstance(t, HoverTool))
    tooltip_names = [name for name, _ in hover.tooltips]
    assert "EMA(21)" in tooltip_names


def test_panel_hover_created(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("RSI", ohlcv["Close"])
    hover = next(t for t in indicator.figure.tools if isinstance(t, HoverTool))
    assert hover.mode == "vline"
    assert any("@rsi" in pattern for _, pattern in hover.tooltips)


# ----------------------------------------------------------------------
# custom indicators & add_line
# ----------------------------------------------------------------------
def test_registered_custom_indicator_end_to_end(ohlcv):
    def wma(source, period=10):
        weights = np.arange(1, period + 1, dtype=float)
        values = source.rolling(period).apply(
            lambda window: float(np.dot(window, weights) / weights.sum()), raw=True
        )
        return pd.DataFrame({"wma": values})

    tp.register("WMA", wma, placement="overlay")
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("WMA", ohlcv["Close"], period=10, color="cyan", style="dashed")
    assert indicator.label == "WMA(10)"
    assert "wma" in chart.source.data
    line = _glyphs(chart.figure, Line)[-1].glyph
    assert line.line_color == "cyan"
    assert line.line_dash == "dashed" or line.line_dash == [6]


def test_registered_custom_panel_indicator(ohlcv):
    def oscillator(source, period=5):
        mid = source.rolling(period).mean()
        return pd.DataFrame({"osc": (source - mid) / mid * 100.0})

    tp.register("OSC", oscillator, placement="panel")
    chart = tp.Chart(ohlcv)
    indicator = chart.add_indicator("OSC", ohlcv["Close"], period=5)
    assert indicator.panel is True
    assert indicator.figure.yaxis.axis_label == "OSC(5)"


def test_custom_indicator_returning_series(ohlcv):
    tp.register("TSER", lambda source: source.rolling(5).mean())
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("TSER", ohlcv["Close"])
    assert "value" in indicator.data.columns
    assert indicator.data["value"].iloc[4] == pytest.approx(ohlcv["Close"].iloc[:5].mean())


def test_custom_indicator_returning_array(ohlcv):
    tp.register("TARR", lambda source: source.to_numpy() * 2.0)
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("TARR", ohlcv["Close"])
    np.testing.assert_allclose(indicator.data["value"].to_numpy(), ohlcv["Close"].to_numpy() * 2.0)


def test_custom_indicator_bad_output_raises(ohlcv):
    tp.register("TBAD", lambda source: "not-data")
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="TBAD"):
        chart.add_indicator("TBAD", ohlcv["Close"])


def test_add_line_overlay(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    midpoint = (ohlcv["High"] + ohlcv["Low"]) / 2.0
    indicator = chart.add_line(midpoint, label="Midpoint", color="white")
    assert indicator.label == "Midpoint"
    assert indicator.panel is False
    assert "value" in chart.source.data
    legends = _legends(chart.figure)
    assert _labels(legends[0]) == ["Midpoint"]


def test_add_line_numpy_panel(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    values = ohlcv["Volume"].to_numpy() / 1e5
    indicator = chart.add_line(values, label="Volume x100k", panel=True, color="green")
    assert indicator.panel is True
    assert len(indicator.data) == len(ohlcv)


def test_add_line_label_defaults(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_line(ohlcv["Close"] * 1.01)
    assert indicator.label == "line_1"
    indicator2 = chart.add_line(ohlcv["Close"] * 1.02)
    assert indicator2.label == "line_2"


def test_add_line_dataframe_rejected(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    with pytest.raises(DataValidationError, match="Series"):
        chart.add_line(ohlcv[["Close"]])


# ----------------------------------------------------------------------
# integrity & persistence
# ----------------------------------------------------------------------
def test_input_frame_not_modified_after_indicators(ohlcv):
    snapshot = ohlcv.copy(deep=True)
    chart = tp.Chart(ohlcv)
    chart.add_indicator("RSI", ohlcv["Close"])
    chart.add_indicator("MACD", ohlcv["Close"])
    chart.add_line(ohlcv["Close"] * 2, panel=True)
    pd.testing.assert_frame_equal(ohlcv, snapshot)


def test_indicator_data_not_aliased_to_chart_source(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    indicator = chart.add_indicator("EMA", ohlcv["Close"], period=10)
    indicator.data["ema"] = -1.0
    assert chart.source.data["ema"].min() != -1.0


def test_indicators_property(ohlcv):
    chart = tp.Chart(ohlcv)
    chart.add_indicator("EMA", ohlcv["Close"], period=21)
    chart.add_indicator("RSI", ohlcv["Close"], period=14)
    labels = [item.label for item in chart.indicators]
    assert labels == ["EMA(21)", "RSI(14)"]


def test_save_with_panels(tmp_path, ohlcv):
    chart = tp.Chart(ohlcv, title="with indicators")
    chart.add_indicator("EMA", ohlcv["Close"], color="orange")
    chart.add_indicator("RSI", ohlcv["Close"])
    chart.add_indicator("MACD", ohlcv["Close"])
    path = chart.save(tmp_path / "indicators.html")
    assert path.exists()
    assert "bokeh" in path.read_text(encoding="utf-8").lower()
