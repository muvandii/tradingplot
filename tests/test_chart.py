import numpy as np
import pandas as pd
import pytest
from bokeh.models import HoverTool

import tradingplot as tp
from helpers import make_ohlcv


def _color_hex(color):
    """Normalize a Bokeh color value (hex string or RGB tuple) to lowercase hex."""
    if isinstance(color, str):
        return color.lower()
    rgb = []
    for component in color[:3]:
        rgb.append(int(round(component * 255)) if isinstance(component, float) else int(component))
    return "#{:02x}{:02x}{:02x}".format(*rgb)


# ----------------------------------------------------------------------
# construction
# ----------------------------------------------------------------------
def test_chart_builds_with_volume(ohlcv):
    chart = tp.Chart(ohlcv)
    assert chart.volume_figure is not None
    assert chart.volume_figure.x_range is chart.figure.x_range


def test_chart_without_volume(ohlcv):
    chart = tp.Chart(ohlcv, volume=False)
    assert chart.volume_figure is None
    assert chart.layout is chart.figure


def test_repr_and_len(ohlcv):
    chart = tp.Chart(ohlcv)
    assert len(chart) == len(ohlcv)
    assert "Chart" in repr(chart)


# ----------------------------------------------------------------------
# data source
# ----------------------------------------------------------------------
def test_source_columns(ohlcv):
    chart = tp.Chart(ohlcv)
    expected = {
        "datetime",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "body_top",
        "body_bottom",
        "body_color",
        "wick_color",
    }
    assert expected <= set(chart.source.data.keys())


def test_body_extremes_match_open_close(ohlcv):
    chart = tp.Chart(ohlcv)
    data = chart.source.data
    np.testing.assert_allclose(data["body_top"], np.maximum(data["open"], data["close"]))
    np.testing.assert_allclose(data["body_bottom"], np.minimum(data["open"], data["close"]))


def test_candle_colors_mix_bull_and_bear(ohlcv):
    chart = tp.Chart(ohlcv)
    colors = set(chart.source.data["body_color"].tolist())
    assert colors == {tp.DARK.bull_color, tp.DARK.bear_color}


def test_custom_candle_colors(ohlcv):
    chart = tp.Chart(ohlcv, bull_color="#00ff00", bear_color="#ff00ff")
    colors = set(chart.source.data["body_color"].tolist())
    assert colors == {"#00ff00", "#ff00ff"}
    assert chart.theme.bull_color == "#00ff00"


def test_custom_wick_color(ohlcv):
    chart = tp.Chart(ohlcv, wick_color="#123456")
    assert set(chart.source.data["wick_color"].tolist()) == {"#123456"}


def test_default_wick_uses_body_color(ohlcv):
    chart = tp.Chart(ohlcv)
    np.testing.assert_array_equal(
        chart.source.data["wick_color"], chart.source.data["body_color"]
    )


def test_datetime_source_values(ohlcv):
    chart = tp.Chart(ohlcv)
    expected = np.asarray(ohlcv.index, dtype="datetime64[ns]")
    np.testing.assert_array_equal(chart.source.data["datetime"], expected)


# ----------------------------------------------------------------------
# theming
# ----------------------------------------------------------------------
def test_dark_theme_background(ohlcv):
    chart = tp.Chart(ohlcv, theme="dark")
    assert _color_hex(chart.figure.background_fill_color) == tp.DARK.background


def test_light_theme_background(ohlcv):
    chart = tp.Chart(ohlcv, theme=tp.LIGHT)
    assert _color_hex(chart.figure.background_fill_color) == tp.LIGHT.background


def test_theme_instance_accepted(ohlcv):
    custom = tp.Theme(
        name="custom",
        background="#101010",
        text="#eeeeee",
        grid="#303030",
        bull_color="#0f0",
        bear_color="#f00",
        crosshair_color="#888",
    )
    chart = tp.Chart(ohlcv, theme=custom)
    assert _color_hex(chart.figure.background_fill_color) == "#101010"


def test_hover_tool_attached(ohlcv):
    chart = tp.Chart(ohlcv)
    hovers = [t for t in chart.figure.tools if isinstance(t, HoverTool)]
    assert hovers and hovers[0].mode == "vline"


def test_interactive_tools_present(ohlcv):
    chart = tp.Chart(ohlcv)
    tool_names = {type(t).__name__ for t in chart.figure.tools}
    assert {"PanTool", "WheelZoomTool", "BoxZoomTool", "CrosshairTool", "ResetTool", "SaveTool"} <= tool_names


def test_webgl_backend(ohlcv):
    chart = tp.Chart(ohlcv)
    assert chart.figure.output_backend == "webgl"
    assert chart.volume_figure.output_backend == "webgl"


# ----------------------------------------------------------------------
# layout & sizing
# ----------------------------------------------------------------------
def test_bar_width_tracks_bar_interval(ohlcv):
    chart = tp.Chart(ohlcv)
    assert chart.bar_width == pytest.approx(0.7 * 86_400_000.0)


def test_volume_true_requires_volume_column(ohlcv):
    df = ohlcv.drop(columns=["Volume"])
    with pytest.raises(tp.DataValidationError, match="volume"):
        tp.Chart(df, volume=True)
    chart = tp.Chart(df, volume=False)
    assert chart.volume_figure is None


def test_volume_hidden_x_axis_on_price_panel(ohlcv):
    chart = tp.Chart(ohlcv, volume=True)
    assert chart.figure.xaxis.visible is False
    standalone = tp.Chart(ohlcv, volume=False)
    assert standalone.figure.xaxis.visible is True


def test_invalid_settings(ohlcv):
    with pytest.raises(ValueError, match="width"):
        tp.Chart(ohlcv, width=0)
    with pytest.raises(ValueError, match="height"):
        tp.Chart(ohlcv, height=-1)
    with pytest.raises(ValueError, match="candle_width_fraction"):
        tp.Chart(ohlcv, candle_width_fraction=0)
    with pytest.raises(ValueError, match="candle_width_fraction"):
        tp.Chart(ohlcv, candle_width_fraction=1.5)
    with pytest.raises(ValueError, match="theme"):
        tp.Chart(ohlcv, theme="solarized")
    with pytest.raises(ValueError, match="output_backend"):
        tp.Chart(ohlcv, output_backend="svg2")


# ----------------------------------------------------------------------
# data integrity
# ----------------------------------------------------------------------
def test_input_frame_not_modified(ohlcv):
    snapshot = ohlcv.copy(deep=True)
    tp.Chart(ohlcv)
    pd.testing.assert_frame_equal(ohlcv, snapshot)


def test_data_property_returns_copy(ohlcv):
    chart = tp.Chart(ohlcv)
    frame = chart.data
    close_before = chart.source.data["close"].copy()
    frame["close"] += 1_000.0
    np.testing.assert_array_equal(chart.source.data["close"], close_before)


# ----------------------------------------------------------------------
# persistence
# ----------------------------------------------------------------------
def test_save_writes_self_contained_html(tmp_path, ohlcv):
    chart = tp.Chart(ohlcv, title="saved chart")
    path = chart.save(tmp_path / "chart.html")
    assert path.exists()
    html = path.read_text(encoding="utf-8")
    assert "bokeh" in html.lower()
    # INLINE resources: the file embeds BokehJS and works offline.
    assert len(html) > 20_000


def test_save_rejects_unknown_resources(tmp_path, ohlcv):
    chart = tp.Chart(ohlcv)
    with pytest.raises(ValueError, match="resources"):
        chart.save(tmp_path / "chart.html", resources="nope")
