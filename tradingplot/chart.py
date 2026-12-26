"""High-level :class:`Chart` orchestration.

``Chart`` owns the pipeline:

    raw DataFrame -> validate_ohlcv -> ColumnDataSource -> figures -> layout

and exposes the public entry points (``show`` / ``save``).  Rendering logic
lives in :mod:`tradingplot.candles` and :mod:`tradingplot.volume`; later
milestones add indicator panels, positions and annotations as separate
modules that attach renderers to the figures ``Chart`` exposes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from bokeh.io import save as _bokeh_save
from bokeh.io import show as _bokeh_show
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource
from bokeh.plotting import figure
from bokeh.resources import CDN, INLINE

from .candles import attach_candle_hover, render_candles
from .themes import Theme, get_theme, style_figure, with_colors
from .utils.datetime import infer_bar_width_ms
from .utils.validation import validate_ohlcv
from .volume import attach_volume_hover, render_volume, style_volume_axis

DEFAULT_TOOLS = "pan,wheel_zoom,box_zoom,crosshair,reset,save"
VOLUME_TOOLS = "pan,wheel_zoom,crosshair,reset"
_SAVE_RESOURCES = {"inline": INLINE, "cdn": CDN}


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


class Chart:
    """Interactive OHLC candlestick chart with an optional volume subplot.

    Parameters
    ----------
    data:
        OHLCV :class:`pandas.DataFrame`.  Column names are matched
        case-insensitively (``Open``/``open``/...).  The time axis may be a
        ``DatetimeIndex`` or a datetime column such as ``Date``.  The frame
        is never modified.
    theme:
        ``"dark"``, ``"light"`` or a :class:`tradingplot.Theme` instance.
    volume:
        Render a volume subplot sharing the x-axis.  Requires a ``volume``
        column when ``True``.
    title:
        Chart title.
    width, height:
        Pixel dimensions of the price panel.
    volume_height:
        Pixel height of the volume panel (default: ~28% of *height*).
    bull_color, bear_color:
        Optional candle color overrides (hex or any CSS color Bokeh accepts).
    wick_color:
        Optional single color for all candle wicks.  By default wicks use the
        body color of each candle.
    candle_width_fraction:
        Candle width as a fraction of the median bar spacing, in ``(0, 1]``.
    tools:
        Bokeh tool names for the price panel (comma separated string).
    output_backend:
        ``"webgl"`` (default, keeps large datasets responsive) or
        ``"canvas"``.

    Examples
    --------
    >>> import tradingplot as tp
    >>> chart = tp.Chart(df, theme="dark", volume=True)
    >>> chart.show()
    """

    def __init__(
        self,
        data,
        *,
        theme: "str | Theme" = "dark",
        volume: bool = True,
        title: "str | None" = None,
        width: int = 1200,
        height: int = 520,
        volume_height: "int | None" = None,
        bull_color: "str | None" = None,
        bear_color: "str | None" = None,
        wick_color: "str | None" = None,
        candle_width_fraction: float = 0.7,
        tools: str = DEFAULT_TOOLS,
        output_backend: str = "webgl",
    ) -> None:
        width = _positive_int(width, "width")
        height = _positive_int(height, "height")
        if volume_height is not None:
            volume_height = _positive_int(volume_height, "volume_height")
        if not 0 < candle_width_fraction <= 1:
            raise ValueError(
                f"candle_width_fraction must be in (0, 1], got {candle_width_fraction}"
            )
        if output_backend not in ("canvas", "webgl"):
            raise ValueError(
                f"output_backend must be 'canvas' or 'webgl', got {output_backend!r}"
            )

        self._theme = with_colors(get_theme(theme), bull_color=bull_color, bear_color=bear_color)
        self._title = title
        self._data = validate_ohlcv(data, require_volume=volume)
        self._bar_width = candle_width_fraction * infer_bar_width_ms(self._data.index)
        self._source = self._build_source(wick_color)

        self._price = figure(
            width=width,
            height=height,
            x_axis_type="datetime",
            tools=tools,
            active_scroll="wheel_zoom",
            active_drag="pan",
            output_backend=output_backend,
            title=title,
        )
        self._price.yaxis.axis_label = "Price"
        render_candles(self._price, self._source, bar_width=self._bar_width)
        attach_candle_hover(self._price)

        self._volume_figure = None
        if volume:
            if volume_height is None:
                volume_height = max(90, round(height * 0.28))
            self._volume_figure = figure(
                width=width,
                height=volume_height,
                x_range=self._price.x_range,  # share the x-axis with the price panel
                x_axis_type="datetime",
                tools=VOLUME_TOOLS,
                active_scroll="wheel_zoom",
                active_drag="pan",
                output_backend=output_backend,
            )
            self._volume_figure.yaxis.axis_label = "Volume"
            render_volume(
                self._volume_figure,
                self._source,
                bar_width=self._bar_width,
                alpha=self._theme.volume_alpha,
            )
            attach_volume_hover(self._volume_figure)
            style_volume_axis(self._volume_figure)
            self.layout = gridplot(
                [[self._price], [self._volume_figure]],
                merge_tools=True,
                toolbar_location="above",
            )
        else:
            self.layout = self._price

        style_figure(self._price, self._theme, hide_x_axis=volume)
        if self._volume_figure is not None:
            style_figure(self._volume_figure, self._theme)

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    def _build_source(self, wick_color: "str | None") -> ColumnDataSource:
        """Build the shared Bokeh data source from the validated frame."""
        data = self._data
        open_ = data["open"].to_numpy()
        close = data["close"].to_numpy()
        bullish = close >= open_
        body_colors = np.where(bullish, self._theme.bull_color, self._theme.bear_color)
        # Wicks default to the body color of each candle.
        wick_colors = (
            body_colors
            if wick_color is None
            else np.full(len(data), wick_color, dtype=object)
        )
        return ColumnDataSource(
            {
                "datetime": np.asarray(data.index, dtype="datetime64[ns]"),
                "open": open_,
                "high": data["high"].to_numpy(),
                "low": data["low"].to_numpy(),
                "close": close,
                "volume": (
                    data["volume"].to_numpy()
                    if "volume" in data.columns
                    else np.zeros(len(data))
                ),
                "body_top": np.maximum(open_, close),
                "body_bottom": np.minimum(open_, close),
                "body_color": body_colors,
                "wick_color": wick_colors,
            }
        )

    # ------------------------------------------------------------------
    # public surface
    # ------------------------------------------------------------------
    @property
    def figure(self) -> figure:
        """The main candlestick figure."""
        return self._price

    @property
    def volume_figure(self) -> "figure | None":
        """The volume subplot figure, or ``None`` when volume is disabled."""
        return self._volume_figure

    @property
    def source(self) -> ColumnDataSource:
        """The shared Bokeh ``ColumnDataSource`` backing all renderers."""
        return self._source

    @property
    def theme(self) -> Theme:
        """The (possibly color-overridden) theme in use."""
        return self._theme

    @property
    def data(self) -> pd.DataFrame:
        """A defensive copy of the validated OHLCV frame."""
        return self._data.copy()

    @property
    def bar_width(self) -> float:
        """Candle body width in milliseconds, inferred from the data."""
        return self._bar_width

    def show(self) -> None:
        """Display the chart.

        Opens a browser tab in standalone scripts and renders inline in
        Jupyter notebooks (Bokeh handles both).
        """
        _bokeh_show(self.layout)

    def save(self, filename=None, *, resources: str = "inline", title: "str | None" = None):
        """Save the chart to a self-contained HTML file.

        Parameters
        ----------
        filename:
            Output path (default: ``tradingplot.html`` in the cwd).
        resources:
            ``"inline"`` embeds BokehJS into the file (works offline,
            default) or ``"cdn"`` loads it from a CDN.
        title:
            HTML document title.

        Returns
        -------
        pathlib.Path
            Path of the written file.
        """
        if resources not in _SAVE_RESOURCES:
            raise ValueError(
                f"resources must be one of {sorted(_SAVE_RESOURCES)}, got {resources!r}"
            )
        path = Path(filename) if filename is not None else Path("tradingplot.html")
        result = _bokeh_save(
            self.layout,
            filename=str(path),
            title=title or self._title or "tradingplot chart",
            resources=_SAVE_RESOURCES[resources],
        )
        return Path(result)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return (
            f"Chart(rows={len(self._data)}, theme={self._theme.name!r}, "
            f"volume={self._volume_figure is not None})"
        )
