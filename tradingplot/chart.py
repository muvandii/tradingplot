"""High-level :class:`Chart` orchestration.

``Chart`` owns the pipeline:

    raw DataFrame -> validate_ohlcv -> ColumnDataSource -> figures -> layout

Rendering logic lives in :mod:`tradingplot.candles`, :mod:`tradingplot.volume`
and :mod:`tradingplot.panels`; indicator *computation* lives in
:mod:`tradingplot.indicators` (pure pandas/NumPy, no Bokeh).  Adding an
indicator never mutates the user's DataFrame, and indicator panels are
appended to the layout dynamically while sharing the price chart's x-range.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from bokeh.io import save as _bokeh_save
from bokeh.io import show as _bokeh_show
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource, Legend
from bokeh.plotting import figure
from bokeh.resources import CDN, INLINE

from .annotations import (
    FIB_COLOR,
    FIB_LEVELS,
    Annotation,
    find_fvgs,
    render_level_label,
    render_level_span,
    render_fibonacci,
    render_point_markers,
    render_rectangle,
    render_structure_break,
    render_text,
    render_trendline,
    extend_trendline,
)
from .candles import attach_candle_hover, render_candles
from .errors import DataValidationError
from .indicators import (
    IndicatorSpec,
    RenderHints,
    as_series,
    get_indicator,
)
from .positions import (
    DEFAULT_LINE_WIDTH,
    DEFAULT_PRICE_FORMAT,
    DEFAULT_ZONE_ALPHA,
    Position,
    render_position,
)
from .trades import Trade, build_marker_frame, render_trade_markers
from .integration.backtesting import trades_to_positions
from .panels import (
    add_legend_item,
    attach_panel_hover,
    check_hint_columns,
    create_panel_figure,
    extend_hover,
    hover_entries,
    merge_columns,
    render_indicator,
    validate_line_style,
)
from .themes import LINE_PALETTE, Theme, get_theme, style_figure, style_legend, with_colors
from .utils.datetime import infer_bar_width_ms
from .utils.validation import validate_alpha, validate_ohlcv, validate_positive_number
from .volume import attach_volume_hover, render_volume, style_volume_axis

DEFAULT_TOOLS = "pan,wheel_zoom,box_zoom,crosshair,reset,save"
_SAVE_RESOURCES = {"inline": INLINE, "cdn": CDN}


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


@dataclass
class Indicator:
    """Handle returned by :meth:`Chart.add_indicator` and :meth:`Chart.add_line`.

    Attributes
    ----------
    label:
        Legend / hover label of this indicator instance.
    name:
        Registry name of the indicator (``"LINE"`` for :meth:`Chart.add_line`).
    data:
        DataFrame of computed output values, aligned to the chart index.
    source:
        The Bokeh data source the indicator is rendered from (one shared
        source per figure).
    renderers:
        Bokeh glyph renderers (lines, bands, histogram bars).
    figure:
        The figure the indicator was drawn on.
    panel:
        Whether the indicator lives on its own panel.
    """

    label: str
    name: str
    data: pd.DataFrame
    source: ColumnDataSource
    renderers: list
    figure: figure
    panel: bool


@dataclass
class _IndicatorPanel:
    figure: figure
    source: ColumnDataSource


class Chart:
    """Interactive OHLC candlestick chart with volume, indicators and panels.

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
    indicator_height:
        Default pixel height of indicator panels (overridable per indicator).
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
    >>> chart = tp.Chart(data, theme="dark", volume=True)
    >>> chart.add_indicator("EMA", data["Close"], color="orange")
    >>> chart.add_indicator("RSI")          # separate panel
    >>> chart.add_indicator("MACD")         # separate panel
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
        indicator_height: int = 170,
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
        indicator_height = _positive_int(indicator_height, "indicator_height")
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
        self._width = width
        self._backend = output_backend
        self._indicator_height = indicator_height
        self._data = validate_ohlcv(data, require_volume=volume)
        self._bar_width = candle_width_fraction * infer_bar_width_ms(self._data.index)
        self._source = self._build_source(wick_color)

        # dynamic state
        self._panels: list[_IndicatorPanel] = []
        self._legends: dict[figure, Legend] = {}
        self._hovers: dict[figure, object] = {}
        self._color_index = 0
        self._indicator_records: list[Indicator] = []
        self._position_records: list[Position] = []
        self._trade_records: list[Trade] = []
        self._annotation_records: list[Annotation] = []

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
        self._hovers[self._price] = attach_candle_hover(self._price)

        self._volume_figure = None
        if volume:
            if volume_height is None:
                volume_height = max(90, round(height * 0.28))
            self._volume_figure = figure(
                width=width,
                height=volume_height,
                x_range=self._price.x_range,  # share the x-axis with the price panel
                x_axis_type="datetime",
                tools="pan,wheel_zoom,crosshair,reset",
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

        style_figure(self._price, self._theme)
        if self._volume_figure is not None:
            style_figure(self._volume_figure, self._theme)
        self._rebuild_layout()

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

    def _rebuild_layout(self) -> None:
        """Rebuild the layout from price + volume + indicator panels.

        Also enforces the TradingView convention of showing dates only under
        the bottom-most panel.
        """
        figures = [self._price]
        if self._volume_figure is not None:
            figures.append(self._volume_figure)
        figures.extend(panel.figure for panel in self._panels)

        for fig in figures[:-1]:
            fig.xaxis.visible = False
        figures[-1].xaxis.visible = True

        if len(figures) == 1:
            self.layout = figures[0]
        else:
            self.layout = gridplot(
                [[fig] for fig in figures],
                merge_tools=True,
                toolbar_location="above",
            )

    def _take_colors(self, count: int) -> list[str]:
        """Take the next *count* colors from the theme palette cycle."""
        colors = [
            LINE_PALETTE[(self._color_index + offset) % len(LINE_PALETTE)]
            for offset in range(count)
        ]
        self._color_index += count
        return colors

    def _reserve_columns(self, source: ColumnDataSource, columns) -> dict[str, str]:
        """Map output column names to unique names on the figure's source.

        Two SMAs both output ``sma``; the second is stored as ``sma_2`` so
        both can coexist on the shared source.  Returns ``{original: mapped}``.
        """
        existing = set(source.data.keys())
        mapping: dict[str, str] = {}
        for column in columns:
            candidate = column
            suffix = 2
            while candidate in existing or candidate in mapping.values():
                candidate = f"{column}_{suffix}"
                suffix += 1
            mapping[column] = candidate
            existing.add(candidate)
        return mapping

    def _ensure_legend(self, fig: figure) -> Legend:
        legend = self._legends.get(fig)
        if legend is None:
            legend = Legend()
            style_legend(legend, self._theme)
            fig.add_layout(legend)
            self._legends[fig] = legend
        return legend

    # ------------------------------------------------------------------
    # indicator computation
    # ------------------------------------------------------------------
    def _compute_indicator(self, spec: IndicatorSpec, data, params: dict) -> pd.DataFrame:
        """Bind inputs, run the compute function, normalize and align the result.

        Input binding rules:

        * the positional ``data`` argument binds to the function's first
          parameter (``source`` / ``close`` / ...);
        * remaining named inputs whose names match OHLCV columns
          (``open``/``high``/``low``/``close``/``volume``) are taken from the
          chart data unless passed explicitly;
        * parameters with defaults (``period``, ...) pass through as kwargs.
        """
        func = spec.func
        if not callable(func):
            raise DataValidationError(f"indicator {spec.name!r} has no compute function")

        signature = inspect.signature(func)
        parameters = list(signature.parameters.values())
        if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in parameters):
            raise DataValidationError(
                f"indicator {spec.name!r} must accept named parameters, not *args"
            )
        bindable = [
            p.name
            for p in parameters
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]

        params = dict(params)
        for key, value in params.items():
            # raw arrays in explicit params align positionally with the chart
            if isinstance(value, (np.ndarray, list, tuple, pd.Index)):
                params[key] = as_series(value, name=key, index=self._data.index)

        args: dict = {}
        if data is not None:
            if not bindable:
                raise DataValidationError(
                    f"indicator {spec.name!r} does not accept a data input"
                )
            first = bindable[0]
            if first in params:
                raise DataValidationError(
                    f"indicator {spec.name!r}: pass either the positional data argument "
                    f"or {first}=..., not both"
                )
            if isinstance(data, pd.Series):
                args[first] = data
            else:
                args[first] = as_series(data, name=spec.name.lower(), index=self._data.index)

        for pname in bindable:
            if pname in args or pname in params:
                continue
            if pname in self._data.columns:
                args[pname] = self._data[pname]
            elif signature.parameters[pname].default is inspect.Parameter.empty:
                raise DataValidationError(
                    f"indicator {spec.name!r} requires input {pname!r} but the chart data "
                    f"has no such column; pass it explicitly, e.g. "
                    f"add_indicator({spec.name!r}, ..., {pname}=your_series)"
                )

        unknown = [key for key in params if key not in bindable]
        if unknown:
            raise DataValidationError(
                f"indicator {spec.name!r} does not accept parameter(s) {unknown}; "
                f"supported parameters: {bindable}"
            )

        result = func(**{**args, **params})
        return self._finalize_indicator_result(result, spec.name)

    def _finalize_indicator_result(self, result, name: str) -> pd.DataFrame:
        """Normalize the compute result to a chart-aligned float64 DataFrame."""
        chart_index = self._data.index

        if isinstance(result, pd.Series):
            result = pd.DataFrame({"value": result})
        elif isinstance(result, dict):
            try:
                result = pd.DataFrame(result)
            except Exception as exc:
                raise DataValidationError(
                    f"indicator {name!r} returned a dict that could not be converted "
                    f"to a DataFrame: {exc}"
                ) from exc
        elif isinstance(result, np.ndarray):
            if result.ndim != 1:
                raise DataValidationError(
                    f"indicator {name!r} returned a {result.ndim}-D array; return a "
                    "pandas DataFrame or Series instead"
                )
            result = pd.DataFrame({"value": result})

        if not isinstance(result, pd.DataFrame):
            raise DataValidationError(
                f"indicator {name!r} must return a pandas DataFrame, pandas Series or "
                f"1-D array, got {type(result).__name__}"
            )
        if result.empty or result.shape[1] == 0:
            raise DataValidationError(f"indicator {name!r} returned no output columns")

        if not isinstance(result.index, pd.DatetimeIndex):
            # positional contract: values aligned row-for-row with the chart
            if len(result) != len(chart_index):
                raise DataValidationError(
                    f"indicator {name!r} returned {len(result)} rows with a non-datetime "
                    f"index; return values aligned to the chart data "
                    f"({len(chart_index)} rows) or indexed by its DatetimeIndex"
                )
            result = result.set_axis(chart_index)

        for column in result.columns:
            series = result[column]
            if not pd.api.types.is_numeric_dtype(series.dtype):
                try:
                    series = pd.to_numeric(series, errors="raise")
                except (TypeError, ValueError) as exc:
                    raise DataValidationError(
                        f"indicator {name!r} output column {column!r} must contain "
                        f"numeric values (example offending value: {series.iloc[0]!r})"
                    ) from exc
            result[column] = series.astype("float64")

        values = result.to_numpy(dtype="float64")
        infinite = ~np.isfinite(values) & ~np.isnan(values)
        if infinite.any():
            column = result.columns[int(np.flatnonzero(infinite.any(axis=0))[0])]
            raise DataValidationError(
                f"indicator {name!r} produced infinite values in column {column!r}"
            )

        # align to the chart time axis
        if not result.index.equals(chart_index):
            overlap = chart_index.intersection(result.index)
            if len(result.index) > 0 and len(overlap) == len(result.index):
                result = result.reindex(chart_index)
            else:
                raise DataValidationError(
                    f"indicator {name!r} inputs are indexed by timestamps that do not "
                    f"match the chart data ({len(result.index)} input rows, "
                    f"{len(overlap)} of them overlapping with the {len(chart_index)} "
                    "chart rows); pass Series indexed like the chart data, or plain "
                    "arrays of equal length"
                )
        return result

    # ------------------------------------------------------------------
    # public: indicators
    # ------------------------------------------------------------------
    def add_indicator(
        self,
        name: str,
        data=None,
        *,
        label: "str | None" = None,
        color: "str | None" = None,
        width: float = 1.6,
        style: str = "solid",
        alpha: float = 1.0,
        panel: "bool | str | None" = None,
        panel_height: "int | None" = None,
        y_label: "str | None" = None,
        legend: bool = True,
        **params,
    ) -> Indicator:
        """Compute and plot a registered indicator.

        Parameters
        ----------
        name:
            Indicator name, e.g. ``"SMA"``, ``"EMA"``, ``"BB"``, ``"VWAP"``,
            ``"ATR"``, ``"RSI"``, ``"MACD"`` or any name added via
            :func:`tradingplot.register` (case-insensitive).
        data:
            Optional primary input: a :class:`pandas.Series` (indexed like the
            chart data) or a 1-D array of matching length.  When omitted, the
            needed OHLCV columns are taken from the chart data.
        label:
            Legend / hover label (default: ``"EMA(21)"`` style).
        color:
            Line color; the default cycles through the theme palette so
            stacked indicators stay distinguishable.
        width, style, alpha:
            Line width (px), dash style and opacity.
        panel:
            ``None`` uses the indicator's default placement (overlays draw on
            the price chart, ``RSI``/``MACD``/``ATR`` get their own panel);
            ``True`` / ``"new"`` forces a separate panel; ``False`` /
            ``"main"`` forces the price chart.
        panel_height:
            Pixel height when a new panel is created.
        y_label:
            Panel y-axis label override.
        legend:
            Add a legend entry (clicking it toggles the indicator).
        **params:
            Indicator-specific parameters, e.g. ``period=21``,
            ``num_std=2.0``, ``fast=12, slow=26, signal=9``, ``anchor="W"``.

        Returns
        -------
        Indicator
            Handle exposing the computed ``data`` and Bokeh ``renderers``.
        """
        spec = get_indicator(name)
        width = _validate_width(width)
        alpha = _validate_alpha(alpha)
        style = validate_line_style(style)
        if panel_height is not None:
            panel_height = _positive_int(panel_height, "panel_height")

        frame = self._compute_indicator(spec, data, params)
        if label is None:
            label = self._default_label(spec.name, params)
        return self._attach_result(
            spec,
            frame,
            label=label,
            color=color,
            width=width,
            style=style,
            alpha=alpha,
            panel=panel,
            panel_height=panel_height,
            y_label=y_label,
            legend=legend,
        )

    def add_line(
        self,
        data,
        *,
        label: "str | None" = None,
        color: "str | None" = None,
        width: float = 1.6,
        style: str = "solid",
        alpha: float = 1.0,
        panel: "bool | str" = False,
        panel_height: "int | None" = None,
        y_label: "str | None" = None,
        legend: bool = True,
    ) -> Indicator:
        """Plot an arbitrary series -- e.g. an indicator you computed yourself.

        This is the low-level escape hatch: anything plottable as a line
        (normalized volumes, custom scores, externally computed signals) can
        go on the price chart or its own panel without registering anything.

        Parameters
        ----------
        data:
            :class:`pandas.Series` (indexed like the chart data) or 1-D array
            of matching length.
        label:
            Legend / hover label (default: ``line_1``, ``line_2``, ...).

        All other parameters behave like :meth:`add_indicator`.
        """
        width = _validate_width(width)
        alpha = _validate_alpha(alpha)
        style = validate_line_style(style)
        if panel_height is not None:
            panel_height = _positive_int(panel_height, "panel_height")

        series = data
        if not isinstance(series, pd.Series):
            series = as_series(series, name="data", index=self._data.index)
        frame = self._finalize_indicator_result(
            pd.DataFrame({"value": series}), label or "line"
        )
        if label is None:
            label = f"line_{len(self._indicator_records) + 1}"

        pseudo_spec = IndicatorSpec(
            name="LINE",
            func=None,
            placement="overlay",
            hints=RenderHints(lines=("value",)),
        )
        return self._attach_result(
            pseudo_spec,
            frame,
            label=label,
            color=color,
            width=width,
            style=style,
            alpha=alpha,
            panel=panel,
            panel_height=panel_height,
            y_label=y_label,
            legend=legend,
        )

    def _attach_result(
        self,
        spec: IndicatorSpec,
        frame: pd.DataFrame,
        *,
        label: str,
        color,
        width: float,
        style: str,
        alpha: float,
        panel,
        panel_height,
        y_label,
        legend: bool,
    ) -> Indicator:
        """Resolve the target figure, merge data and render the indicator."""
        hints = spec.hints

        fig, panel_record, created_panel = self._resolve_indicator_target(
            spec, panel, panel_height, y_label or hints.y_label or label
        )
        source = panel_record.source if panel_record is not None else self._source

        line_cols = list(hints.lines) if hints.lines else [
            column for column in frame.columns if column != hints.histogram
        ]
        line_cols = [column for column in line_cols if column != hints.histogram]
        check_hint_columns(spec, frame, line_cols, hints.histogram)

        render_columns = line_cols + (
            [hints.histogram] if hints.histogram else []
        )
        mapping = self._reserve_columns(source, render_columns)
        merge_columns(source, frame, mapping)
        colors = self._assign_colors(hints, line_cols, color)

        renderers, legend_renderers = render_indicator(
            fig,
            source,
            spec,
            mapping=mapping,
            line_cols=line_cols,
            colors=colors,
            line_width=float(width),
            line_style=style,
            alpha=float(alpha),
            bar_width=self._bar_width,
            theme=self._theme,
        )

        if legend and legend_renderers:
            legend_obj = self._ensure_legend(fig)
            add_legend_item(fig, legend_obj, label, legend_renderers)

        hover_labels = [
            label if len(render_columns) == 1 else f"{label} · {column}"
            for column in render_columns
        ]
        entries = hover_entries(mapping, render_columns, hover_labels)
        existing_hover = self._hovers.get(fig)
        if existing_hover is not None:
            extend_hover(existing_hover, entries)
        else:
            self._hovers[fig] = attach_panel_hover(fig, entries)

        record = Indicator(
            label=label,
            name=spec.name,
            data=frame,
            source=source,
            renderers=renderers,
            figure=fig,
            panel=panel_record is not None,
        )
        self._indicator_records.append(record)
        if created_panel:
            self._rebuild_layout()
        return record

    def _resolve_indicator_target(self, spec, panel, panel_height, y_label):
        """Return ``(figure, panel_record_or_None, created_panel)``."""
        if panel is None:
            use_panel = spec.placement == "panel"
        elif panel is True or panel in ("panel", "new", "separate"):
            use_panel = True
        elif panel is False or panel in ("main", "overlay", "price"):
            use_panel = False
        else:
            raise ValueError(
                f"panel must be None, True/False, 'main' or 'new', got {panel!r}"
            )

        if not use_panel:
            return self._price, None, False

        height = self._indicator_height if panel_height is None else panel_height
        fig = create_panel_figure(
            width=self._width,
            height=height,
            x_range=self._price.x_range,
            output_backend=self._backend,
            y_label=y_label,
            y_range=spec.hints.y_range,
        )
        style_figure(fig, self._theme)
        panel_record = _IndicatorPanel(
            figure=fig,
            source=ColumnDataSource(
                {"datetime": np.asarray(self._data.index, dtype="datetime64[ns]")}
            ),
        )
        self._panels.append(panel_record)
        return fig, panel_record, True

    def _assign_colors(self, hints: RenderHints, line_cols, color) -> dict[str, str]:
        """Assign a color to every line column, cycling the theme palette."""
        count = len(line_cols)
        auto = self._take_colors(count if color is None else max(count - 1, 0))

        if hints.band is not None:
            main = color if color is not None else auto[0]
            return {column: main for column in line_cols}

        primary = hints.primary or (line_cols[0] if line_cols else None)
        colors: dict[str, str] = {}
        cursor = 0
        for column in line_cols:
            if column == primary and color is not None:
                colors[column] = color
                continue
            if cursor < len(auto):
                colors[column] = auto[cursor]
            else:  # explicit color used the primary slot
                colors[column] = color
            cursor += 1
        return colors

    @staticmethod
    def _default_label(name: str, params: dict) -> str:
        if params:
            inner = ", ".join(str(value) for value in params.values())
            return f"{name.upper()}({inner})"
        return name.upper()

    # ------------------------------------------------------------------
    # public: positions
    # ------------------------------------------------------------------
    def _resolve_position_time(self, value, name: str) -> pd.Timestamp:
        """Resolve a position time to the chart's naive-UTC time axis.

        Integers (non-bool) are treated as **bar indices** into the chart
        data -- this is what backtesting.py bar numbers map to.  Anything
        datetime-like (``pd.Timestamp``, ``datetime``, ``np.datetime64`` or
        a parsable string) is parsed directly; timezone-aware values are
        converted to naive UTC to match the chart axis.
        """
        if value is None:
            raise DataValidationError(f"{name} is required (got None)")
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            index = int(value)
            if not 0 <= index < len(self._data):
                raise DataValidationError(
                    f"{name}={index} is not a valid bar index; the chart data has "
                    f"{len(self._data)} bars (0-{len(self._data) - 1})"
                )
            return pd.Timestamp(self._data.index[index])
        try:
            timestamp = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise DataValidationError(
                f"{name} could not be parsed as a datetime (got {value!r}); pass a "
                "datetime/pandas.Timestamp, an 'YYYY-MM-DD [HH:MM]' string, or an "
                "integer bar index into the chart data"
            ) from exc
        if pd.isna(timestamp):
            raise DataValidationError(f"{name} is missing (got {value!r})")
        if timestamp.tz is not None:
            timestamp = timestamp.tz_convert("UTC").tz_localize(None)
        return timestamp

    def add_position(
        self,
        position: Position,
        *,
        zone_alpha: float = DEFAULT_ZONE_ALPHA,
        tp_alpha: "float | None" = None,
        sl_alpha: "float | None" = None,
        tp_border_color: "str | None" = None,
        sl_border_color: "str | None" = None,
        border_width: float = 1.0,
        entry_line_color: "str | None" = None,
        entry_line_style: str = "solid",
        entry_line_width: float = 1.5,
        line_width: float = DEFAULT_LINE_WIDTH,
        price_format: str = DEFAULT_PRICE_FORMAT,
        show_labels: bool = True,
        show_zone_labels: "bool | None" = None,
        show_info_box: "bool | None" = None,
        show_exit_marker: "bool | None" = None,
        show_hover: bool = True,
    ) -> Position:
        """Plot a TradingView-style position tool on the price chart.

        A green translucent **take-profit zone** (entry -> TP) and a red
        translucent **stop-loss zone** (entry -> SL) both span from the
        entry candle to the exit candle, labeled with the potential profit /
        loss (account currency when the position has a ``size``, otherwise
        price units) and the percentage reward / risk.  A distinct entry
        line separates the zones and shows the entry price; a position
        information panel displays LONG/SHORT, the R:R ratio, entry / SL /
        TP prices, potential profit and loss, the realized PnL when
        available, and the entry -> exit timestamps.  Planned TP/SL levels
        are preserved at their original prices; the actual exit price gets
        its own marker.

        Parameters
        ----------
        position:
            A :class:`tradingplot.Position` instance.
        zone_alpha:
            Default fill opacity of both zones, in ``(0, 1]``.
        tp_alpha, sl_alpha:
            Per-zone opacity overrides (default: *zone_alpha*).
        tp_border_color, sl_border_color:
            Zone border colors (default: the theme's bull / bear colors).
        border_width:
            Zone border width in pixels.
        entry_line_color, entry_line_style, entry_line_width:
            Entry line styling (default: theme text color, solid, 1.5 px).
        line_width:
            Width of the SL/TP dashed level lines.
        price_format:
            ``str.format`` template for price labels, e.g. ``"{:,.2f}"``.
        show_labels:
            Master switch for all textual layers.
        show_zone_labels:
            Potential profit/loss labels inside the zones (default follows
            *show_labels*).
        show_info_box:
            The position information panel (default follows *show_labels*).
        show_exit_marker:
            The exit marker + price label (default follows *show_labels*;
            only drawn when the position has an exit price).
        show_hover:
            Attach the per-position zone hover tool.

        Returns
        -------
        Position
            The plotted position (same instance).
        """
        if not isinstance(position, Position):
            raise TypeError(
                f"position must be a tradingplot.Position, got {type(position).__name__}; "
                "build one directly or use add_long_position / add_short_position"
            )
        render_position(
            self._price,
            position,
            theme=self._theme,
            zone_alpha=zone_alpha,
            tp_alpha=tp_alpha,
            sl_alpha=sl_alpha,
            tp_border_color=tp_border_color,
            sl_border_color=sl_border_color,
            border_width=border_width,
            entry_line_color=entry_line_color,
            entry_line_style=entry_line_style,
            entry_line_width=entry_line_width,
            line_width=line_width,
            price_format=price_format,
            show_labels=show_labels,
            show_zone_labels=show_zone_labels,
            show_info_box=show_info_box,
            show_exit_marker=show_exit_marker,
            show_hover=show_hover,
        )
        self._position_records.append(position)
        return position

    def add_long_position(
        self,
        entry: float,
        sl: "float | None",
        tp: "float | None",
        entry_time,
        exit_time,
        exit_price: "float | None" = None,
        *,
        label: "str | None" = None,
        size: "float | None" = None,
        **options,
    ) -> Position:
        """Plot a long position tool.

        Parameters
        ----------
        entry:
            Entry price.  The reward zone spans entry -> ``tp`` and the risk
            zone entry -> ``sl``.
        sl, tp:
            Stop-loss / take-profit prices.  Either may be ``None``; when
            given they must satisfy ``sl < entry < tp``.
        entry_time, exit_time:
            Timestamps (or integer bar indices into the chart data) defining
            the position's horizontal span.
        exit_price:
            Optional actual exit price; draws a dotted exit level and enables
            the PnL readout.
        label:
            Optional text replacing ``LONG`` in the position box.
        size:
            Optional position size in units.  When supplied, potential
            profit/loss and realized PnL are shown in account currency.
        **options:
            Rendering options forwarded to :meth:`add_position`
            (``zone_alpha``, ``line_width``, ``price_format``, ``show_labels``).

        Examples
        --------
        >>> chart.add_long_position(
        ...     entry=2450, sl=2440, tp=2470,
        ...     entry_time=entry_time, exit_time=exit_time,
        ... )
        """
        position = Position(
            direction="long",
            entry_price=entry,
            sl=sl,
            tp=tp,
            entry_time=self._resolve_position_time(entry_time, "entry_time"),
            exit_time=self._resolve_position_time(exit_time, "exit_time"),
            exit_price=exit_price,
            label=label,
            size=size,
        )
        return self.add_position(position, **options)

    def add_short_position(
        self,
        entry: float,
        sl: "float | None",
        tp: "float | None",
        entry_time,
        exit_time,
        exit_price: "float | None" = None,
        *,
        label: "str | None" = None,
        size: "float | None" = None,
        **options,
    ) -> Position:
        """Plot a short position tool.

        Same as :meth:`add_long_position` but for a short position: the
        reward zone spans entry -> ``tp`` **below** the entry and the risk
        zone entry -> ``sl`` above it (``tp < entry < sl``).  Accepts the
        same ``size`` and rendering options as :meth:`add_long_position`.
        """
        position = Position(
            direction="short",
            entry_price=entry,
            sl=sl,
            tp=tp,
            entry_time=self._resolve_position_time(entry_time, "entry_time"),
            exit_time=self._resolve_position_time(exit_time, "exit_time"),
            exit_price=exit_price,
            label=label,
            size=size,
        )
        return self.add_position(position, **options)

    @property
    def positions(self) -> "tuple[Position, ...]":
        """Positions plotted on this chart so far."""
        return tuple(self._position_records)

    @property
    def trades(self) -> "tuple[Trade, ...]":
        """Trades added via :meth:`add_trades` so far."""
        return tuple(self._trade_records)

    def add_trades(
        self,
        trades,
        *,
        show_zones: bool = True,
        show_markers: bool = True,
        show_labels: bool = False,
        zone_alpha: float = DEFAULT_ZONE_ALPHA,
        line_width: float = DEFAULT_LINE_WIDTH,
        marker_size: int = 9,
        price_format: str = DEFAULT_PRICE_FORMAT,
    ) -> "list[Trade]":
        """Plot trades from a ``backtesting.py`` ``stats["_trades"]`` frame.

        Each trade is converted with
        :func:`tradingplot.integration.backtesting.trades_to_positions`
        (direction from the ``Size`` sign, bar indices mapped onto this
        chart's time axis, missing SL/TP tolerated, open trades projected to
        the last bar) and rendered as position zones, plus a single shared
        set of **entry/exit markers**: entry arrows colored by direction and
        exit dots colored by outcome (profitable = bull color, losing = bear
        color).  Hovering a marker shows the trade's details -- PnL, return,
        size, times and status.  One marker hover tool serves all trades, so
        large backtests stay light.

        Parameters
        ----------
        trades:
            A ``stats["_trades"]``-style :class:`pandas.DataFrame` (see
            :func:`~tradingplot.integration.backtesting.trades_to_positions`
            for the supported columns).  An empty frame is a no-op.
        show_zones:
            Render each trade as a position (risk/reward zones and level
            lines).  Trades without SL/TP simply get no zones.
        show_markers:
            Render the entry/exit markers.
        show_labels:
            Render per-trade price labels and direction boxes.  Disabled by
            default because many trades would overlap.
        zone_alpha, line_width, marker_size, price_format:
            Rendering options (see :meth:`add_position`).

        Returns
        -------
        list[Trade]
            The converted :class:`~tradingplot.trades.Trade` handles, in
            order.
        """
        converted = trades_to_positions(trades, index=self._data.index)
        if not converted:
            return []

        for trade in converted:
            if show_zones:
                self.add_position(
                    trade.position,
                    zone_alpha=zone_alpha,
                    line_width=line_width,
                    price_format=price_format,
                    show_labels=show_labels,
                    show_hover=False,  # one marker hover serves all trades
                )

        if show_markers:
            frame = build_marker_frame(converted, price_format=price_format)
            render_trade_markers(
                self._price,
                frame,
                theme=self._theme,
                marker_size=marker_size,
            )

        self._trade_records.extend(converted)
        return converted

    def add_positions(self, trades, **options) -> "list[Trade]":
        """Flexible alias matching the spec's ``chart.add_positions(...)``.

        Accepts either a ``stats["_trades"]``-style DataFrame (delegates to
        :meth:`add_trades`) or an iterable of
        :class:`~tradingplot.Position` instances (plots each with
        :meth:`add_position`; ``options`` are forwarded).
        """
        if isinstance(trades, pd.DataFrame):
            return self.add_trades(trades, **options)
        if isinstance(trades, (list, tuple)):
            if all(isinstance(item, Position) for item in trades):
                for position in trades:
                    self.add_position(position, **options)
                return []
            if all(isinstance(item, Trade) for item in trades):
                for trade in trades:
                    self.add_position(trade.position, **options)
                self._trade_records.extend(trades)
                return []
        raise TypeError(
            "add_positions accepts a backtesting.py stats['_trades'] DataFrame or an "
            "iterable of tradingplot.Position / tradingplot.Trade objects, got "
            f"{type(trades).__name__}"
        )

    # ------------------------------------------------------------------
    # public: annotations
    # ------------------------------------------------------------------
    def _lookup_bar(self, timestamp: pd.Timestamp) -> int:
        """Position of *timestamp* in the chart data; error with a hint."""
        try:
            return int(self._data.index.get_loc(timestamp))
        except KeyError as exc:
            raise DataValidationError(
                f"time {timestamp} is not a bar in the chart data; pass a bar index "
                "or a (time, price) pair instead"
            ) from exc

    def _placement_price(self, bar: int, placement: str, offset: float) -> float:
        """Signal price for a bar under a placement mode."""
        row = self._data.iloc[bar]
        bar_range = float(row["high"] - row["low"])
        if placement == "close":
            return float(row["close"])
        if placement == "below":
            return float(row["low"]) - offset * bar_range
        return float(row["high"]) + offset * bar_range  # "above"

    def _mask_points(self, mask: np.ndarray, side: str, placement: str, offset: float):
        """(time, price) points for a boolean signal mask."""
        rows = np.flatnonzero(mask)
        high = self._data["high"].to_numpy()[rows]
        low = self._data["low"].to_numpy()[rows]
        close = self._data["close"].to_numpy()[rows]
        bar_range = high - low
        if placement == "close":
            prices = close
        elif placement == "below":
            prices = low - offset * bar_range
        else:
            prices = high + offset * bar_range
        times = self._data.index[rows]
        return [(pd.Timestamp(time), float(price)) for time, price in zip(times, prices)]

    def _signal_points(self, value, side: str, placement: str, offset: float):
        """Normalize a signal input into ``(time, price)`` points.

        Accepted forms:

        1. boolean mask (Series / array of ``len(data)``) -> one signal per
           ``True`` bar, priced by *placement*;
        2. :class:`pandas.Series` of prices (indexed like the chart data or
           by resolvable times);
        3. list of datetimes / integer bar indices -> priced by *placement*;
        4. list of ``(time, price)`` pairs.
        """
        n = len(self._data)
        name = f"{side} signals"
        if value is None:
            return []

        if isinstance(value, pd.Series) and pd.api.types.is_bool_dtype(value.dtype):
            if len(value) != n:
                raise DataValidationError(
                    f"{name}: boolean mask has {len(value)} rows but the chart data "
                    f"has {n}; masks must align with the chart data"
                )
            return self._mask_points(value.to_numpy(dtype=bool), side, placement, offset)

        if isinstance(value, np.ndarray):
            if value.dtype == bool:
                if value.shape != (n,):
                    raise DataValidationError(
                        f"{name}: boolean mask has {value.shape[0]} rows but the chart "
                        f"data has {n}; masks must align with the chart data"
                    )
                return self._mask_points(value, side, placement, offset)
            if np.issubdtype(value.dtype, np.integer):
                points = []
                for item in value:
                    bar = int(item)
                    timestamp = self._resolve_position_time(bar, f"{name} entry")
                    points.append((timestamp, self._placement_price(bar, placement, offset)))
                return points
            raise DataValidationError(
                f"{name}: numeric arrays are ambiguous -- pass (time, price) pairs, a "
                "price Series, integer bar indices, or a boolean mask"
            )

        if isinstance(value, pd.Series):
            points = []
            for timestamp, price in value.items():
                if pd.isna(price):
                    continue
                resolved = self._resolve_position_time(timestamp, f"{name} time")
                points.append((resolved, float(price)))
            return points

        if isinstance(value, (list, tuple)):
            if not value:
                return []
            if all(isinstance(item, (bool, np.bool_)) for item in value):
                if len(value) != n:
                    raise DataValidationError(
                        f"{name}: boolean mask has {len(value)} rows but the chart data "
                        f"has {n}; masks must align with the chart data"
                    )
                return self._mask_points(np.asarray(value, dtype=bool), side, placement, offset)
            if all(isinstance(item, (list, tuple)) and len(item) == 2 for item in value):
                points = []
                for time, price in value:
                    if isinstance(price, bool) or not isinstance(price, (int, float, np.integer, np.floating)):
                        raise DataValidationError(
                            f"{name}: pair prices must be numbers, got {price!r}"
                        )
                    points.append(
                        (self._resolve_position_time(time, f"{name} time"), float(price))
                    )
                return points
            points = []
            for item in value:
                if isinstance(item, (list, tuple)):
                    raise DataValidationError(
                        f"{name}: mixtures of scalars and (time, price) pairs are not "
                        "supported; use one form throughout"
                    )
                if isinstance(item, float):
                    raise DataValidationError(
                        f"{name}: a list of numbers like {value[:3]!r} is ambiguous "
                        "(prices or bar indices?); pass (time, price) pairs, a price "
                        "Series, integer bar indices, or a boolean mask"
                    )
                resolved = self._resolve_position_time(item, f"{name} entry")
                if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                    points.append((resolved, self._placement_price(int(item), placement, offset)))
                else:
                    points.append(
                        (resolved, self._placement_price(self._lookup_bar(resolved), placement, offset))
                    )
            return points

        raise DataValidationError(
            f"{name}: unsupported input of type {type(value).__name__}; pass a boolean "
            "mask, a price Series, a list of times/bar indices, or (time, price) pairs"
        )

    def add_signals(
        self,
        buy_signals=None,
        sell_signals=None,
        *,
        buy_color: "str | None" = None,
        sell_color: "str | None" = None,
        buy_label: str = "Buy",
        sell_label: str = "Sell",
        size: int = 10,
        alpha: float = 0.95,
        offset: float = 0.3,
        placement: "str | None" = None,
        show_hover: bool = True,
        legend: bool = True,
    ) -> Annotation:
        """Plot buy and sell signal markers on the price chart.

        Signals are drawn as up-triangles (buys, below the candle) and
        inverted triangles (sells, above the candle) by default.

        Parameters
        ----------
        buy_signals, sell_signals:
            Any of: a **boolean mask** (Series/array of ``len(data)``), a
            **price Series** (indexed like the chart data), a **list of
            times or bar indices** (priced per ``placement``), or a **list
            of ``(time, price)`` pairs**.
        buy_color, sell_color:
            Marker colors (default: the theme's bull / bear colors).
        buy_label, sell_label:
            Marker and legend labels.
        size:
            Marker size in pixels.
        alpha:
            Marker opacity.
        offset:
            Distance from the candle as a fraction of the bar's high-low
            range (used by the ``"below"`` / ``"above"`` placements).
        placement:
            ``None`` (default) puts buys below and sells above the candles;
            ``"close"``, ``"below"`` or ``"above"`` forces one behavior.
        show_hover:
            Attach a hover readout (side, price, time).
        legend:
            Add legend entries for each side.

        Returns
        -------
        Annotation
            Handle covering both sides' renderers.
        """
        if placement is None:
            buy_placement, sell_placement = "below", "above"
        elif placement in ("below", "above", "close"):
            buy_placement = sell_placement = placement
        else:
            raise ValueError(
                f"placement must be None, 'below', 'above' or 'close', got {placement!r}"
            )
        if offset < 0:
            raise ValueError(f"offset must be >= 0, got {offset!r}")
        size = _positive_int(size, "size")
        alpha = _validate_alpha(alpha)

        buy_points = self._signal_points(buy_signals, "buy", buy_placement, offset)
        sell_points = self._signal_points(sell_signals, "sell", sell_placement, offset)

        record = Annotation(kind="signal", label=f"{buy_label} / {sell_label}")
        specs = (
            ("buy", buy_points, buy_color or self._theme.bull_color, "triangle", buy_label),
            ("sell", sell_points, sell_color or self._theme.bear_color, "inverted_triangle", sell_label),
        )
        for side, points, color, shape, label in specs:
            if not points:
                continue
            times = [time for time, _ in points]
            prices = [price for _, price in points]
            texts = [label] * len(points)
            renderer, hover, _ = render_point_markers(
                self._price,
                times,
                prices,
                texts,
                theme=self._theme,
                color=color,
                marker_shape=shape,
                size=size,
                alpha=alpha,
                hover_label="Signal",
                show_hover=show_hover,
            )
            record.renderers.append(renderer)
            if legend:
                self._ensure_legend(self._price)
                self._add_annotation_legend(label, [renderer])
        self._annotation_records.append(record)
        return record

    def _add_annotation_legend(self, label: str, renderers) -> None:
        legend_obj = self._legends.get(self._price)
        if legend_obj is not None:
            self._add_legend_item(legend_obj, label, renderers)

    def _add_legend_item(self, legend_obj, label: str, renderers) -> None:
        from .panels import add_legend_item

        add_legend_item(self._price, legend_obj, label, renderers)

    def add_marker(
        self,
        x,
        y: float,
        *,
        marker: str = "circle",
        color: "str | None" = None,
        size: int = 8,
        alpha: float = 0.95,
        label: "str | None" = None,
        show_hover: bool = True,
        legend: bool = False,
    ) -> Annotation:
        """Plot a single marker (e.g. an entry or exit event) on the chart.

        Parameters
        ----------
        x:
            Time (datetime or bar index).
        y:
            Price.
        marker:
            Bokeh marker name (``"circle"``, ``"triangle"``,
            ``"inverted_triangle"``, ``"diamond"``, ``"square"``, ...).
        color:
            Marker color (default: the theme's crosshair color).
        size, alpha:
            Marker size in pixels and opacity in ``(0, 1]``.
        label:
            Legend / hover text (default: ``"Marker"``).
        show_hover:
            Attach a hover readout with label, price and time.
        legend:
            Add a clickable legend entry.

        Returns
        -------
        Annotation
            Handle containing the marker renderer.
        """
        from bokeh.core.enums import MarkerType

        if marker not in MarkerType:
            raise ValueError(f"unknown marker {marker!r}; valid markers: {sorted(MarkerType)}")
        timestamp = self._resolve_position_time(x, "marker x")
        if isinstance(y, bool) or not isinstance(y, (int, float, np.integer, np.floating)):
            raise DataValidationError(f"marker y must be a number, got {y!r}")
        y = float(y)
        size = _positive_int(size, "size")
        alpha = _validate_alpha(alpha)
        resolved_label = label or "Marker"

        renderer, hover, _ = render_point_markers(
            self._price,
            [timestamp],
            [y],
            [resolved_label],
            theme=self._theme,
            color=color or self._theme.crosshair_color,
            marker_shape=marker,
            size=size,
            alpha=alpha,
            hover_label="Marker",
            show_hover=show_hover,
        )
        record = Annotation(kind="marker", label=resolved_label, renderers=[renderer])
        if legend:
            self._ensure_legend(self._price)
            self._add_annotation_legend(resolved_label, [renderer])
        self._annotation_records.append(record)
        return record

    def add_hline(
        self,
        price: float,
        *,
        color: "str | None" = None,
        style: str = "dashed",
        width: float = 1.0,
        alpha: float = 0.8,
        label: "str | None" = None,
        show_label: bool = True,
        label_position: str = "right",
        legend: bool = False,
    ) -> Annotation:
        """Horizontal support / resistance line spanning the whole chart.

        Parameters
        ----------
        price:
            Level price.
        color:
            Line color (default: the theme's crosshair color).
        style, width, alpha:
            Dash style, line width in pixels and opacity.
        label:
            Level text shown next to the line.
        show_label:
            Draw the edge label when *label* is supplied.
        label_position:
            ``"right"`` or ``"left"`` chart edge.
        legend:
            Reserved for API consistency; infinite ``Span`` layouts do not
            participate in Bokeh glyph legends.

        Returns
        -------
        Annotation
            Handle containing the span and optional label layout.
        """
        if isinstance(price, bool) or not isinstance(price, (int, float, np.integer, np.floating)):
            raise DataValidationError(f"hline price must be a number, got {price!r}")
        price = float(price)
        style = validate_line_style(style)
        alpha = _validate_alpha(alpha)
        width = _validate_width(width)
        if label_position not in ("left", "right"):
            raise ValueError(
                f"label_position must be 'left' or 'right', got {label_position!r}"
            )
        resolved_color = color or self._theme.crosshair_color

        span = render_level_span(
            self._price, price, color=resolved_color, style=style, width=width, alpha=alpha
        )
        record = Annotation(kind="hline", label=label, layouts=[span])
        if label is not None and show_label:
            x = self._data.index[-1] if label_position == "right" else self._data.index[0]
            level_label = render_level_label(
                self._price,
                x,
                price,
                label,
                theme=self._theme,
                color=resolved_color,
                position=label_position,
            )
            record.layouts.append(level_label)
        if legend and label is not None:
            # Spans cannot join glyph legends; note the level in the legend
            # is skipped for layout-only annotations.
            pass
        self._annotation_records.append(record)
        return record

    def _resolve_point(self, point, name: str) -> "tuple[pd.Timestamp, float]":
        """Resolve a ``(time_or_index, price)`` point."""
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise DataValidationError(
                f"{name} must be a (time, price) pair, got {point!r}"
            )
        time, price = point
        if isinstance(price, bool) or not isinstance(price, (int, float, np.integer, np.floating)):
            raise DataValidationError(f"{name} price must be a number, got {price!r}")
        return self._resolve_position_time(time, f"{name} time"), float(price)

    def add_trendline(
        self,
        start,
        end,
        *,
        extend: str = "none",
        color: "str | None" = None,
        style: str = "solid",
        width: float = 1.5,
        alpha: float = 1.0,
        label: str = "Trendline",
        show_hover: bool = True,
        legend: bool = False,
    ) -> Annotation:
        """Trendline between two ``(time_or_index, price)`` points.

        Parameters
        ----------
        start, end:
            ``(time, price)`` pairs (times may be bar indices).
        extend:
            ``"none"`` (segment only), ``"right"`` (project the ray to the
            last chart bar) or ``"both"`` (project to the first and last
            bars).  Projections use the line's slope.
        """
        x0, y0 = self._resolve_point(start, "trendline start")
        x1, y1 = self._resolve_point(end, "trendline end")
        if x0 == x1:
            raise DataValidationError(
                "trendline start and end must have different times"
            )
        if extend not in ("none", "right", "both"):
            raise ValueError(f"extend must be 'none', 'right' or 'both', got {extend!r}")

        if extend in ("right", "both"):
            last_time = pd.Timestamp(self._data.index[-1])
            if last_time > x1:
                y_target = extend_trendline(x0, y0, x1, y1, last_time)
                x1, y1 = last_time, y_target
        if extend == "both":
            first_time = pd.Timestamp(self._data.index[0])
            if first_time < x0:
                y_target = extend_trendline(x1, y1, x0, y0, first_time)
                x0, y0 = first_time, y_target

        renderer, hover = render_trendline(
            self._price,
            x0,
            y0,
            x1,
            y1,
            theme=self._theme,
            color=color or self._theme.text,
            style=style,
            width=width,
            alpha=alpha,
            label=label,
            show_hover=show_hover,
        )
        record = Annotation(kind="trendline", label=label, renderers=[renderer])
        if legend:
            self._ensure_legend(self._price)
            self._add_annotation_legend(label, [renderer])
        self._annotation_records.append(record)
        return record

    def add_rectangle(
        self,
        left,
        right,
        top: float,
        bottom: float,
        *,
        color: "str | None" = None,
        fill_alpha: float = 0.15,
        line_color: "str | None" = None,
        line_alpha: float = 0.6,
        line_width: float = 1.0,
        label: str = "Zone",
        show_hover: bool = True,
        legend: bool = False,
    ) -> Annotation:
        """Rectangle zone between two times and two prices.

        ``left``/``right`` accept times or bar indices and are swapped
        automatically when reversed; ``top``/``bottom`` likewise.  The
        remaining arguments control fill/line color, opacity and width,
        the zone label, hover readout and optional legend entry.

        Returns
        -------
        Annotation
            Handle containing the rectangle renderer.
        """
        left_time = self._resolve_position_time(left, "rectangle left")
        right_time = self._resolve_position_time(right, "rectangle right")
        if left_time > right_time:
            left_time, right_time = right_time, left_time
        if left_time == right_time:
            raise DataValidationError("rectangle left and right must differ")
        if isinstance(top, bool) or isinstance(bottom, bool) or not isinstance(top, (int, float, np.integer, np.floating)) or not isinstance(bottom, (int, float, np.integer, np.floating)):
            raise DataValidationError("rectangle top/bottom must be numbers")
        top, bottom = float(top), float(bottom)
        if top < bottom:
            top, bottom = bottom, top

        resolved_color = color or self._theme.crosshair_color
        renderer, hover = render_rectangle(
            self._price,
            left_time,
            right_time,
            top,
            bottom,
            theme=self._theme,
            fill_color=resolved_color,
            fill_alpha=fill_alpha,
            line_color=line_color or resolved_color,
            line_alpha=line_alpha,
            line_width=line_width,
            label=label,
            show_hover=show_hover,
            hover_kind="Zone",
        )
        record = Annotation(kind="rectangle", label=label, renderers=[renderer])
        if legend:
            self._ensure_legend(self._price)
            self._add_annotation_legend(label, [renderer])
        self._annotation_records.append(record)
        return record

    def add_fvg(
        self,
        start_time,
        end_time,
        top: float,
        bottom: float,
        *,
        direction: "str | None" = None,
        color: "str | None" = None,
        fill_alpha: float = 0.12,
        line_alpha: float = 0.4,
        line_width: float = 1.0,
        label: "str | None" = None,
        show_hover: bool = True,
        legend: bool = False,
    ) -> Annotation:
        """Fair Value Gap zone between two times and two prices.

        Parameters
        ----------
        start_time, end_time:
            Zone boundaries as datetimes or bar indices; reversed bounds are
            swapped automatically.
        top, bottom:
            Price boundaries; reversed values are swapped automatically.
        direction:
            ``"bullish"`` (green fill), ``"bearish"`` (red fill) or ``None``
            (neutral theme color) unless ``color`` is given.
        color, fill_alpha, line_alpha, line_width:
            Zone color and fill/line styling.
        label:
            Zone label (default: ``"Bullish FVG"`` / ``"Bearish FVG"`` /
            ``"FVG"``).
        show_hover, legend:
            Attach a hover readout and/or a clickable legend entry.

        Returns
        -------
        Annotation
            Handle containing the FVG rectangle renderer.
        """
        if direction not in (None, "bullish", "bearish"):
            raise ValueError(
                f"direction must be None, 'bullish' or 'bearish', got {direction!r}"
            )
        if color is None:
            color = {
                "bullish": self._theme.bull_color,
                "bearish": self._theme.bear_color,
                None: self._theme.crosshair_color,
            }[direction]
        if label is None:
            label = {
                "bullish": "Bullish FVG",
                "bearish": "Bearish FVG",
                None: "FVG",
            }[direction]

        start = self._resolve_position_time(start_time, "fvg start_time")
        end = self._resolve_position_time(end_time, "fvg end_time")
        if start > end:
            start, end = end, start
        if start == end:
            raise DataValidationError("fvg start_time and end_time must differ")
        if isinstance(top, bool) or isinstance(bottom, bool) or not isinstance(top, (int, float, np.integer, np.floating)) or not isinstance(bottom, (int, float, np.integer, np.floating)):
            raise DataValidationError("fvg top/bottom must be numbers")
        top, bottom = float(top), float(bottom)
        if top < bottom:
            top, bottom = bottom, top

        renderer, hover = render_rectangle(
            self._price,
            start,
            end,
            top,
            bottom,
            theme=self._theme,
            fill_color=color,
            fill_alpha=fill_alpha,
            line_color=color,
            line_alpha=line_alpha,
            line_width=line_width,
            label=label,
            show_hover=show_hover,
            hover_kind="FVG",
            direction_text=direction,
        )
        record = Annotation(kind="fvg", label=label, renderers=[renderer])
        if legend:
            self._ensure_legend(self._price)
            self._add_annotation_legend(label, [renderer])
        self._annotation_records.append(record)
        return record

    def add_fvgs(self, fvgs, **options) -> "list[Annotation]":
        """Plot multiple FVG zones, e.g. from :func:`tradingplot.find_fvgs`.

        Each item must be a mapping with ``direction``, ``top``, ``bottom``,
        ``start_time`` and ``end_time`` (extra keys such as ``gap_pct`` are
        ignored).  ``options`` forward to :meth:`add_fvg`.
        """
        records = []
        for zone in fvgs:
            if not isinstance(zone, dict):
                raise TypeError(
                    f"fvgs must be mappings as returned by tradingplot.find_fvgs, "
                    f"got {type(zone).__name__}"
                )
            missing = [
                key
                for key in ("direction", "top", "bottom", "start_time", "end_time")
                if key not in zone
            ]
            if missing:
                raise DataValidationError(f"fvg zone is missing key(s) {missing}: {zone!r}")
            records.append(
                self.add_fvg(
                    zone["start_time"],
                    zone["end_time"],
                    zone["top"],
                    zone["bottom"],
                    direction=zone["direction"],
                    **options,
                )
            )
        return records

    def add_fibonacci(
        self,
        start,
        end,
        *,
        levels=FIB_LEVELS,
        color: str = FIB_COLOR,
        style: str = "solid",
        width: float = 1.0,
        alpha: float = 0.9,
        extend: str = "right",
        price_format: str = "{:,.2f}",
        show_labels: bool = True,
        label: str = "Fibonacci",
        legend: bool = False,
    ) -> Annotation:
        """Fibonacci retracement levels over a price swing.

        Parameters
        ----------
        start, end:
            ``(time, price)`` swing points (level ``0`` sits at *end*,
            level ``1`` at *start* -- the retracement convention).
        levels:
            Fractions in ``[0, 1]`` to draw (default: the standard
            ``0 / 0.236 / 0.382 / 0.5 / 0.618 / 0.786 / 1`` set).
        extend:
            ``"none"`` / ``"right"`` / ``"both"``; ``"right"`` extends the
            levels to the last chart bar (TradingView behavior).

        Returns
        -------
        Annotation
            With ``data={"levels": {"0.618": 123.45, ...}}`` resolved to
            actual prices.
        """
        x0, y0 = self._resolve_point(start, "fibonacci start")
        x1, y1 = self._resolve_point(end, "fibonacci end")
        if x0 == x1:
            raise DataValidationError("fibonacci start and end must have different times")

        renderers, layouts, resolved = render_fibonacci(
            self._price,
            x0,
            y0,
            x1,
            y1,
            theme=self._theme,
            levels=levels,
            color=color,
            style=style,
            width=width,
            alpha=alpha,
            extend=extend,
            price_format=price_format,
            show_labels=show_labels,
            first_time=pd.Timestamp(self._data.index[0]),
            last_time=pd.Timestamp(self._data.index[-1]),
        )
        record = Annotation(
            kind="fibonacci", label=label, renderers=renderers, layouts=layouts, data={"levels": resolved}
        )
        if legend and renderers:
            self._ensure_legend(self._price)
            self._add_annotation_legend(label, renderers)
        self._annotation_records.append(record)
        return record

    def add_bos(
        self,
        start,
        end,
        *,
        direction: str = "bullish",
        label: "str | None" = None,
        color: "str | None" = None,
        style: str = "dashed",
        width: float = 1.5,
        alpha: float = 0.9,
        marker: bool = True,
        show_hover: bool = True,
        legend: bool = False,
    ) -> Annotation:
        """Break of Structure: line from a swing point to its break.

        Parameters
        ----------
        start, end:
            ``(time, price)`` pairs -- the structure swing point and the
            break point.
        direction:
            ``"bullish"`` (break above a prior high) or ``"bearish"``.
        label:
            Text at the break point (default ``"BOS"``), colored by
            direction.
        """
        return self._add_structure_break(
            "bos",
            start,
            end,
            direction=direction,
            label=label or "BOS",
            color=color,
            style=style,
            width=width,
            alpha=alpha,
            marker=marker,
            show_hover=show_hover,
            legend=legend,
        )

    def add_choch(
        self,
        start,
        end,
        *,
        direction: str = "bullish",
        label: "str | None" = None,
        color: "str | None" = None,
        style: str = "dashed",
        width: float = 1.5,
        alpha: float = 0.9,
        marker: bool = True,
        show_hover: bool = True,
        legend: bool = False,
    ) -> Annotation:
        """Change of Character: line from a swing point to its break.

        Same parameters as :meth:`add_bos`; the label defaults to
        ``"CHoCH"`` to mark a trend-character change.
        """
        return self._add_structure_break(
            "choch",
            start,
            end,
            direction=direction,
            label=label or "CHoCH",
            color=color,
            style=style,
            width=width,
            alpha=alpha,
            marker=marker,
            show_hover=show_hover,
            legend=legend,
        )

    def _add_structure_break(
        self,
        kind: str,
        start,
        end,
        *,
        direction: str,
        label: str,
        color,
        style: str,
        width: float,
        alpha: float,
        marker: bool,
        show_hover: bool,
        legend: bool,
    ) -> Annotation:
        if direction not in ("bullish", "bearish"):
            raise ValueError(
                f"direction must be 'bullish' or 'bearish', got {direction!r}"
            )
        x0, y0 = self._resolve_point(start, f"{kind} start")
        x1, y1 = self._resolve_point(end, f"{kind} end")
        if x0 == x1:
            raise DataValidationError(f"{kind} start and end must have different times")
        resolved_color = color or (
            self._theme.bull_color if direction == "bullish" else self._theme.bear_color
        )
        renderers, layouts, hover = render_structure_break(
            self._price,
            x0,
            y0,
            x1,
            y1,
            theme=self._theme,
            color=resolved_color,
            style=style,
            width=width,
            alpha=alpha,
            label=label,
            direction=direction,
            marker=marker,
            show_hover=show_hover,
        )
        record = Annotation(
            kind=kind, label=label, renderers=renderers, layouts=layouts, data={"direction": direction}
        )
        if legend and renderers:
            self._ensure_legend(self._price)
            self._add_annotation_legend(label, renderers)
        self._annotation_records.append(record)
        return record

    def add_text(
        self,
        x,
        y: float,
        text: str,
        *,
        color: "str | None" = None,
        size: int = 10,
        anchor: str = "center_center",
        align: str = "center",
        x_offset: int = 0,
        y_offset: int = 0,
        font_style: str = "normal",
        background: bool = False,
    ) -> Annotation:
        """Text annotation at data coordinates.

        Parameters
        ----------
        x, y:
            Time (or bar index) and price to anchor the text.
        text:
            The text to display.
        color:
            Text color (default: the theme's text color).
        size:
            Font size in pixels.
        anchor:
            Which point of the text box sits at ``(x, y)`` -- a
            ``"{vertical}_{horizontal}"`` name such as ``"center_center"``,
            ``"bottom_left"``, ``"top_right"``.
        background:
            Draw a themed chip behind the text.
        """
        timestamp = self._resolve_position_time(x, "text x")
        if isinstance(y, bool) or not isinstance(y, (int, float, np.integer, np.floating)):
            raise DataValidationError(f"text y must be a number, got {y!r}")
        y = float(y)
        size = _positive_int(size, "size")
        resolved_color = color or self._theme.text
        background_color = self._theme.background if background else None
        border_color = self._theme.grid if background else None

        label = render_text(
            self._price,
            timestamp,
            y,
            text,
            color=resolved_color,
            size=size,
            anchor=anchor,
            align=align,
            x_offset=x_offset,
            y_offset=y_offset,
            font_style=font_style,
            background_color=background_color,
            border_color=border_color,
        )
        record = Annotation(kind="text", label=str(text), layouts=[label])
        self._annotation_records.append(record)
        return record

    @property
    def annotations(self) -> "tuple[Annotation, ...]":
        """Annotations added to this chart so far."""
        return tuple(self._annotation_records)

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
        """The shared Bokeh ``ColumnDataSource`` backing the price panel."""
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
    def indicators(self) -> "tuple[Indicator, ...]":
        """Handles of every indicator added so far."""
        return tuple(self._indicator_records)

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
            f"volume={self._volume_figure is not None}, "
            f"indicators={len(self._indicator_records)}, "
            f"positions={len(self._position_records)}, "
            f"trades={len(self._trade_records)}, "
            f"annotations={len(self._annotation_records)})"
        )


def _validate_width(width) -> float:
    return validate_positive_number(width, name="width")


def _validate_alpha(alpha) -> float:
    return validate_alpha(alpha)
