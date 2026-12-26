"""Chart themes, palettes and Bokeh figure/legend styling.

``DARK`` and ``LIGHT`` are ready-to-use :class:`Theme` instances.  Pass a
theme name to :class:`tradingplot.Chart`, or build a custom immutable theme
and override candle colors with :func:`with_colors`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Theme:
    """Visual palette used across all chart components.

    Attributes
    ----------
    name:
        Identifier of the theme.
    background, text, grid:
        Panel background, foreground text and grid line colors.
    bull_color, bear_color:
        Candle / volume colors for bullish and bearish bars.
    crosshair_color:
        Color of the crosshair overlay.
    volume_alpha:
        Fill opacity applied to volume bars.
    grid_alpha:
        Opacity applied to grid lines.
    """

    name: str
    background: str
    text: str
    grid: str
    bull_color: str
    bear_color: str
    crosshair_color: str
    volume_alpha: float = 0.55
    grid_alpha: float = 0.6


DARK = Theme(
    name="dark",
    background="#131722",
    text="#d1d4dc",
    grid="#2a2e39",
    bull_color="#26a69a",
    bear_color="#ef5350",
    crosshair_color="#758696",
)

LIGHT = Theme(
    name="light",
    background="#ffffff",
    text="#131722",
    grid="#e0e3eb",
    bull_color="#26a69a",
    bear_color="#ef5350",
    crosshair_color="#9598a1",
)

THEMES: dict[str, Theme] = {"dark": DARK, "light": LIGHT}

# Default color cycle for indicator lines, assigned automatically when no
# explicit color is passed to add_indicator / add_line.
LINE_PALETTE: tuple[str, ...] = (
    "#2962ff",  # blue
    "#ff9800",  # orange
    "#26c6da",  # cyan
    "#ab47bc",  # purple
    "#e91e63",  # pink
    "#ffd54f",  # amber
    "#66bb6a",  # green
    "#42a5f5",  # light blue
)


def get_theme(theme: "str | Theme") -> Theme:
    """Resolve ``"dark"``, ``"light"`` or a :class:`Theme` instance."""
    if isinstance(theme, Theme):
        return theme
    if isinstance(theme, str):
        key = theme.strip().lower()
        if key in THEMES:
            return THEMES[key]
        raise ValueError(
            f"unknown theme {theme!r}; available themes: {sorted(THEMES)} "
            "(or pass a tradingplot.Theme instance)"
        )
    raise TypeError(
        f"theme must be 'dark', 'light' or a tradingplot.Theme instance, "
        f"got {type(theme).__name__}"
    )


def with_colors(
    theme: Theme,
    *,
    bull_color: "str | None" = None,
    bear_color: "str | None" = None,
) -> Theme:
    """Return *theme* with the candle colors overridden where given."""
    overrides: dict[str, str] = {}
    if bull_color is not None:
        overrides["bull_color"] = bull_color
    if bear_color is not None:
        overrides["bear_color"] = bear_color
    return replace(theme, **overrides) if overrides else theme


def style_figure(fig, theme: Theme, *, hide_x_axis: bool = False) -> None:
    """Apply *theme* colors to a Bokeh figure in place."""
    fig.background_fill_color = theme.background
    fig.border_fill_color = theme.background
    fig.outline_line_color = None

    fig.xgrid.grid_line_color = theme.grid
    fig.xgrid.grid_line_alpha = theme.grid_alpha
    fig.ygrid.grid_line_color = theme.grid
    fig.ygrid.grid_line_alpha = theme.grid_alpha
    fig.xgrid.minor_grid_line_color = None
    fig.ygrid.minor_grid_line_color = None

    for axis in fig.axis:
        axis.axis_label_text_color = theme.text
        axis.major_label_text_color = theme.text
        axis.major_label_text_font_size = "10px"
        axis.axis_line_color = theme.grid
        axis.major_tick_line_color = theme.grid
        axis.minor_tick_line_color = None

    if fig.title is not None:
        fig.title.text_color = theme.text
        fig.title.text_font_size = "13px"

    if hide_x_axis:
        # With a volume subplot below, the bottom axis of the price panel is
        # redundant -- TradingView shows dates only once, under the volume.
        fig.xaxis.visible = False


def style_legend(legend, theme: Theme) -> None:
    """Style a Bokeh legend with *theme* colors (in place)."""
    legend.location = "top_left"
    legend.label_text_color = theme.text
    legend.label_text_font_size = "10px"
    legend.background_fill_color = theme.background
    legend.background_fill_alpha = 0.8
    legend.border_line_color = theme.grid
    legend.border_line_alpha = 0.9
    legend.padding = 6
    legend.spacing = 0
    legend.click_policy = "hide"  # click a legend entry to toggle its renderers
