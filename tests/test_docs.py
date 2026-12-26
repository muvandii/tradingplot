"""Smoke tests for the user-facing documentation and example project."""

from pathlib import Path

import tradingplot as tp


ROOT = Path(__file__).resolve().parents[1]


def test_documentation_site_entry_points_exist():
    for relative in (
        "docs/index.html",
        "docs/installation.html",
        "docs/api.html",
        "docs/assets/styles.css",
        "docs/README.md",
    ):
        path = ROOT / relative
        assert path.is_file(), relative
        assert path.stat().st_size > 0, relative

    installation = (ROOT / "docs/installation.html").read_text(encoding="utf-8")
    assert "Data contract" in installation
    assert "volume=False" in installation
    assert "render_all.py" in installation


def test_api_reference_covers_public_chart_surface():
    reference = (ROOT / "docs/api.html").read_text(encoding="utf-8")
    for method in (
        "add_indicator",
        "add_line",
        "add_position",
        "add_long_position",
        "add_short_position",
        "add_trades",
        "add_positions",
        "add_signals",
        "add_marker",
        "add_hline",
        "add_trendline",
        "add_rectangle",
        "add_fvg",
        "add_fvgs",
        "add_fibonacci",
        "add_bos",
        "add_choch",
        "add_text",
        "show",
        "save",
    ):
        assert method in reference, method
    assert "size=None" in reference
    assert "trades_to_positions" in reference
    assert "find_fvgs" in reference


def test_backtesting_project_and_gallery_generator_are_present():
    project = ROOT / "examples/backtesting_project"
    assert (project / "README.md").is_file()
    assert (project / "strategy.py").is_file()
    runner = (project / "run.py").read_text(encoding="utf-8")
    assert "Backtest(data, SmaCross" in runner
    assert 'stats["_trades"]' in runner
    assert (ROOT / "examples/render_all.py").is_file()
    assert (ROOT / "examples/README.md").is_file()


def test_package_version_matches_project_metadata():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{tp.__version__}"' in pyproject
    assert tp.__version__ == "0.6.0"
