"""Regenerate every example chart and the HTML gallery.

Run from the repository root after installing the package and optional
backtesting dependency::

    python examples/render_all.py

Generated files are written to ``examples/_output/`` and are intentionally
ignored by Git.  The script uses only the standard library plus the example
dependencies; it never opens a browser.
"""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
OUTPUT = EXAMPLES / "_output"


# (script, output filename, extra CLI arguments, title, description)
CHARTS = [
    (
        "with_annotations.py",
        "with_annotations.html",
        [],
        "Annotations · signals, S/R, trendline, Fibonacci, FVG, BOS/CHoCH",
        "All annotation types in one chart, detected FVGs, extended trendline ray and golden-pocket text",
    ),
    (
        "with_backtesting.py",
        "with_backtesting.html",
        [],
        "Backtesting integration · real backtesting.py run",
        'stats["_trades"]: risk/reward zones per trade, entry/exit markers and hover PnL readouts',
    ),
    (
        "with_positions.py",
        "with_positions.html",
        [],
        "Position tools · long & short with risk/reward zones",
        "TradingView-style zones with profit/loss amounts, info panels, exit markers and hover readouts",
    ),
    (
        "with_indicators.py",
        "with_indicators.html",
        [],
        "Indicators · EMA, SMA, WMA, Bollinger, VWAP, RSI, MACD",
        "Overlays + separate panels, a custom registered indicator and weekly-anchored VWAP",
    ),
    (
        "basic_candles.py",
        "basic_candles_dark.html",
        [],
        "Basic candles · dark theme",
        "240 synthetic daily bars, volume subplot and WebGL backend",
    ),
    (
        "basic_candles.py",
        "basic_candles_light.html",
        ["--theme", "light"],
        "Basic candles · light theme",
        "The same data on the light palette",
    ),
]


def write_gallery() -> Path:
    """Write a small, self-contained gallery linking to the generated charts."""
    cards = []
    for script, filename, _, title, description in CHARTS:
        cards.append(
            f'  <a class="card" href="{filename}"><b>{html.escape(title)}</b>'
            f"<span>{html.escape(description)}</span></a>"
        )
    gallery = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>tradingplot · examples</title>
  <style>
    body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif; background: #0d1017; color: #d1d4dc; margin: 0; padding: 32px; }
    main { max-width: 1000px; margin: auto; }
    h1 { font-size: 25px; font-weight: 650; }
    p.sub { color: #9298a8; margin-top: -8px; }
    a.card { display: block; margin: 16px 0; padding: 18px 20px; border: 1px solid #2a2e39; border-radius: 10px; text-decoration: none; color: #d1d4dc; background: #131722; }
    a.card:hover { border-color: #2962ff; }
    a.card b { font-size: 15px; }
    a.card span { display: block; color: #9298a8; font-size: 13px; margin-top: 4px; }
    .links { margin: 22px 0; font-size: 14px; }
    .links a { color: #8fb3ff; margin-right: 16px; }
  </style>
</head>
<body>
<main>
  <h1>tradingplot — Examples</h1>
  <p class="sub">Interactive Bokeh charts. Pan, wheel-zoom, crosshair, hover readouts, and click legend entries to toggle items.</p>
  <p class="links"><a href="../../docs/index.html">Documentation</a><a href="../README.md">Example commands</a><a href="../backtesting_project/README.md">Backtesting project</a></p>
""" + "\n".join(cards) + """
</main>
</body>
</html>
"""
    path = OUTPUT / "index.html"
    path.write_text(gallery, encoding="utf-8")
    return path


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for script, filename, extra, _, _ in CHARTS:
        destination = OUTPUT / filename
        command = [
            sys.executable,
            str(EXAMPLES / script),
            "--save",
            str(destination),
            *extra,
        ]
        print("+", " ".join(command), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
    gallery = write_gallery()
    print(f"saved gallery to {gallery}")


if __name__ == "__main__":
    main()
