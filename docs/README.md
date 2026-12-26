# Documentation site

This directory contains a dependency-free static documentation site:

- `index.html` — overview, quick start and example links.
- `installation.html` — installation, OHLCV data contract, output modes and troubleshooting.
- `api.html` — public API reference for charts, models, indicators, integration and helpers.
- `assets/styles.css` — shared responsive styling; no external assets or build step.

To preview locally from the repository root:

```bash
python -m http.server 8000 --bind 0.0.0.0 --directory .
```

Then open `docs/` in a browser. The example cards point to generated charts
under `examples/_output/`; create them with:

```bash
python examples/render_all.py
```

The HTML files are the documentation source, so they can be edited directly.
Generated Bokeh HTML and `examples/_output/` are intentionally not committed.
