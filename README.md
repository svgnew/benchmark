# SVG.new Benchmark

Public 100-image dataset, per-image measurements, and reproducible scoring script for the [SVG.new benchmark](https://svg.new/benchmark).

## Contents

- `inputs/` — 100 original square raster inputs (10 per category across 10 categories; zero customer uploads).
- `ground-truth/` — 10 hand-authored source SVGs rendered to 768×768 PNGs for the `SVG round-trips` category.
- `results.json` — Complete per-image measurements and scores across all 8 engines.
- `score.py` — Standalone script to score any directory of SVG outputs against `inputs/`.

*(Raw third-party engine SVG outputs are omitted to keep this repository lightweight; live SVGs for the featured examples can be inspected directly on [svg.new/benchmark](https://svg.new/benchmark).)*

## Engines (December 2026)

All engines were run at default settings without per-image tuning.

| Engine ID | Name | Execution | Pricing basis |
| --- | --- | --- | --- |
| `svgnew` | SVG.new | Hosted API (`v.svg.new`) | $0.01 / image |
| `recraft-pro` | Recraft Vectorize Pro | Hosted API (Recraft on fal.ai) | $0.04 / image |
| `vectorizer-ai` | Vectorizer.AI | Hosted API (vectorizer.ai) | $0.20 / image (50-credit starter tier; ~$0.05 enterprise) |
| `recraft` | Recraft Vectorize | Hosted API (Recraft on fal.ai) | $0.01 / image |
| `vtracer` | VTracer 0.6.5 | Local CLI (Apple M4) | $0 (open source; compute excluded) |
| `image2svg` | Image2SVG | Hosted API (fal.ai) | $0.005 / image |
| `unlimited-svg` | Unlimited-SVG | Hosted API (Baidu on fal.ai) | Token-billed (median ~$0.14 / image) |
| `nano-banana` | Nano Banana 3 SVG | Hosted API (Google SVG Layering on fal.ai) | $1.00 / image |

> **Development note:** This 100-image suite also guided development of `SVG.new` (for example, iterating on halftone dot-screen cleanup), so results reflect an in-distribution evaluation on a public suite rather than a blind holdout.

## Scoring formulas

Each SVG is rasterized at `768×768` px over opaque white using `rsvg-convert` (`librsvg`).

- **Fidelity (0–100):** `0.45 * 100*exp(-12*LPIPS) + 0.30 * 100*SSIM^10 + 0.25 * 100*DINOv2^6`
  (AlexNet LPIPS, `scikit-image` SSIM, and `facebook/dinov2-base` patch-token cosine similarity).
- **Editability (0–100):** `0.50 * 100/(1+(shapes/800)^1.5)*exp(-speckles/80) + 0.25 * 100/(1+(kB/300)^1.5) + 0.25 * vector`
  (`shapes` = count of `<path>`, `<polygon>`, `<polyline>`, `<rect>`, `<circle>`, `<ellipse>`, `<line>`; `vector` = `0` if an embedded `<image>` raster is present, else `100`).
- **Combined score:** `0` if embedded raster, else `0.75 * Fidelity + 0.25 * Editability` (Balanced), `1.00 * Fidelity` (Pure Fidelity), or `0.60 * Fidelity + 0.40 * Editability` (Clean paths).

## Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Requires rsvg-convert (librsvg) on PATH.
# Score a directory containing <slug>.svg files matching inputs/:
python3 score.py --svg-dir ./my-engine-svgs --out my-results.json
```

## License

- `inputs/` and `ground-truth/`: **CC0 1.0 Universal** (public domain)
- `score.py`, `results.json`, and documentation: **MIT License**
