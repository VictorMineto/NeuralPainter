# Neural Painter

**Image reconstruction through adaptive brush search and differentiable optimization.**

Neural Painter reconstructs images using ordered, translucent Gaussian brush strokes rather than copying pixels. It combines residual-guided stochastic search, analytical color fitting and optional differentiable PyTorch refinement.

[![CI](https://github.com/VictorMineto/Neural_Painter/actions/workflows/ci.yml/badge.svg)](https://github.com/VictorMineto/Neural_Painter/actions/workflows/ci.yml)

## Gallery

Four original procedural artworks, reconstructed at **64 × 64 with 1,800 iterations**, 24 candidate strokes per iteration and seed 7. The animated panels show the target, evolving canvas and amplified error map, from left to right. Static PNGs retain full 8-bit RGB fidelity; GIF previews use a limited palette.

### 01 · Alpine Dusk

<p align="center"><img src="assets/gallery/alpine_dusk/painting.gif" width="768" alt="Alpine Dusk: target, evolving canvas and error map"></p>

<p align="center"><em>49.34 dB final PSNR · 1681 accepted strokes</em></p>

![Reconstruction checkpoints](assets/gallery/alpine_dusk/comparison.png)

*Target → 240 → 480 → 960 → 1,800 iterations.*

[Target PNG](neural_painter/data/alpine_dusk.png) · [Final PNG](assets/gallery/alpine_dusk/final.png) · [Raw metrics](assets/gallery/alpine_dusk/metrics.json)

### 02 · Sunset Harbor

<p align="center"><img src="assets/gallery/sunset_harbor/painting.gif" width="768" alt="Sunset Harbor: target, evolving canvas and error map"></p>

<p align="center"><em>41.52 dB final PSNR · 1755 accepted strokes</em></p>

![Reconstruction checkpoints](assets/gallery/sunset_harbor/comparison.png)

*Target → 240 → 480 → 960 → 1,800 iterations.*

[Target PNG](neural_painter/data/sunset_harbor.png) · [Final PNG](assets/gallery/sunset_harbor/final.png) · [Raw metrics](assets/gallery/sunset_harbor/metrics.json)

### 03 · Desert Monolith

<p align="center"><img src="assets/gallery/desert_monolith/painting.gif" width="768" alt="Desert Monolith: target, evolving canvas and error map"></p>

<p align="center"><em>48.23 dB final PSNR · 1688 accepted strokes</em></p>

![Reconstruction checkpoints](assets/gallery/desert_monolith/comparison.png)

*Target → 240 → 480 → 960 → 1,800 iterations.*

[Target PNG](neural_painter/data/desert_monolith.png) · [Final PNG](assets/gallery/desert_monolith/final.png) · [Raw metrics](assets/gallery/desert_monolith/metrics.json)

### 04 · Abstract Garden

<p align="center"><img src="assets/gallery/abstract_garden/painting.gif" width="768" alt="Abstract Garden: target, evolving canvas and error map"></p>

<p align="center"><em>36.70 dB final PSNR · 1741 accepted strokes</em></p>

![Reconstruction checkpoints](assets/gallery/abstract_garden/comparison.png)

*Target → 240 → 480 → 960 → 1,800 iterations.*

[Target PNG](neural_painter/data/abstract_garden.png) · [Final PNG](assets/gallery/abstract_garden/final.png) · [Raw metrics](assets/gallery/abstract_garden/metrics.json)

## System architecture

![Neural Painter architecture](assets/architecture.svg)

The optimizer samples candidates from residual energy, proposes brush geometry at progressively finer scales, computes optimal bounded RGB colors, and retains improvements. Local candidate scoring reduces computational cost; the Python engine verifies the accepted stroke on the full canvas. Optional Adam refinement adjusts colors and opacity with differentiable compositing.

[Mathematical formulation and evaluation protocol](docs/method.md)

## High-fidelity benchmark

PSNR (dB) at checkpoints within the same 1,800-iteration run:

| Artwork | 240 | 480 | 960 | 1,800 | Final MSE |
|---|---:|---:|---:|---:|---:|
| Alpine Dusk | 29.63 | 33.28 | 42.39 | 49.34 | 1.165e-5 |
| Sunset Harbor | 24.66 | 26.48 | 33.25 | 41.52 | 7.043e-5 |
| Desert Monolith | 29.60 | 32.97 | 41.68 | 48.23 | 1.504e-5 |
| Abstract Garden | 21.31 | 23.54 | 29.33 | 36.70 | 2.138e-4 |

These are measured results from the bundled JavaScript reference generator, not the PyTorch refinement stage. The reference uses its own RNG and truncated local Gaussian rendering; the Python implementation verifies full-canvas updates. Metrics precede GIF quantization. Checkpoints share a radius schedule designed for the full budget, so they are not independent shorter runs. Targets are original procedural illustrations, not reproductions of existing paintings.

## Quick start

Python 3.10+; CPU is sufficient.

```bash
git clone https://github.com/VictorMineto/Neural_Painter.git
cd Neural_Painter
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
neural-painter --gallery --output runs/gallery
pytest -q
```

Paint a custom photograph, compare methods, or enable optional refinement:

```bash
neural-painter --input photo.jpg --output runs/photo --size 128 --strokes 2400
neural-painter --scene alpine_dusk --size 96 --strokes 1800 --compare
neural-painter --scene sunset_harbor --size 64 --strokes 960 --refine 80
```

Gallery mode exports per-scene target/reconstruction PNGs, GIFs, stroke JSON and metrics, plus a summary. Stroke JSON records the stochastic stage. Refinement is optional and memory-limited.

Reproduce the exact published gallery using Node.js 18+:

```bash
node scripts/build_reference_gallery.mjs
```

## Repository structure

| Path | Responsibility |
|---|---|
| `neural_painter/engine.py` | Uniform and adaptive search, differentiable renderer |
| `neural_painter/scene.py` | Built-in artwork loader |
| `neural_painter/cli.py` | Single-image and gallery experiment orchestration |
| `neural_painter/visualize.py` | GIFs, amplified error maps and metrics |
| `scripts/build_reference_gallery.mjs` | Reproducible reference experiments |
| `tests/` | Numerical, deterministic and export checks |
| `assets/gallery/` | Published measured reconstructions |
| `docs/` | Mathematical method and evaluation |

## Limitations

This is per-image inverse graphics, not training a generalizable neural network. MSE and PSNR quantify pixel fidelity, not artistic merit. The built-in targets are low-resolution illustrations; complex high-resolution images require larger budgets and additional evaluation. Compare methods with matched configurations and multiple seeds, and include both search and refinement in total runtime.

[Original 240-iteration experiment](assets/reference_metrics.json)
