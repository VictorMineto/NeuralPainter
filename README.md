# Neural Painter

**Image reconstruction through adaptive brush search and differentiable optimization.**

Neural Painter reconstructs images using ordered, translucent Gaussian brush strokes rather than copying pixels. It combines residual-guided stochastic search, analytical color fitting and optional differentiable PyTorch refinement.

[![CI](https://github.com/VictorMineto/Neural_Painter/actions/workflows/ci.yml/badge.svg)](https://github.com/VictorMineto/Neural_Painter/actions/workflows/ci.yml)

## Demonstration

### Alpine Dusk

<p align="center"><img src="assets/gallery/alpine_dusk/painting.gif" width="640" alt="Alpine Dusk: reference on the left, evolving reconstruction on the right"></p>

<p align="center"><em>Reference (left) · Progressive reconstruction (right) — 1,800 iterations</em></p>

<p align="center"><b>49.34 dB PSNR</b> · 1,681 accepted strokes · 1.165 × 10⁻⁵ final MSE</p>

| Reference | Final reconstruction |
|:---:|:---:|
| <img src="neural_painter/data/alpine_dusk.png" width="256" alt="Reference"> | <img src="assets/gallery/alpine_dusk/final.png" width="256" alt="Final reconstruction"> |

[Original PNGs and numerical results](assets/gallery/alpine_dusk/metrics.json)

## System architecture

![Neural Painter architecture](assets/architecture.svg)

The optimizer samples candidates from residual energy, proposes brush geometry at progressively finer scales, computes optimal bounded RGB colors, and retains improvements. Local candidate scoring reduces computational cost; the Python engine verifies the accepted stroke on the full canvas. Optional Adam refinement adjusts colors and opacity with differentiable compositing.

[Mathematical formulation and evaluation protocol](docs/method.md)

## High-fidelity benchmark

PSNR (dB) at checkpoints within the same 1,800-iteration Alpine Dusk run (64 × 64 RGB, 24 candidates per iteration, seed 7):

| 240 | 480 | 960 | 1,800 | Final MSE |
|---:|---:|---:|---:|---:|
| 29.63 | 33.28 | 42.39 | **49.34** | 1.165e-5 |

These are measured results from the bundled JavaScript reference generator, not the PyTorch refinement stage. The reference uses its own RNG and truncated local Gaussian rendering; the Python implementation verifies full-canvas updates. Metrics precede GIF quantization. The animation uses smooth display upsampling and an adaptive palette; it does not increase the underlying 64 × 64 numerical resolution. Checkpoints share a radius schedule designed for the full budget, so they are not independent shorter runs. Targets are original procedural illustrations, not reproductions of existing paintings.

## Quick start

Python 3.10+; CPU is sufficient.

```bash
git clone https://github.com/VictorMineto/Neural_Painter.git
cd Neural_Painter
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
neural-painter --scene alpine_dusk --output runs/alpine
pytest -q
```

Paint a custom photograph, compare methods, or enable optional refinement:

```bash
neural-painter --input photo.jpg --output runs/photo --size 128 --strokes 2400
neural-painter --scene alpine_dusk --size 96 --strokes 1800 --compare
neural-painter --scene alpine_dusk --size 64 --strokes 960 --refine 80
```

Gallery mode exports per-scene target/reconstruction PNGs, GIFs, stroke JSON and metrics, plus a summary. Stroke JSON records the stochastic stage. Refinement is optional and memory-limited.

Reproduce the exact published gallery using Node.js 18+:

```bash
node scripts/build_reference_gallery.mjs alpine_dusk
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


