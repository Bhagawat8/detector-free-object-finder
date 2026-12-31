# EdgeVision — Detector-Free New-SKU Finder

[![CI](https://img.shields.io/github/actions/workflow/status/Bhagawat8/detector-free-object-finder/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/Bhagawat8/detector-free-object-finder/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

Zero-training, 100% classical computer vision object finder built for newly arriving factory products where **no labeled dataset exists and no time is available to train a detector**.

> **Strict Rule Compliance:** Contains **zero** neural object detectors or foundation models (no YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, PyTorch, Transformers, or ONNX). Only OpenCV, NumPy, SciPy, Pillow, and FastAPI are used (enforced automatically in `tests/test_zero_shot_finder.py`).
>
> **Standalone GitHub Ready:** Every source file, web studio UI asset, sample image, CI workflow, visual preview, and test required lives inside this folder.

## Visual Results & Interactive Web Studio

| Live FastAPI Interactive Studio (`http://127.0.0.1:8002` — `419.6 ms` warm CPU) |
|:---:|
| ![EdgeVision Detector-Free Interactive Web Studio](docs/studio_live.png) |

| Unsupervised 5+5 Pairs (`10/10` in `252.8 ms`) | 1-Shot Dense Market Stack (`37` items: `30 orange, 7 apple` in `1.22 s`) |
|:---:|:---:|
| ![Unsupervised 5+5 Fruit Touching Pairs](docs/preview_demo_5x5.jpg) | ![1-Shot Real Dense Market Stack (37 items: 30 orange, 7 apple)](docs/preview_real_stack.jpg) |

| 1-Shot Factory Bottles Crop (`20` clean bottles, `0` lower rail glare) |
|:---:|
| ![1-Shot Real Factory Bottles (20 clean bottles, 0 rail glare)](docs/preview_real_bottles.jpg) |

## Architecture at a Glance

```mermaid
flowchart LR
    Img["Input Photo"] --> Search["2D CIELAB Plane + 3D Border Hist + Seam Watershed"]
    Search --> Desc["HSV/LAB + Rot-Inv LBP + HOG Edge + Shape"]
    Desc --> Mode{"1-Shot Sample?"}
    Mode -->|Yes| Split["Cluster Splitter + Hue/LAB Backproj or Edge Template"]
    Split --> Match["Multi-Variant Match + NMS + Deduplication"]
    Mode -->|No| Unsup["K-Means + Silhouette (Balanced or Texture+Shape)"]
    Match --> Out["Annotated Image + JSON Telemetry"]
    Unsup --> Out
```

## Project Specialties (Why This Solution Stands Out)

| Factory Requirement | Classical CV Solution | Why It Works Without Deep Learning |
|---|---|---|
| **Day-Zero New Products** | Interactive 1-shot reference box/patch OR unsupervised K-Means + Silhouette discovery | Zero training datasets, zero annotation delays, works the second a SKU reaches the dock |
| **Lighting & Wood Grain** | Dual-median spatial filtering (`5x5` LAB plane + `12x12x12` border hist, `3x3` Scharr edges) | Ignores uneven tabletop brightness, shadows, and wooden plank grain without over-blurring contours |
| **Touching & Stacked Clusters** | Black-Hat dark-crease watershed + `0.5x` color saliency + shadow-resilient directional CIELAB chroma matching | Splits dense fruit piles & recalls shadowed maroon back-row apples (`37` items: `30 orange, 7 apple` in `1.22 s`) |
| **Produce, Cartons & Logos** | Rotation-invariant 10-bin LBP + full-image ORB keypoints + multi-scale `matchTemplate` edge fallback | Matches produce peel, colorless white cartons, AND rotated printed labels with zero neural nets |
| **Cluttered Borders & Glare** | CIELAB chroma + shape aspect glare rejection + dark-shadow chroma lift + `--bg` / UI **BG Swatch** | Suppresses dull rail reflections & slim glints (`20` clean bottles, `0` rail glare), handles overflowing borders |
| **Multi-Color Same SKU** | Multiple reference boxes per label + `Shape+Texture` clustering profile in UI & CLI | Groups red and green apples together (`SKU-A`) vs citrus or matches a mixed SKU via texture/shape |

## How It Works (Classical 3-Step Pipeline)

1. **Search the Image ([src/region_search.py](src/region_search.py)):**
   * Fits a trimmed 2D CIELAB spatial plane plus a `12x12x12` border histogram (or user-drawn `BG Swatch` / `--bg` sample for overflowing scenes), adding chroma-gated dark-shadow lifting without boosting gray shadows.
   * Closes and fills outer contours **before** morphological opening so thin `2px` box outlines and specular highlights inside fruits or bottles stay intact.
   * Separates touching items using gradient- and `Black-Hat` crease-attenuated distance transforms + watershed with a ridge-valley depth guard.
   * In **1-shot mode** ([src/pipeline.py](src/pipeline.py)), densely stacked touching clusters exceeding `1.95x` reference area trigger `_split_oversized_with_prototypes` (fast `0.5x` pyramid `L*` correlation, circular-wrapped HSV/LAB color affinity, blur-smoothed crown peaks, and seam distance watershed), followed by same-class overlap deduplication.
2. **Describe Each Region ([src/descriptors.py](src/descriptors.py)):**
   * **Color:** Glare-filtered saturation-weighted 12-bin HSV Hue histogram + CIELAB `(a*, b*)` opponent coordinates and hue angle.
   * **Texture & Pattern Keypoints:** Vectorized 8-neighbor rotation-invariant uniform Local Binary Pattern (10 bins), high-frequency Laplacian roughness, and fast full-image `ORB` keypoints for printed/rotated packages.
   * **Shape & Edge:** 8-bin HOG edge orientation histogram, circularity, convexity solidity, aspect ratio, and normalized area.
3. **Decide What Counts as a Match ([src/matcher.py](src/matcher.py)):**
   * **1-Shot Enrollment Mode:** Operator marks 1 sample box (or multiple color variants per SKU, plus optional `BG` swatches). Uses circular Hue + LAB backprojection for chromatic items or multi-scale `cv2.matchTemplate` edge matching for colorless white/gray cartons, applies CIELAB chroma glare gating, physical area consistency checks, `ORB` Hamming ratio matching, and NMS + same-class deduplication.
   * **Unsupervised Discovery Mode:** When no reference box is given, `cv2.kmeans` + Silhouette scoring discovers product groups (`Balanced` or `Shape+Texture` profiles) automatically (`SKU-A`, `SKU-B`, or optional produce hints `apple` / `orange`).

## Repository Contents
```text
detector-free-object-finder/
├── .github/workflows/ci.yml                      # GitHub Actions CI: pip install, ruff check, pytest -v
├── config.json                                   # Search, descriptor weights & matcher thresholds
├── objective.txt                                 # Project specification & business constraints
├── requirements.txt                              # Standalone classical-only dependencies
├── run_cli.py                                    # Standalone CLI for image labeling + JSON export
├── benchmark.py                                  # Quantitative latency & scenario accuracy benchmark
├── run_server.py                                 # FastAPI Interactive Web Studio
├── docs/                                         # Studio UI screenshot & annotated output previews
├── src/
│   ├── __init__.py
│   ├── config.py                                 # Pydantic configuration schema
│   ├── region_search.py                          # Spatial LAB + border histogram + seam watershed
│   ├── descriptors.py                            # HSV/LAB color, rotation-invariant LBP, HOG, shape
│   ├── matcher.py                                # 1-shot multi-variant matcher & K-Means discovery
│   ├── pipeline.py                               # ZeroShotFinder, cluster splitter & renderer
│   └── synthetic_photo.py                        # 5-apple + 5-orange touching-item generator
├── web/index.html                                # Interactive Studio (Use Sample, BG Swatch, Matching Focus, Draw 1-Shot, Mask preview)
├── tests/test_zero_shot_finder.py                # Standalone pytest suite (13 tests incl. banned-import guard)
├── sample_data/
│   ├── 1280px-Stack_of_oranges_and_apples.jpg    # Real dense stacked market apples & oranges photo
│   ├── real_factory_bottles.jpg                  # Real stationary factory green-bottle conveyor crop
│   ├── demo_apples_oranges.jpg                   # Synthetic 5-apple + 5-orange touching-pair test image
│   └── demo_apples_oranges.ground_truth.json     # Ground truth coordinates & counts
├── outputs/                                      # Annotated result images & JSON reports
├── ACTION_PLAN.md                                # Implementation action plan
├── EXPLANATION.md                                # Plain-English 3-stage explanation
├── Dockerfile                                    # Lightweight CPU container build
└── .gitignore
```

## Quick Start

### 1. Environment Setup (Python 3.11+)
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
*(Or inside the multi-task parent folder, use `..\.venv\Scripts\python.exe` directly.)*

### 2. Launch the Interactive Web Studio
```bash
python run_server.py --host 127.0.0.1 --port 8002
```
Open `http://127.0.0.1:8002` to test 1-click presets (**5+5 Demo**, **Real Fruit Stack**, **Factory Bottles** via `POST /api/load_preset/{name}`), upload any photo, click **Use Sample #1 / #2** (or draw custom 1-shot boxes), choose the **Matching Focus** (`Balanced` vs `Mixed-Color (Texture+Shape)`), switch between **Labeled Result**, **Draw 1-Shot Sample**, and **Segmentation Mask**, and export PNG or JSON reports.

### 3. CLI Usage
```bash
# Unsupervised discovery on built-in 5-apple + 5-orange demo
python run_cli.py --image sample_data/demo_apples_oranges.jpg

# Real stacked market fruit photo (1-shot dense cluster splitting)
python run_cli.py --image sample_data/1280px-Stack_of_oranges_and_apples.jpg --ref "orange:340,105,465,220" --ref "apple:895,180,1045,320" --mode one_shot --output outputs/real_stack_oneshot.jpg --json-out outputs/real_stack_oneshot.json

# Real factory bottle conveyor crop (1-shot)
python run_cli.py --image sample_data/real_factory_bottles.jpg --ref "bottle:176,128,204,167" --mode one_shot --output outputs/real_bottles_oneshot.jpg --json-out outputs/real_bottles_oneshot.json

# Cluttered scene where products cover the border: specify an interior background swatch
python run_cli.py --image your_crowded_photo.jpg --bg 300,220,440,320

# Mixed-color unsupervised grouping (texture + shape focus)
python run_cli.py --image your_photo.jpg --feature-profile shape_texture --mode unsupervised
```

## Verification
Run standalone inside `detector-free-object-finder/`:
```bash
pytest -v
python benchmark.py
```
Tests enforce zero banned neural imports and verify **13 / 13** scenarios (standalone `pytest -v`): `10/10` touching apples & oranges (unsupervised `252.8 ms` & 1-shot `329.5 ms`; `419.6 ms` warm studio UI), `GrabCut Contour Polish`, textured wood planks, multi-color SKUs, colorless white cartons via edge templates, mixed-color `shape_texture` clustering, real dense fruit stacks (`sample_data/1280px-Stack_of_oranges_and_apples.jpg` — `37` items: `30 orange, 7 apple` in `1215.5 ms`), real factory bottles (`20` clean bottles, `0` rail glare in `356.6 ms`), rotated patterned labels via ORB keypoints + dull glare rejection, overflowing borders with a `BG` swatch, and FastAPI web studio + preset endpoints.

CI runs automatically via [.github/workflows/ci.yml](.github/workflows/ci.yml) (`ruff check .` + `pytest -v`).

## Capturing Your Own Test Photo
1. Place 4–5 items of each product type (e.g., apples & oranges, bottles, or cartons) on a plain or wooden table with at least 2 touching items.
2. Capture a sharp overhead or lightly angled photo (avoid heavy motion blur).
3. Run `python run_cli.py --image your_photo.jpg` or upload it at `http://127.0.0.1:8002` and test 1-shot `Draw Sample` mode.
