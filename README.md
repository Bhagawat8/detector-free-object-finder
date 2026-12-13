# Guardex Edge — Detector-Free New-SKU Finder (Task 2)

Zero-training, 100% classical computer vision object finder built for newly arriving factory products where **no labeled dataset exists and no time is available to train a detector**.

> **Strict Rule Compliance:** Contains **zero** neural object detectors or foundation models (no YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, PyTorch, Transformers, or ONNX). Only OpenCV, NumPy, SciPy, Pillow, and FastAPI are used (enforced automatically in `tests/test_zero_shot_finder.py`).
>
> **Standalone GitHub Ready:** Every source file, web studio UI asset, sample image, output, and test required for Task 2 lives inside this folder.

## How It Works (Classical 3-Step Pipeline)

1. **Search the Image ([src/region_search.py](src/region_search.py)):**
   * Fits a trimmed 2D CIELAB spatial plane plus a `12x12x12` border LAB histogram to normalize uneven shadows and tabletop textures (`5x5` median for color plane; `3x3` median for `Scharr` edge preservation).
   * Closes and fills outer contours **before** morphological opening so thin `2px` box outlines and specular highlights inside fruits or bottles stay intact.
   * Separates touching items using gradient- and `Black-Hat` crease-attenuated distance transforms + watershed with a ridge-valley depth guard.
   * In **1-shot mode** ([src/pipeline.py](src/pipeline.py)), densely stacked touching clusters exceeding `1.95x` reference item area trigger `_split_oversized_with_prototypes` (combining circular-wrapped HSV/LAB color affinity, blur-smoothed crown peaks, seam distance transforms, and multi-scale `L*` shading correlation with watershed), followed by same-class overlap deduplication.
2. **Describe Each Region ([src/descriptors.py](src/descriptors.py)):**
   * **Color:** Glare-filtered saturation-weighted 12-bin HSV Hue histogram + CIELAB `(a*, b*)` opponent coordinates and hue angle.
   * **Texture:** Vectorized 8-neighbor rotation-invariant uniform Local Binary Pattern (10 bins) + high-frequency Laplacian roughness (distinguishes dimpled citrus peel from smoother apple skin or flat cardboard).
   * **Shape & Edge:** 8-bin HOG edge orientation histogram, circularity, convexity solidity, aspect ratio, and normalized area.
3. **Decide What Counts as a Match ([src/matcher.py](src/matcher.py)):**
   * **1-Shot Enrollment Mode:** Operator marks 1 sample box (or uploads/selects multiple color variants for the same SKU, e.g., red + green apples). Uses circular hue + LAB backprojection for chromatic items or multi-scale `cv2.matchTemplate` edge matching for colorless white/gray cartons, then scores all candidates and applies NMS + same-class deduplication.
   * **Unsupervised Discovery Mode:** When no reference box is given, `cv2.kmeans` + Silhouette scoring discovers product groups (`Balanced` or `Shape+Texture` profiles) automatically (`SKU-A`, `SKU-B`, or optional produce hints `apple` / `orange`).

## Repository Contents
```text
task2_zero_shot_finder/
├── config.json                                   # Search, descriptor weights & matcher thresholds
├── objective.txt                                 # Project specification & business constraints
├── requirements.txt                              # Standalone Task 2 classical-only dependencies
├── run_cli.py                                    # Standalone CLI for image labeling + JSON export
├── run_server.py                                 # FastAPI Interactive Web Studio
├── src/
│   ├── __init__.py
│   ├── config.py                                 # Pydantic configuration schema
│   ├── region_search.py                          # Spatial LAB + border histogram + seam watershed
│   ├── descriptors.py                            # HSV/LAB color, rotation-invariant LBP, HOG, shape
│   ├── matcher.py                                # 1-shot multi-variant matcher & K-Means discovery
│   ├── pipeline.py                               # GuardexZeroShotFinder, cluster splitter & renderer
│   └── synthetic_photo.py                        # 5-apple + 5-orange touching-item generator
├── web/index.html                                # Interactive Studio (Use Sample buttons, Matching Focus, Draw 1-Shot, Mask preview)
├── tests/test_zero_shot_finder.py                # Standalone pytest suite (10 tests incl. banned-import guard)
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
Open `http://127.0.0.1:8002` to upload any photo (or load the built-in 5+5 fruit demo), click **Use Sample #1 / #2** (or draw custom 1-shot boxes), choose the **Matching Focus** (`Balanced` vs `Mixed-Color (Texture+Shape)`), switch between **Labeled Result**, **Draw 1-Shot Sample**, and **Segmentation Mask**, and export PNG or JSON reports.

### 3. CLI Usage
```bash
# Unsupervised discovery on built-in 5-apple + 5-orange demo
python run_cli.py --image sample_data/demo_apples_oranges.jpg

# Real stacked market fruit photo (1-shot dense cluster splitting)
python run_cli.py --image sample_data/1280px-Stack_of_oranges_and_apples.jpg --ref "orange:340,105,465,220" --ref "apple:895,180,1045,320" --mode one_shot --output outputs/real_stack_oneshot.jpg --json-out outputs/real_stack_oneshot.json

# Real factory bottle conveyor crop (1-shot)
python run_cli.py --image sample_data/real_factory_bottles.jpg --ref "bottle:176,128,204,167" --mode one_shot --output outputs/real_bottles_oneshot.jpg --json-out outputs/real_bottles_oneshot.json

# Mixed-color unsupervised grouping (texture + shape focus)
python run_cli.py --image your_photo.jpg --feature-profile shape_texture --mode unsupervised
```

## Verification
Run standalone inside `task2_zero_shot_finder/`:
```bash
pytest -v
```
Tests automatically enforce zero banned neural imports, verify `10/10` accuracy on touching apples & oranges in both unsupervised and 1-shot modes, validate textured wood surfaces, multi-color SKUs, colorless white cartons via edge templates, mixed-color `shape_texture` clustering, real dense stacked oranges & apples splitting (`sample_data/1280px-Stack_of_oranges_and_apples.jpg`), and FastAPI web studio endpoints.

## Capturing Your Own Test Photo
1. Place 4–5 items of each product type (e.g., apples & oranges, bottles, or cartons) on a plain or wooden table with at least 2 touching items.
2. Capture a sharp overhead or lightly angled photo (avoid heavy motion blur).
3. Run `python run_cli.py --image your_photo.jpg` or upload it at `http://127.0.0.1:8002` and test 1-shot `Draw Sample` mode.
