"""Tests for Guardex Detector-Free New-SKU Finder (Task 2 - Pure Classical CV)."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np

TASK2_ROOT = Path(__file__).resolve().parents[1]
if str(TASK2_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK2_ROOT))

from run_server import create_app  # noqa: E402
from src.config import load_config  # noqa: E402
from src.pipeline import GuardexZeroShotFinder, ReferenceBoxSpec  # noqa: E402
from src.synthetic_photo import _draw_textured_fruit, generate_apples_oranges_photo  # noqa: E402


def test_no_neural_detector_dependencies() -> None:
    """Verify Task 2 modules strictly adhere to classical CV (no YOLO/torch/transformers/onnx)."""
    src_dir = TASK2_ROOT / "src"
    banned = ["ultralytics", "torch", "torchvision", "transformers", "onnxruntime", "groundingdino", "segment_anything"]
    for py_file in src_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8").lower()
        for pkg in banned:
            assert pkg not in text, f"Forbidden neural dependency '{pkg}' referenced in {py_file.name}"


def test_unsupervised_apples_and_oranges(tmp_path: Path) -> None:
    img_path = tmp_path / "apples_oranges.jpg"
    gt = generate_apples_oranges_photo(img_path)
    img = cv2.imread(str(img_path))
    assert img is not None

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(img)

    assert result.total_found == gt["total_items"], f"Expected 10 fruits, found {result.total_found}"
    assert result.class_counts == {"apple": 5, "orange": 5}, f"Unexpected counts: {result.class_counts}"
    assert result.elapsed_ms < 2500.0


def test_one_shot_reference_matching(tmp_path: Path) -> None:
    img_path = tmp_path / "apples_oranges.jpg"
    gt = generate_apples_oranges_photo(img_path)
    img = cv2.imread(str(img_path))
    assert img is not None

    # Provide only 1 reference box for 'Honeycrisp' (apple) and 1 for 'Navel' (orange)
    first_apple = next(i["bbox"] for i in gt["instances"] if i["label"] == "apple")
    first_orange = next(i["bbox"] for i in gt["instances"] if i["label"] == "orange")

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(
        img,
        reference_boxes=[
            ReferenceBoxSpec(label="Honeycrisp", bbox_orig=tuple(first_apple)),
            ReferenceBoxSpec(label="Navel", bbox_orig=tuple(first_orange)),
        ],
        mode_override="one_shot",
    )
    assert result.class_counts == {"Honeycrisp": 5, "Navel": 5}


def test_task2_web_studio(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg = load_config(TASK2_ROOT / "config.json")
    demo_img = tmp_path / "demo.jpg"
    generate_apples_oranges_photo(demo_img)
    cfg.default_image = str(demo_img)
    cfg_path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")

    app = create_app(cfg_path)
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "GUARDEX EDGE" in r_home.text

    r_ana = client.post("/api/analyze", json={"mode": "auto", "expected_classes": 2})
    assert r_ana.status_code == 200
    payload = r_ana.json()
    assert payload["total_found"] == 10
    assert payload["class_counts"] == {"apple": 5, "orange": 5}

    r_demo = client.post("/api/load_preset/demo")
    assert r_demo.status_code == 200
    assert r_demo.json()["total_found"] == 10

    if (TASK2_ROOT / "sample_data" / "real_factory_bottles.jpg").exists():
        r_bot = client.post("/api/load_preset/real_bottles")
        assert r_bot.status_code == 200
        b_payload = r_bot.json()
        assert 20 <= b_payload["class_counts"].get("bottle", 0) <= 32
        assert len(b_payload["preset_references"]) == 1


def test_elongated_bottles_and_uneven_lighting() -> None:
    """Verify elongated items (bottles/cartons) under uneven gradient lighting are not split in half."""
    h, w = 640, 960
    x_ramp = np.linspace(150, 225, w, dtype=np.float32)[None, :, None]
    bg = np.repeat(x_ramp, h, axis=0)
    img = np.clip(np.dstack([bg[:, :, 0] - 10, bg[:, :, 0], bg[:, :, 0] + 5]), 0, 255).astype(np.uint8)

    # 3 tall green bottles + 3 wider brown cartons (no neural detector, strong horizontal illumination gradient)
    for bx in [130, 310, 490]:
        cv2.rectangle(img, (bx, 180), (bx + 64, 420), (45, 145, 60), -1)
    for cx in [640, 750, 860]:
        cv2.rectangle(img, (cx, 230), (cx + 76, 355), (55, 95, 155), -1)

    cfg = load_config(TASK2_ROOT / "config.json")
    cfg.matcher.auto_semantic_hints = False
    cfg.matcher.expected_classes = 2
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(img)

    assert result.total_found == 6, f"Expected 6 intact objects, found {result.total_found}"
    assert sorted(result.class_counts.values()) == [3, 3]


def test_textured_background_and_touching_same_color() -> None:
    """Verify multi-tone speckled wood background and touching identical-color oranges separate cleanly."""
    rng = np.random.default_rng(123)
    h, w = 680, 960
    # Multi-tone striped wooden plank + granite speckle background
    canvas = np.full((h, w, 3), (155, 175, 195), dtype=np.float32)
    planks = 14.0 * np.sin(np.linspace(0, 18, h, dtype=np.float32))[:, None, None]
    grain = rng.normal(0.0, 9.5, size=(h, w, 3)).astype(np.float32)
    canvas = np.clip(canvas + planks + grain, 0, 255).astype(np.uint8)

    # 3 touching oranges + 3 apples on noisy background
    items = [
        ("orange", 180, 240, 55, 55),
        ("orange", 286, 244, 55, 55),  # flush touching identical orange!
        ("orange", 450, 240, 56, 55),
        ("apple", 220, 480, 56, 54),
        ("apple", 420, 480, 56, 54),
        ("apple", 640, 480, 55, 54),
    ]
    for kind, cx, cy, rx, ry in items:
        _draw_textured_fruit(canvas, cx, cy, rx, ry, kind, rng)

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(canvas)
    assert result.total_found == 6, f"Expected 6 items on textured wood, got {result.total_found}"
    assert result.class_counts == {"apple": 3, "orange": 3}


def test_multi_color_same_sku_and_backprojection() -> None:
    """Verify 1-shot mode supports multi-color variants of one SKU (red+green apples) + backprojection."""
    rng = np.random.default_rng(55)
    h, w = 680, 980
    canvas = np.full((h, w, 3), (185, 192, 198), dtype=np.uint8)

    # 2 red apples + 2 green apples + 3 oranges
    for cx, cy in [(170, 200), (350, 200)]:
        _draw_textured_fruit(canvas, cx, cy, 52, 50, "apple", rng)
    for cx, cy in [(560, 200), (760, 200)]:
        # Green apple with smooth shading
        cv2.circle(canvas, (cx, cy), 52, (48, 165, 68), -1)
        cv2.circle(canvas, (cx - 16, cy - 18), 10, (140, 220, 155), -1)
    for cx, cy in [(230, 470), (470, 470), (720, 470)]:
        _draw_textured_fruit(canvas, cx, cy, 54, 54, "orange", rng)

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(
        canvas,
        reference_boxes=[
            ReferenceBoxSpec(label="apple", bbox_orig=(118, 150, 222, 250)),  # red apple ref
            ReferenceBoxSpec(label="apple", bbox_orig=(508, 148, 612, 252)),  # green apple ref
            ReferenceBoxSpec(label="orange", bbox_orig=(176, 416, 284, 524)),
        ],
        mode_override="one_shot",
    )
    assert result.class_counts == {"apple": 4, "orange": 3}, f"Got {result.class_counts}"


def test_colorless_white_cartons_via_edge_template() -> None:
    """Verify colorless white/gray cartons on a matching neutral background are found via 1-shot edge templates."""
    h, w = 640, 960
    img = np.full((h, w, 3), (208, 208, 208), dtype=np.uint8)
    # 4 white/light-gray cartons with crisp edges and packing stripe, almost zero color saturation
    boxes = [(120, 140, 230, 270), (340, 150, 450, 280), (570, 160, 680, 290), (240, 380, 350, 510)]
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (228, 228, 228), -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (120, 120, 120), 2)
        ym = (y1 + y2) // 2
        cv2.rectangle(img, (x1 + 6, ym - 6), (x2 - 6, ym + 6), (175, 175, 175), -1)

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(
        img,
        reference_boxes=[ReferenceBoxSpec(label="WhiteCarton", bbox_orig=boxes[0])],
        mode_override="one_shot",
    )
    assert result.class_counts == {"WhiteCarton": 4}, f"Got {result.class_counts}"


def test_mixed_color_apples_shape_texture_mode() -> None:
    """Verify mixed-color SKUs (red + green apples vs dimpled oranges) separate in shape_texture mode."""
    rng = np.random.default_rng(77)
    h, w = 680, 980
    canvas = np.full((h, w, 3), (186, 194, 202), dtype=np.uint8)

    # 3 smooth red apples + 2 smooth green apples (5 smooth) vs 4 rough dimpled oranges
    for cx, cy in [(160, 200), (350, 200), (540, 200)]:
        _draw_textured_fruit(canvas, cx, cy, 52, 50, "apple", rng)
    for cx, cy in [(730, 200), (230, 470)]:
        cv2.circle(canvas, (cx, cy), 52, (48, 165, 68), -1)
        cv2.circle(canvas, (cx - 16, cy - 18), 10, (140, 220, 155), -1)
    for cx, cy in [(420, 470), (600, 470), (780, 470), (880, 200)]:
        _draw_textured_fruit(canvas, cx, cy, 53, 53, "orange", rng)

    cfg = load_config(TASK2_ROOT / "config.json")
    cfg.matcher.feature_profile = "shape_texture"
    cfg.matcher.expected_classes = 2
    cfg.matcher.auto_semantic_hints = False
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(canvas)

    assert result.total_found == 9, f"Expected 9 fruits, got {result.total_found}"
    assert sorted(result.class_counts.values()) == [4, 5], f"Got {result.class_counts}"


def test_real_stacked_fruit_cluster_splits() -> None:
    """Ensure dense touching/stacked oranges and apples split cleanly in 1-shot mode."""
    stack_path = TASK2_ROOT / "sample_data" / "1280px-Stack_of_oranges_and_apples.jpg"
    if not stack_path.exists():
        return
    img = cv2.imread(str(stack_path))
    assert img is not None

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(
        img,
        reference_boxes=[
            ReferenceBoxSpec(label="orange", bbox_orig=(340, 105, 465, 220)),
            ReferenceBoxSpec(label="apple", bbox_orig=(895, 180, 1045, 320)),
        ],
        mode_override="one_shot",
    )
    assert result.class_counts.get("orange", 0) >= 18, f"Expected >=18 oranges, got {result.class_counts}"
    assert result.class_counts.get("apple", 0) >= 4, f"Expected >=4 apples (cluster split), got {result.class_counts}"


def test_orb_keypoint_textured_label_and_glare_rejection() -> None:
    """Verify classical ORB keypoint support for rotated printed cartons and dull gray glare rejection."""
    h, w = 520, 820
    canvas = np.full((h, w, 3), (235, 232, 224), dtype=np.uint8)

    # Draw 2 patterned vibrant teal-blue boxes (original + 25 deg rotated) with high-corner logo patterns
    def _draw_logo_box(cx: int, cy: int, angle: float) -> tuple[int, int, int, int]:
        patch = np.full((110, 110, 3), (175, 130, 35), dtype=np.uint8)  # vibrant teal-blue BGR
        cv2.rectangle(patch, (14, 14), (96, 96), (245, 245, 245), 3)
        cv2.putText(patch, "GX7", (22, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 240, 120), 3)
        cv2.line(patch, (20, 82), (90, 82), (30, 30, 30), 3)
        for bx in range(22, 88, 9):
            cv2.rectangle(patch, (bx, 20), (bx + 4, 34), (20, 20, 20), -1)
        M = cv2.getRotationMatrix2D((55, 55), angle, 1.0)
        rot = cv2.warpAffine(patch, M, (110, 110), borderValue=(235, 232, 224))
        x0, y0 = cx - 55, cy - 55
        canvas[y0 : y0 + 110, x0 : x0 + 110] = rot
        return (x0, y0, x0 + 110, y0 + 110)

    b1 = _draw_logo_box(160, 260, 0.0)
    _draw_logo_box(410, 260, 22.0)

    # Dull neutral-gray shiny metal rail bar decoy (low CIELAB chroma, similar rough area)
    cv2.rectangle(canvas, (610, 215), (715, 315), (145, 146, 144), -1)
    cv2.rectangle(canvas, (625, 240), (700, 260), (200, 202, 198), -1)

    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(
        canvas,
        reference_boxes=[ReferenceBoxSpec(label="PrintedSKU", bbox_orig=b1)],
        mode_override="one_shot",
    )
    assert result.class_counts.get("PrintedSKU", 0) == 2, f"Expected 2 printed boxes & glare rejected, got {result.class_counts}"


def test_cluttered_border_with_bg_swatch() -> None:
    """Verify bg_boxes_orig swatch handles crowded scenes where borders contain foreground products."""
    h, w = 500, 740
    # Soft off-white tabletop
    canvas = np.full((h, w, 3), (218, 222, 228), dtype=np.uint8)
    # Place products directly overlapping EVERY outer edge/corner of the photo
    items = [(0, 10, 130, 140), (300, 0, 440, 115), (610, 15, 740, 145), (15, 360, 145, 500), (600, 355, 735, 500)]
    for x1, y1, x2, y2 in items:
        cv2.ellipse(canvas, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2 - 4, (y2 - y1) // 2 - 4), 0, 0, 360, (28, 125, 245), -1)

    # Supply one clean interior table swatch so estimator doesn't mistake orange perimeter for background
    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(canvas, bg_boxes_orig=[(300, 220, 440, 320)])
    assert result.total_found >= 4, f"Expected border items found using BG swatch, got {result.total_found}"


def test_grabcut_contour_polish_mode(tmp_path: Path) -> None:
    """Ensure GrabCut refinement executes cleanly without NameError and finds all items."""
    img_path = tmp_path / "grabcut_demo.jpg"
    generate_apples_oranges_photo(img_path)
    img = cv2.imread(str(img_path))
    assert img is not None

    cfg = load_config(TASK2_ROOT / "config.json")
    cfg.search.refine_with_grabcut = True
    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(img)
    assert result.total_found == 10, f"Expected 10 items with GrabCut enabled, got {result.total_found}"
    assert result.class_counts == {"apple": 5, "orange": 5}
