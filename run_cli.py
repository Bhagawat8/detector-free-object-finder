"""CLI runner for Guardex Detector-Free New-SKU Finder (Task 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageOps
import numpy as np

TASK2_ROOT = Path(__file__).resolve().parent
if str(TASK2_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK2_ROOT))

from src.config import load_config  # noqa: E402
from src.pipeline import GuardexZeroShotFinder, ReferenceBoxSpec  # noqa: E402
from src.synthetic_photo import generate_apples_oranges_photo  # noqa: E402


def resolve_task_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == TASK2_ROOT.name:
        return (TASK2_ROOT.parent / p).resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.exists():
        return cwd_cand
    return (TASK2_ROOT / p).resolve()


def load_image_exif_safe(path: Path) -> np.ndarray:
    """Load image honoring phone camera EXIF orientation tags cleanly."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        rgb = np.array(im)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _parse_ref_box(spec: str) -> ReferenceBoxSpec:
    if ":" not in spec:
        raise ValueError(f"Expected LABEL:x1,y1,x2,y2 format, got: {spec}")
    label, coords_str = spec.split(":", 1)
    parts = [int(round(float(v))) for v in coords_str.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 coordinates x1,y1,x2,y2, got: {coords_str}")
    x1, y1, x2, y2 = min(parts[0], parts[2]), min(parts[1], parts[3]), max(parts[0], parts[2]), max(parts[1], parts[3])
    return ReferenceBoxSpec(label=label.strip(), bbox_orig=(x1, y1, x2, y2))


def _parse_ref_crop(spec: str) -> tuple[str, np.ndarray]:
    if ":" not in spec:
        raise ValueError(f"Expected LABEL:path format, got: {spec}")
    label, path_str = spec.split(":", 1)
    img = load_image_exif_safe(resolve_task_path(path_str.strip()))
    return label.strip(), img


def main() -> int:
    parser = argparse.ArgumentParser(description="Guardex Detector-Free New-SKU Finder (Task 2 - Pure Classical CV)")
    parser.add_argument("--config", default=str(TASK2_ROOT / "config.json"), help="Path to config.json")
    parser.add_argument("--image", default=None, help="Path to target photo (apples & oranges, bottles, etc.)")
    parser.add_argument("--mode", choices=["auto", "one_shot", "unsupervised"], default=None)
    parser.add_argument("--profile", choices=["balanced", "shape_texture"], default=None, help="Descriptor focus profile")
    parser.add_argument("--classes", type=int, default=None, help="Expected number of classes (0 = auto silhouette)")
    parser.add_argument("--ref", action="append", default=[], help="1-shot reference box: LABEL:x1,y1,x2,y2")
    parser.add_argument("--ref-crop", action="append", default=[], help="1-shot reference patch image: LABEL:path")
    parser.add_argument("--bg", action="append", default=[], help="Optional background swatch box x1,y1,x2,y2 for cluttered scenes")
    parser.add_argument("--grabcut", action="store_true", help="Enable classical GrabCut contour refinement")
    parser.add_argument("--generate-demo", action="store_true", help="Generate demo 5 apples + 5 oranges photo and exit")
    parser.add_argument("--output", default="outputs/labeled_result.jpg", help="Output annotated image path")
    parser.add_argument("--json-out", default="outputs/labeled_result.json", help="Output JSON summary path")
    parser.add_argument("--show", action="store_true", help="Display annotated window")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mode is not None:
        cfg.matcher.mode = args.mode
    if args.profile is not None:
        cfg.matcher.feature_profile = args.profile
    if args.classes is not None:
        cfg.matcher.expected_classes = None if args.classes <= 0 else args.classes
    if args.grabcut:
        cfg.search.refine_with_grabcut = True

    if args.generate_demo:
        demo_path = resolve_task_path("sample_data/demo_apples_oranges.jpg")
        gt = generate_apples_oranges_photo(demo_path)
        print(f"Generated demo image: {gt['image_path']} ({gt['counts']})")
        return 0

    img_raw = args.image or cfg.default_image
    img_path = resolve_task_path(img_raw)
    if not img_path.exists() and img_raw == "sample_data/demo_apples_oranges.jpg":
        print(f"[Guardex] Generating demo apples & oranges photo at {img_path}...")
        generate_apples_oranges_photo(img_path)

    if not img_path.exists():
        print(f"ERROR: Image not found: {img_path}", file=sys.stderr)
        return 1

    image_bgr = load_image_exif_safe(img_path)
    ref_boxes = [_parse_ref_box(s) for s in args.ref]
    ref_crops = [_parse_ref_crop(s) for s in args.ref_crop]
    bg_boxes: list[tuple[int, int, int, int]] = []
    for raw_bg in args.bg:
        parts = [int(round(float(v))) for v in raw_bg.split(",")]
        if len(parts) == 4:
            bg_boxes.append((min(parts[0], parts[2]), min(parts[1], parts[3]), max(parts[0], parts[2]), max(parts[1], parts[3])))

    finder = GuardexZeroShotFinder(cfg)
    result = finder.find(
        image_bgr,
        reference_boxes=ref_boxes,
        reference_crops=ref_crops,
        bg_boxes_orig=bg_boxes or None,
    )

    out_img_path = resolve_task_path(args.output)
    out_img_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img_path), result.annotated_bgr)

    out_json_path = resolve_task_path(args.json_out)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "image": str(img_path),
        "mode_used": result.mode_used,
        "elapsed_ms": result.elapsed_ms,
        "total_found": result.total_found,
        "class_counts": result.class_counts,
        "instances": [
            {
                "id": inst.instance_id,
                "label": inst.label,
                "confidence": inst.confidence,
                "bbox": list(inst.bbox_orig),
                "color_score": inst.color_score,
                "texture_score": inst.texture_score,
                "shape_score": inst.shape_score,
                "lab_ab_med": list(inst.lab_ab_med),
                "circularity": inst.circularity,
                "roughness": inst.roughness,
            }
            for inst in result.instances
        ],
    }
    out_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Mode: {result.mode_used} | Time: {result.elapsed_ms:.1f} ms")
    print(f"Found {result.total_found} items -> Counts: {result.class_counts}")
    for inst in result.instances:
        print(
            f"  #{inst.instance_id:02d} {inst.label:10s} conf={inst.confidence:.2f} "
            f"bbox={inst.bbox_orig} (color={inst.color_score:.2f}, tex={inst.texture_score:.2f}, shape={inst.shape_score:.2f})"
        )
    print(f"Saved annotated image -> {out_img_path}")
    print(f"Saved JSON report     -> {out_json_path}")

    if args.show:
        cv2.imshow("Guardex Classical Finder (Task 2)", result.annotated_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
