"""Realistic mixed-product photo generator (5 apples + 5 oranges with touching pairs & shadows)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _draw_textured_fruit(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    rx: int,
    ry: int,
    kind: str,
    rng: np.random.Generator,
) -> None:
    h, w = canvas.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    nx = (xx - cx) / float(max(1, rx))
    ny = (yy - cy) / float(max(1, ry))
    r2 = nx * nx + ny * ny
    inside = r2 <= 1.0

    # Soft cast shadow underneath to simulate natural tabletop photography
    sh_cx, sh_cy = cx + int(rx * 0.16), cy + int(ry * 0.22)
    sh_r2 = ((xx - sh_cx) / float(rx * 1.08)) ** 2 + ((yy - sh_cy) / float(ry * 0.98)) ** 2
    shadow_mask = (sh_r2 <= 1.0) & ~inside
    if np.any(shadow_mask):
        alpha_sh = np.clip((1.0 - sh_r2[shadow_mask]) * 0.42, 0.0, 0.40)
        canvas[shadow_mask] = (canvas[shadow_mask].astype(np.float32) * (1.0 - alpha_sh[:, None])).astype(np.uint8)

    # 3D spherical Lambertian shading + top-left specular highlight
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    lx, ly, lz = -0.45, -0.50, 0.74
    diffuse = np.clip(0.38 + 0.72 * (nx * lx + ny * ly + nz * lz), 0.18, 1.12)

    if kind == "apple":
        # Rich apple crimson with subtle vertical blush striations & glossy specular
        base_b, base_g, base_r = 38.0, 42.0, 198.0
        striation = 12.0 * np.sin(nx * 9.0 + rng.uniform(0, 3.14))
        b = base_b * diffuse + 0.3 * striation
        g = base_g * diffuse + 0.5 * striation
        r = base_r * diffuse + striation
        spec = np.exp(-(((nx + 0.34) ** 2 + (ny + 0.36) ** 2) / 0.025)) * 125.0
        b += spec
        g += spec
        r += spec
    else:
        # Vivid citrus orange with dimpled porous peel micro-texture
        base_b, base_g, base_r = 22.0, 128.0, 238.0
        pores = rng.normal(0.0, 11.5, size=(h, w))
        b = base_b * diffuse + 0.2 * pores
        g = base_g * diffuse + 0.7 * pores
        r = base_r * diffuse + 0.9 * pores
        spec = np.exp(-(((nx + 0.32) ** 2 + (ny + 0.35) ** 2) / 0.09)) * 32.0
        b += spec
        g += spec
        r += spec

    patch = np.stack([b, g, r], axis=-1)
    canvas[inside] = np.clip(patch[inside], 0, 255).astype(np.uint8)

    # Draw small apple stem/calyx dimple
    if kind == "apple":
        cv2.ellipse(canvas, (cx, cy - int(ry * 0.52)), (8, 4), 0, 0, 360, (30, 42, 48), -1)
        cv2.line(canvas, (cx, cy - int(ry * 0.54)), (cx + 5, cy - int(ry * 0.85)), (38, 62, 74), 3, cv2.LINE_AA)
    else:
        cv2.circle(canvas, (cx, cy - int(ry * 0.1)), 3, (35, 90, 125), -1)


def generate_apples_oranges_photo(
    output_path: str | Path,
    width: int = 1024,
    height: int = 720,
    seed: int = 7,
) -> dict:
    """Create a realistic tabletop photo with 5 apples and 5 oranges (including touching pairs)."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Light matte wood/laminate factory table background with subtle grain
    bg = np.full((height, width, 3), (186, 198, 208), dtype=np.float32)
    x_grad = np.linspace(-10, 12, width, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(-8, 10, height, dtype=np.float32)[:, None, None]
    wood_grain = 4.5 * np.sin(np.linspace(0, 28, height, dtype=np.float32))[:, None, None]
    noise = rng.normal(0, 2.5, size=(height, width, 3)).astype(np.float32)
    canvas = np.clip(bg + x_grad + y_grad + wood_grain + noise, 0, 255).astype(np.uint8)

    # 5 apples and 5 oranges, including touching apple+orange and touching apple+apple
    items = [
        ("apple", 190, 210, 56, 54),
        ("apple", 302, 224, 54, 53),   # touching apple #1!
        ("orange", 495, 195, 55, 55),
        ("orange", 612, 210, 56, 55),  # closely adjacent orange
        ("apple", 815, 215, 57, 55),
        ("orange", 220, 475, 55, 54),
        ("apple", 332, 488, 56, 54),   # apple touching orange!
        ("orange", 535, 485, 57, 57),
        ("apple", 715, 465, 55, 53),
        ("orange", 845, 490, 54, 54),
    ]

    gt_boxes = []
    for kind, cx, cy, rx, ry in items:
        _draw_textured_fruit(canvas, cx, cy, rx, ry, kind, rng)
        gt_boxes.append({"label": kind, "bbox": [cx - rx, cy - ry, cx + rx, cy + ry]})

    cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 94])
    gt = {
        "image_path": str(out_path),
        "width": width,
        "height": height,
        "counts": {"apple": 5, "orange": 5},
        "total_items": 10,
        "instances": gt_boxes,
    }
    out_path.with_suffix(".ground_truth.json").write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt
