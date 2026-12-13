"""Quantitative classical CV benchmark suite for Guardex Detector-Free Finder (Task 2)."""

from __future__ import annotations

from pathlib import Path

import cv2

from src.config import load_config
from src.pipeline import GuardexZeroShotFinder, ReferenceBoxSpec
from src.synthetic_photo import generate_apples_oranges_photo

TASK2_ROOT = Path(__file__).resolve().parent


def run_benchmark() -> list[dict]:
    cfg = load_config(TASK2_ROOT / "config.json")
    finder = GuardexZeroShotFinder(cfg)
    results: list[dict] = []

    # 1. Standard 5+5 produce (Unsupervised)
    demo_p = TASK2_ROOT / "sample_data" / "demo_apples_oranges.jpg"
    gt = generate_apples_oranges_photo(demo_p)
    img_demo = cv2.imread(str(demo_p))
    assert img_demo is not None
    r_unsup = finder.find(img_demo)
    results.append({
        "scenario": "5+5 Fruit (Unsupervised)",
        "found": r_unsup.total_found,
        "expected": gt["total_items"],
        "counts": r_unsup.class_counts,
        "ms": r_unsup.elapsed_ms,
    })

    # 2. 1-Shot on 5+5 Fruit
    first_a = next(i["bbox"] for i in gt["instances"] if i["label"] == "apple")
    first_o = next(i["bbox"] for i in gt["instances"] if i["label"] == "orange")
    r_1shot = finder.find(
        img_demo,
        reference_boxes=[
            ReferenceBoxSpec("apple", tuple(first_a)),
            ReferenceBoxSpec("orange", tuple(first_o)),
        ],
        mode_override="one_shot",
    )
    results.append({
        "scenario": "5+5 Fruit (1-Shot)",
        "found": r_1shot.total_found,
        "expected": gt["total_items"],
        "counts": r_1shot.class_counts,
        "ms": r_1shot.elapsed_ms,
    })

    # 3. Dense Real Fruit Stack
    stack_p = TASK2_ROOT / "sample_data" / "1280px-Stack_of_oranges_and_apples.jpg"
    if stack_p.exists():
        img_stack = cv2.imread(str(stack_p))
        r_stack = finder.find(
            img_stack,
            reference_boxes=[
                ReferenceBoxSpec("orange", (340, 105, 465, 220)),
                ReferenceBoxSpec("apple", (895, 180, 1045, 320)),
            ],
            mode_override="one_shot",
        )
        results.append({
            "scenario": "Real Fruit Stack (1-Shot)",
            "found": r_stack.total_found,
            "expected": ">=25 stacked items",
            "counts": r_stack.class_counts,
            "ms": r_stack.elapsed_ms,
        })

    # 4. Real Factory Bottles Crop
    bot_p = TASK2_ROOT / "sample_data" / "real_factory_bottles.jpg"
    if bot_p.exists():
        img_bot = cv2.imread(str(bot_p))
        r_bot = finder.find(
            img_bot,
            reference_boxes=[ReferenceBoxSpec("bottle", (176, 128, 204, 167))],
            mode_override="one_shot",
        )
        results.append({
            "scenario": "Real Factory Bottles (1-Shot)",
            "found": r_bot.total_found,
            "expected": "20-30 bottles (0 rail glare)",
            "counts": r_bot.class_counts,
            "ms": r_bot.elapsed_ms,
        })

    return results


if __name__ == "__main__":
    print("=== Guardex Task 2 Classical CV Benchmark ===")
    for row in run_benchmark():
        print(f"  {row['scenario']:30s} | found={row['found']:2} | exp={str(row['expected']):26s} | {row['ms']:6.1f} ms | {row['counts']}")
