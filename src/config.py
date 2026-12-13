"""Configuration schema for Guardex Detector-Free New-SKU Finder (Task 2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class SearchConfig(BaseModel):
    """Settings for pure classical candidate proposal & touching-item separation."""

    max_image_dim: int = Field(default=960, ge=320, le=2048)
    min_area_ratio: float = Field(default=0.004, gt=0.0002, le=0.2)
    max_area_ratio: float = Field(default=0.35, gt=0.05, le=0.9)
    min_solidity: float = Field(default=0.55, ge=0.2, le=0.98)
    split_touching: bool = True
    min_peak_dist_ratio: float = Field(default=0.045, gt=0.01, le=0.25)
    watershed_peak_rel_thresh: float = Field(default=0.40, ge=0.15, le=0.85)
    refine_with_grabcut: bool = False


class DescriptorConfig(BaseModel):
    """Weights and parameters for classical region descriptors."""

    hue_bins: int = Field(default=12, ge=6, le=36)
    lbp_bins: int = Field(default=10, ge=8, le=16)
    color_weight: float = Field(default=0.58, ge=0.0, le=1.0)
    texture_weight: float = Field(default=0.24, ge=0.0, le=1.0)
    shape_weight: float = Field(default=0.18, ge=0.0, le=1.0)


class MatcherConfig(BaseModel):
    """Settings for 1-shot reference matching and unsupervised discovery."""

    mode: Literal["auto", "one_shot", "unsupervised"] = "auto"
    feature_profile: Literal["balanced", "shape_texture"] = "balanced"
    expected_classes: int | None = Field(default=2, ge=1, le=10)
    one_shot_threshold: float = Field(default=0.58, ge=0.1, le=0.95)
    nms_iou_threshold: float = Field(default=0.45, ge=0.1, le=0.95)
    auto_semantic_hints: bool = True


class FinderConfig(BaseModel):
    """Top-level configuration for Guardex Detector-Free Finder."""

    default_image: str = "sample_data/demo_apples_oranges.jpg"
    search: SearchConfig = Field(default_factory=SearchConfig)
    descriptor: DescriptorConfig = Field(default_factory=DescriptorConfig)
    matcher: MatcherConfig = Field(default_factory=MatcherConfig)


def load_config(path: str | Path | None = None) -> FinderConfig:
    if path is None:
        return FinderConfig()
    cfg_path = Path(path)
    if not cfg_path.exists():
        return FinderConfig()
    return FinderConfig.model_validate(json.loads(cfg_path.read_text(encoding="utf-8")))


def save_config(config: FinderConfig, path: str | Path) -> Path:
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(config.model_dump_json(indent=2), encoding="utf-8")
    return cfg_path
