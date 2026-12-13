"""FastAPI Interactive Studio for Guardex Detector-Free New-SKU Finder (Task 2)."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path
import sys
from typing import Literal

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
import uvicorn

TASK2_ROOT = Path(__file__).resolve().parent
if __package__:
    from .src.config import FinderConfig, load_config
    from .src.pipeline import GuardexZeroShotFinder, ReferenceBoxSpec
    from .src.synthetic_photo import generate_apples_oranges_photo
else:
    if str(TASK2_ROOT) not in sys.path:
        sys.path.insert(0, str(TASK2_ROOT))
    from src.config import FinderConfig, load_config
    from src.pipeline import GuardexZeroShotFinder, ReferenceBoxSpec
    from src.synthetic_photo import generate_apples_oranges_photo


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == TASK2_ROOT.name:
        return (TASK2_ROOT.parent / p).resolve()
    cwd_cand = (Path.cwd() / p).resolve()
    if cwd_cand.exists():
        return cwd_cand
    return (TASK2_ROOT / p).resolve()


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    import io

    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        arr = np.array(im)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _encode_jpg_b64(img_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class ReferenceBoxIn(BaseModel):
    label: str
    # Normalized [0..1] OR pixel coordinates
    x1: float
    y1: float
    x2: float
    y2: float
    normalized: bool = True


class AnalyzeRequest(BaseModel):
    mode: Literal["auto", "one_shot", "unsupervised"] = "auto"
    feature_profile: Literal["balanced", "shape_texture"] = "balanced"
    expected_classes: int | None = Field(default=2, ge=0, le=10)
    one_shot_threshold: float = Field(default=0.58, ge=0.1, le=0.95)
    auto_semantic_hints: bool = True
    refine_with_grabcut: bool = False
    references: list[ReferenceBoxIn] = Field(default_factory=list)
    bg_boxes: list[ReferenceBoxIn] = Field(default_factory=list)


_STUDIO_PRESETS: dict[str, dict] = {
    "demo": {
        "image_rel": "sample_data/demo_apples_oranges.jpg",
        "mode": "auto",
        "expected_classes": 2,
        "references_px": [],
    },
    "real_stack": {
        "image_rel": "sample_data/1280px-Stack_of_oranges_and_apples.jpg",
        "mode": "one_shot",
        "expected_classes": 2,
        "references_px": [
            ("orange", 340, 105, 465, 220),
            ("apple", 895, 180, 1045, 320),
        ],
    },
    "real_bottles": {
        "image_rel": "sample_data/real_factory_bottles.jpg",
        "mode": "one_shot",
        "expected_classes": 1,
        "references_px": [
            ("bottle", 176, 128, 204, 167),
        ],
    },
}


class ZeroShotStudioState:
    """Holds current active image and analysis outputs for Task 2 Web Studio."""

    def __init__(self, config_path: Path) -> None:
        self.config: FinderConfig = load_config(config_path)
        self.current_image_bgr: np.ndarray | None = None
        self.current_image_name: str = "demo_apples_oranges.jpg"
        self.last_annotated_bgr: np.ndarray | None = None
        self.load_default_demo()

    def load_default_demo(self) -> None:
        demo_path = _resolve_path(self.config.default_image)
        if not demo_path.exists():
            generate_apples_oranges_photo(demo_path)
        raw = demo_path.read_bytes()
        self.current_image_bgr = _decode_image_bytes(raw)
        self.current_image_name = demo_path.name

    def load_preset(self, preset_name: str) -> tuple[AnalyzeRequest, list[dict]]:
        spec = _STUDIO_PRESETS.get(preset_name)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Unknown preset '{preset_name}'")
        if preset_name == "demo":
            self.load_default_demo()
        else:
            img_path = (TASK2_ROOT / spec["image_rel"]).resolve()
            if not img_path.exists():
                raise HTTPException(status_code=404, detail=f"Preset image missing: {spec['image_rel']}")
            self.current_image_bgr = _decode_image_bytes(img_path.read_bytes())
            self.current_image_name = img_path.name

        assert self.current_image_bgr is not None
        h, w = self.current_image_bgr.shape[:2]
        refs_in: list[ReferenceBoxIn] = []
        refs_json: list[dict] = []
        for lbl, x1, y1, x2, y2 in spec["references_px"]:
            ref_obj = ReferenceBoxIn(
                label=lbl,
                x1=x1 / max(1.0, float(w)),
                y1=y1 / max(1.0, float(h)),
                x2=x2 / max(1.0, float(w)),
                y2=y2 / max(1.0, float(h)),
                normalized=True,
            )
            refs_in.append(ref_obj)
            refs_json.append(ref_obj.model_dump())

        req = AnalyzeRequest(
            mode=spec["mode"],
            expected_classes=spec["expected_classes"],
            references=refs_in,
        )
        return req, refs_json

    def analyze(self, req: AnalyzeRequest) -> dict:
        if self.current_image_bgr is None:
            raise HTTPException(status_code=400, detail="No image loaded")

        img = self.current_image_bgr
        h, w = img.shape[:2]

        cfg = self.config.model_copy(deep=True)
        cfg.matcher.mode = req.mode
        cfg.matcher.feature_profile = req.feature_profile
        cfg.matcher.expected_classes = None if (req.expected_classes is not None and req.expected_classes <= 0) else req.expected_classes
        cfg.matcher.one_shot_threshold = req.one_shot_threshold
        cfg.matcher.auto_semantic_hints = req.auto_semantic_hints
        cfg.search.refine_with_grabcut = req.refine_with_grabcut

        ref_specs: list[ReferenceBoxSpec] = []
        bg_specs: list[tuple[int, int, int, int]] = []
        for r in req.references + req.bg_boxes:
            if r.normalized:
                bx1 = int(round(min(r.x1, r.x2) * w))
                by1 = int(round(min(r.y1, r.y2) * h))
                bx2 = int(round(max(r.x1, r.x2) * w))
                by2 = int(round(max(r.y1, r.y2) * h))
            else:
                bx1 = int(round(min(r.x1, r.x2)))
                by1 = int(round(min(r.y1, r.y2)))
                bx2 = int(round(max(r.x1, r.x2)))
                by2 = int(round(max(r.y1, r.y2)))
            if r.label.strip().upper() == "BG" or r in req.bg_boxes:
                bg_specs.append((bx1, by1, bx2, by2))
            else:
                ref_specs.append(ReferenceBoxSpec(label=r.label, bbox_orig=(bx1, by1, bx2, by2)))

        finder = GuardexZeroShotFinder(cfg)
        result = finder.find(img, reference_boxes=ref_specs, bg_boxes_orig=bg_specs or None)
        self.last_annotated_bgr = result.annotated_bgr

        return {
            "image_name": self.current_image_name,
            "width": w,
            "height": h,
            "mode_used": result.mode_used,
            "elapsed_ms": result.elapsed_ms,
            "total_found": result.total_found,
            "class_counts": result.class_counts,
            "raw_image": _encode_jpg_b64(img),
            "annotated_image": _encode_jpg_b64(result.annotated_bgr),
            "mask_image": _encode_jpg_b64(result.mask_preview_bgr),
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


def create_app(config_path: Path | None = None) -> FastAPI:
    cfg_p = config_path or (TASK2_ROOT / "config.json")
    state = ZeroShotStudioState(cfg_p)
    app = FastAPI(title="Guardex Detector-Free New-SKU Finder (Task 2)")
    app.state.studio = state

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (TASK2_ROOT / "web" / "index.html").read_text(encoding="utf-8")

    @app.post("/api/load_demo")
    def load_demo():
        state.load_default_demo()
        res = state.analyze(AnalyzeRequest())
        res["preset_references"] = []
        return res

    @app.post("/api/load_preset/{preset_name}")
    def load_preset(preset_name: str):
        req, refs_json = state.load_preset(preset_name)
        res = state.analyze(req)
        res["preset_references"] = refs_json
        return res

    @app.post("/api/upload_image")
    async def upload_image(file: UploadFile = File(...)):
        raw = await file.read()
        try:
            img = _decode_image_bytes(raw)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")
        state.current_image_bgr = img
        state.current_image_name = Path(file.filename or "uploaded.jpg").name
        return state.analyze(AnalyzeRequest())

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        return state.analyze(req)

    @app.get("/api/export.png")
    def export_png():
        if state.last_annotated_bgr is None:
            raise HTTPException(status_code=404, detail="No analyzed image available")
        ok, buf = cv2.imencode(".png", state.last_annotated_bgr)
        if not ok:
            raise HTTPException(status_code=500, detail="PNG encode error")
        return Response(
            content=buf.tobytes(),
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=guardex_classical_result.png"},
        )

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Guardex Detector-Free Finder Web Studio (Task 2)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8002)
    parser.add_argument("--config", default=str(TASK2_ROOT / "config.json"))
    args = parser.parse_args()
    runtime_app = create_app(Path(args.config))
    uvicorn.run(runtime_app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
