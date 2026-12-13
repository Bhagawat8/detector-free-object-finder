"""Pure classical CV region descriptors: CIELAB/HSV color, LBP texture, HOG edge orientation, and shape."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DescriptorConfig
from .region_search import CandidateRegion

try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


def _build_riu2_lbp_lut() -> np.ndarray:
    """Precompute 256->10 lookup table for 8-neighbor rotation-invariant uniform LBP."""
    lut = np.empty(256, dtype=np.uint8)
    for val in range(256):
        bits = [(val >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[val] = sum(bits) if transitions <= 2 else 9
    return lut


_RIU2_LUT = _build_riu2_lbp_lut()


def _compute_lbp_map(gray: np.ndarray) -> np.ndarray:
    """Compute vectorized 8-neighbor rotation-invariant uniform LBP codes."""
    g = gray.astype(np.int16)
    h, w = g.shape
    padded = np.pad(g, 1, mode="edge")
    center = padded[1 : h + 1, 1 : w + 1]

    offsets = [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
    ]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit_idx, (dy, dx) in enumerate(offsets):
        nb = padded[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
        code |= ((nb >= center + 2).astype(np.uint8) << bit_idx)
    return _RIU2_LUT[code]


@dataclass
class RegionDescriptor:
    """Compact classical feature representation of a candidate image region."""

    color_vec: np.ndarray
    texture_vec: np.ndarray
    shape_vec: np.ndarray
    edge_vec: np.ndarray
    hue_hist: np.ndarray
    lab_ab_med: tuple[float, float]
    lab_angle_deg: float
    mean_sat: float
    roughness: float
    circularity: float
    orb_descs: np.ndarray | None = None


_SHARED_ORB = cv2.ORB_create(nfeatures=500, fastThreshold=16)
_PATCH_ORB = cv2.ORB_create(nfeatures=96, fastThreshold=16)


def extract_orb_patch(gray_crop: np.ndarray, mask_crop: np.ndarray | None = None) -> np.ndarray | None:
    """Extract classical ORB descriptors inside a cropped object patch (rotation-invariant local features)."""
    if gray_crop.size == 0 or min(gray_crop.shape[:2]) < 18:
        return None
    _kps, descs = _PATCH_ORB.detectAndCompute(gray_crop, mask_crop)
    if descs is None or len(descs) < 4:
        return None
    return descs


def compute_region_descriptor(
    work_bgr: np.ndarray,
    mask_work: np.ndarray,
    circularity: float,
    solidity: float,
    aspect_ratio: float,
    area_ratio: float,
    config: DescriptorConfig,
    precomputed_hsv: np.ndarray | None = None,
    precomputed_lab: np.ndarray | None = None,
    precomputed_lbp: np.ndarray | None = None,
    precomputed_lap: np.ndarray | None = None,
    precomputed_grad: tuple[np.ndarray, np.ndarray] | None = None,
) -> RegionDescriptor:
    """Extract normalized classical color, texture, edge orientation, and shape descriptors."""
    hsv = precomputed_hsv if precomputed_hsv is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    lab = precomputed_lab if precomputed_lab is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)

    if precomputed_lbp is None or precomputed_lap is None or precomputed_grad is None:
        gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
        lbp_map = _compute_lbp_map(gray) if precomputed_lbp is None else precomputed_lbp
        lap_map = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)) if precomputed_lap is None else precomputed_lap
        if precomputed_grad is None:
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag, grad_ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
            grad_ang = np.mod(grad_ang, 180.0)
        else:
            grad_mag, grad_ang = precomputed_grad
    else:
        lbp_map = precomputed_lbp
        lap_map = precomputed_lap
        grad_mag, grad_ang = precomputed_grad

    fg = mask_work > 0
    if not np.any(fg):
        fg = np.ones(work_bgr.shape[:2], dtype=bool)

    valid_color = fg & ~((hsv[:, :, 2] > 240) & (hsv[:, :, 1] < 38)) & (hsv[:, :, 2] > 24)
    if np.count_nonzero(valid_color) < max(16, int(0.15 * np.count_nonzero(fg))):
        valid_color = fg

    h_vals = hsv[:, :, 0][valid_color]
    s_vals = hsv[:, :, 1][valid_color].astype(np.float32) / 255.0
    hue_hist, _ = np.histogram(
        h_vals,
        bins=config.hue_bins,
        range=(0, 180),
        weights=np.maximum(0.12, s_vals),
    )
    hue_hist = hue_hist.astype(np.float32)
    hue_sum = float(hue_hist.sum())
    if hue_sum > 0:
        hue_hist /= hue_sum

    a_vals = lab[:, :, 1][valid_color].astype(np.float32) - 128.0
    b_vals = lab[:, :, 2][valid_color].astype(np.float32) - 128.0
    med_a = float(np.median(a_vals))
    med_b = float(np.median(b_vals))
    aq25, aq75 = np.percentile(a_vals, (25, 75))
    bq25, bq75 = np.percentile(b_vals, (25, 75))
    iqr_a = float(aq75 - aq25)
    iqr_b = float(bq75 - bq25)
    lab_angle = float(np.degrees(np.arctan2(med_b, med_a)))
    chroma_mag = float(np.hypot(med_a, med_b)) / 90.0
    mean_sat = float(np.mean(s_vals))

    lab_summary = np.array(
        [
            med_a / 64.0,
            med_b / 64.0,
            np.cos(np.radians(lab_angle)) * min(1.0, chroma_mag),
            np.sin(np.radians(lab_angle)) * min(1.0, chroma_mag),
            mean_sat,
            iqr_a / 40.0,
            iqr_b / 40.0,
        ],
        dtype=np.float32,
    )
    color_vec = np.concatenate([hue_hist * 1.4, lab_summary])

    eroded = cv2.erode(mask_work, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
    tex_mask = eroded if np.count_nonzero(eroded) >= 24 else fg

    lbp_vals = lbp_map[tex_mask]
    lbp_hist, _ = np.histogram(lbp_vals, bins=config.lbp_bins, range=(0, 10))
    lbp_hist = lbp_hist.astype(np.float32)
    if float(lbp_hist.sum()) > 0:
        lbp_hist /= float(lbp_hist.sum())

    lap_vals = lap_map[tex_mask]
    roughness = float(np.percentile(lap_vals, 85)) / 40.0
    rough_mean = float(np.mean(lap_vals)) / 30.0
    texture_vec = np.concatenate([lbp_hist * 1.2, np.array([roughness, rough_mean], dtype=np.float32)])

    # Classical 8-bin HOG-style orientation histogram around dilated region contour
    dil = cv2.dilate(mask_work, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    edge_hist, _ = np.histogram(
        grad_ang[dil],
        bins=8,
        range=(0.0, 180.0),
        weights=grad_mag[dil],
    )
    edge_vec = edge_hist.astype(np.float32)
    if float(edge_vec.sum()) > 0:
        edge_vec /= float(edge_vec.sum())

    shape_vec = np.array(
        [
            float(circularity),
            float(solidity),
            float(aspect_ratio),
            min(1.0, float(area_ratio) * 10.0),
        ],
        dtype=np.float32,
    )

    return RegionDescriptor(
        color_vec=color_vec,
        texture_vec=texture_vec,
        shape_vec=shape_vec,
        edge_vec=edge_vec,
        hue_hist=hue_hist,
        lab_ab_med=(med_a, med_b),
        lab_angle_deg=lab_angle,
        mean_sat=mean_sat,
        roughness=roughness,
        circularity=float(circularity),
        orb_descs=None,
    )


def describe_candidates(
    work_bgr: np.ndarray,
    candidates: list[CandidateRegion],
    config: DescriptorConfig,
    compute_orb: bool = True,
    precomputed_hsv: np.ndarray | None = None,
    precomputed_lab: np.ndarray | None = None,
    precomputed_gray: np.ndarray | None = None,
) -> list[RegionDescriptor]:
    """Batch-extract classical descriptors across all candidate regions reusing image transforms."""
    if not candidates:
        return []
    wh, ww = work_bgr.shape[:2]
    total_px = float(wh * ww)
    crop_area_sum = sum((min(ww, c.bbox_work[2] + 6) - max(0, c.bbox_work[0] - 6)) * (min(wh, c.bbox_work[3] + 6) - max(0, c.bbox_work[1] - 6)) for c in candidates)
    dense_scene = crop_area_sum >= 0.55 * total_px

    hsv = precomputed_hsv if precomputed_hsv is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    lab = precomputed_lab if precomputed_lab is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
    gray = precomputed_gray if precomputed_gray is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)

    if dense_scene:
        lbp = _compute_lbp_map(gray)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag, grad_ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        grad_ang = np.mod(grad_ang, 180.0)
    else:
        lbp = lap = grad_mag = grad_ang = None

    # Run ORB only when 1-shot prototypes contain keypoints (zero cost in unsupervised/plain-SKU runs)
    if compute_orb:
        img_kps, img_descs = _SHARED_ORB.detectAndCompute(gray, None)
        if img_kps and img_descs is not None and len(img_kps) > 0:
            kp_pts = np.array([kp.pt for kp in img_kps], dtype=np.float32)
        else:
            kp_pts = None
            img_descs = None
    else:
        kp_pts = None
        img_descs = None

    out: list[RegionDescriptor] = []
    for cand in candidates:
        bx1, by1, bx2, by2 = cand.bbox_work
        pad = 6
        cx0, cy0 = max(0, bx1 - pad), max(0, by1 - pad)
        cx1, cy1 = min(ww, bx2 + pad), min(wh, by2 + pad)

        desc = compute_region_descriptor(
            work_bgr=work_bgr[cy0:cy1, cx0:cx1],
            mask_work=cand.mask_work[cy0:cy1, cx0:cx1],
            circularity=cand.circularity,
            solidity=cand.solidity,
            aspect_ratio=cand.aspect_ratio,
            area_ratio=float(cand.area_px_work) / max(1.0, total_px),
            config=config,
            precomputed_hsv=hsv[cy0:cy1, cx0:cx1],
            precomputed_lab=lab[cy0:cy1, cx0:cx1],
            precomputed_lbp=lbp[cy0:cy1, cx0:cx1] if lbp is not None else None,
            precomputed_lap=lap[cy0:cy1, cx0:cx1] if lap is not None else None,
            precomputed_grad=(grad_mag[cy0:cy1, cx0:cx1], grad_ang[cy0:cy1, cx0:cx1]) if grad_mag is not None and grad_ang is not None else None,
        )
        if kp_pts is not None and img_descs is not None:
            in_box = (
                (kp_pts[:, 0] >= bx1 - 2)
                & (kp_pts[:, 0] <= bx2 + 2)
                & (kp_pts[:, 1] >= by1 - 2)
                & (kp_pts[:, 1] <= by2 + 2)
            )
            if int(np.count_nonzero(in_box)) >= 4:
                desc.orb_descs = img_descs[in_box]
        out.append(desc)
    return out
