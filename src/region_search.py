"""Pure classical candidate region search and color/crease-seam watershed splitting."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import SearchConfig

try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


@dataclass
class CandidateRegion:
    """Segmented foreground object candidate in working and original image coordinates."""

    region_id: int
    bbox_orig: tuple[int, int, int, int]  # x1, y1, x2, y2 in original image
    bbox_work: tuple[int, int, int, int]  # x1, y1, x2, y2 in resized working image
    mask_work: np.ndarray  # uint8 binary mask (255 inside region) aligned to working image
    contour_orig: np.ndarray  # Nx1x2 contour points in original image
    area_px_work: int
    circularity: float
    solidity: float
    aspect_ratio: float


def _estimate_background_lab_plane(
    lab: np.ndarray,
    bg_boxes_work: list[tuple[int, int, int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit trimmed 2D CIELAB lighting plane AND multi-tone 3D border/swatch histogram for cluttered backgrounds."""
    h, w = lab.shape[:2]
    border_mask = np.zeros((h, w), dtype=bool)
    if bg_boxes_work:
        for bx1, by1, bx2, by2 in bg_boxes_work:
            x0, y0 = max(0, min(w - 1, bx1)), max(0, min(h - 1, by1))
            x1, y1 = max(x0 + 1, min(w, bx2)), max(y0 + 1, min(h, by2))
            border_mask[y0:y1, x0:x1] = True

    if int(np.count_nonzero(border_mask)) < 40:
        border_mask.fill(False)
        bw = max(6, int(round(0.05 * min(h, w))))
        border_mask[:bw, :] = True
        border_mask[-bw:, :] = True
        border_mask[:, :bw] = True
        border_mask[:, -bw:] = True

    by, bx = np.nonzero(border_mask)
    nx = (bx.astype(np.float32) / max(1.0, w - 1.0)) * 2.0 - 1.0
    ny = (by.astype(np.float32) / max(1.0, h - 1.0)) * 2.0 - 1.0
    border_vals = lab[by, bx].astype(np.float32)

    med = np.median(border_vals, axis=0)
    mad = np.median(np.abs(border_vals - med), axis=0) + 2.5
    inlier = np.all(np.abs(border_vals - med) <= 3.0 * mad[None, :], axis=1)
    if np.count_nonzero(inlier) < 30:
        inlier = np.ones(len(bx), dtype=bool)

    A = np.column_stack([np.ones(np.count_nonzero(inlier), dtype=np.float32), nx[inlier], ny[inlier]])
    gx = (np.linspace(-1.0, 1.0, w, dtype=np.float32))[None, :]
    gy = (np.linspace(-1.0, 1.0, h, dtype=np.float32))[:, None]

    Y = border_vals[inlier]
    ata = (A.T @ A).astype(np.float64) + np.eye(3, dtype=np.float64) * 1e-4
    aty = (A.T @ Y).astype(np.float64)
    coefs = np.linalg.solve(ata, aty).astype(np.float32)  # shape (3, 3)

    bg_plane = (
        coefs[0][None, None, :]
        + coefs[1][None, None, :] * gx[:, :, None]
        + coefs[2][None, None, :] * gy[:, :, None]
    )
    res = Y - (A @ coefs)
    res_mad = np.median(np.abs(res), axis=0) + 2.5
    bg_chroma_med = float(np.median(np.hypot(border_vals[inlier, 1] - 128.0, border_vals[inlier, 2] - 128.0)))

    # Build 12x12x12 quantized LAB background likelihood table (handles multi-tone wood/speckled tables)
    bins = 12
    q_b = np.clip((border_vals / 256.0 * bins).astype(np.int32), 0, bins - 1)
    flat_idx = (q_b[:, 0] * bins + q_b[:, 1]) * bins + q_b[:, 2]
    hist_3d = np.bincount(flat_idx, minlength=bins * bins * bins).astype(np.float32).reshape(bins, bins, bins)
    hist_3d = gaussian_filter(hist_3d, sigma=0.75)
    hist_3d /= max(1e-6, float(hist_3d.max()))

    q_img = np.clip((lab / 256.0 * bins).astype(np.int32), 0, bins - 1)
    bg_prob = hist_3d[q_img[:, :, 0], q_img[:, :, 1], q_img[:, :, 2]]

    return bg_plane, res_mad, bg_prob, bg_chroma_med


def _build_foreground_mask(
    bgr: np.ndarray,
    config: SearchConfig,
    bg_boxes_work: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Segment products from uniform, shadowed, or cluttered backgrounds using LAB plane, histogram, and edges."""
    h, w = bgr.shape[:2]
    # Run smooth color/LAB/histogram saliency at 0.5x on large images (~4x faster) while keeping crisp full-res Scharr edges
    if max(h, w) > 540:
        sh, sw = max(64, h // 2), max(64, w // 2)
        color_src = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_boxes_sal = (
            [(x1 // 2, y1 // 2, max(x1 // 2 + 1, x2 // 2), max(y1 // 2 + 1, y2 // 2)) for x1, y1, x2, y2 in bg_boxes_work]
            if bg_boxes_work
            else None
        )
        blur = cv2.GaussianBlur(cv2.medianBlur(color_src, 3), (3, 3), 0)
        grad_small_k = 3
    else:
        sh, sw = h, w
        color_src = bgr
        bg_boxes_sal = bg_boxes_work
        blur = cv2.GaussianBlur(cv2.medianBlur(color_src, 5), (5, 5), 0)
        grad_small_k = 3

    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(np.float32)

    bg_plane, bg_mad, bg_prob, bg_chroma_med = _estimate_background_lab_plane(lab, bg_boxes_work=bg_boxes_sal)
    dL = np.abs(lab[:, :, 0] - bg_plane[:, :, 0]) / min(24.0, max(8.0, float(bg_mad[0]) * 1.45))
    da = np.abs(lab[:, :, 1] - bg_plane[:, :, 1]) / min(16.0, max(4.5, float(bg_mad[1]) * 1.35))
    db = np.abs(lab[:, :, 2] - bg_plane[:, :, 2]) / min(16.0, max(4.5, float(bg_mad[2]) * 1.35))

    gray = cv2.cvtColor(cv2.GaussianBlur(cv2.medianBlur(bgr, grad_small_k), (3, 3), 0), cv2.COLOR_BGR2GRAY)
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad = cv2.magnitude(gx, gy)
    grad_ref = max(1.0, float(np.percentile(grad[::2, ::2], 98)))
    grad_u8 = np.clip((grad / grad_ref) * 255.0, 0, 255).astype(np.uint8)
    grad_u8_s = cv2.resize(grad_u8, (sw, sh), interpolation=cv2.INTER_AREA) if (sh, sw) != (h, w) else grad_u8

    chroma_dist = np.sqrt(da * da + db * db)
    obj_chroma_mag = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    chroma_lift = np.where(
        (chroma_dist >= 1.5) | (obj_chroma_mag >= max(14.0, bg_chroma_med + 6.0)),
        np.maximum(0.0, (obj_chroma_mag - bg_chroma_med) / 14.0),
        0.0,
    )
    is_dark_shadow = (
        (lab[:, :, 0] < bg_plane[:, :, 0] - 12.0)
        & (chroma_dist < 2.2)
        & (hsv[:, :, 1] < 65.0)
        & (grad_u8_s < 75)
    )
    hist_novelty = (1.0 - bg_prob) * 2.5
    saliency_s = 0.72 * chroma_dist + 0.35 * dL + 0.48 * hist_novelty + 0.28 * chroma_lift
    saliency_s[is_dark_shadow] *= 0.28

    sal_ref = max(1.0, float(np.percentile(saliency_s, 99)))
    sal_u8_s = np.clip((saliency_s / sal_ref) * 255.0, 0, 255).astype(np.uint8)
    otsu_val, mask_sal_s = cv2.threshold(sal_u8_s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < 22:
        mask_sal_s = (saliency_s > 2.4).astype(np.uint8) * 255

    if (sh, sw) != (h, w):
        mask_sal = cv2.resize(mask_sal_s, (w, h), interpolation=cv2.INTER_NEAREST)
        saliency = cv2.resize(saliency_s, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        mask_sal = mask_sal_s
        saliency = saliency_s

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_sal = cv2.morphologyEx(mask_sal, cv2.MORPH_OPEN, k_open)

    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    _, edge_bin = cv2.threshold(grad_u8, 55, 255, cv2.THRESH_BINARY)
    edge_closed = cv2.morphologyEx(edge_bin, cv2.MORPH_CLOSE, k_close)

    # Close & fill outer contours BEFORE final opening so thin 2px product outlines stay intact
    fg = cv2.bitwise_or(mask_sal, cv2.bitwise_and(edge_closed, (saliency > 1.35).astype(np.uint8) * 255))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)

    filled = np.zeros_like(fg)
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_blob = max(40, int(0.25 * config.min_area_ratio * h * w))
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_blob:
            cv2.drawContours(filled, [cnt], -1, 255, -1)

    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k_open)

    if config.refine_with_grabcut and np.count_nonzero(filled) > 0:
        gc_mask = np.where(filled > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        sure_fg = cv2.erode(filled, k_close)
        sure_bg = cv2.dilate(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) == 0
        gc_mask[sure_fg > 0] = cv2.GC_FGD
        gc_mask[sure_bg] = cv2.GC_BGD
        bg_model = np.zeros((1, 65), np.float64)
        fg_model = np.zeros((1, 65), np.float64)
        if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
            cv2.grabCut(bgr, gc_mask, None, bg_model, fg_model, 1, cv2.GC_INIT_WITH_MASK)
            filled = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

    return filled


def _split_component_watershed(
    comp_mask: np.ndarray,
    comp_bgr: np.ndarray,
    min_peak_dist_px: int,
    min_sub_area: int,
    peak_rel_thresh: float,
) -> list[np.ndarray]:
    """Separate touching items via color+dark-crease seam-attenuated distance transform + watershed."""
    h_full, w_full = comp_mask.shape
    max_side = max(h_full, w_full)
    min_side = min(h_full, w_full)
    aspect_full = float(max_side) / float(max(1, min_side))
    # Only downscale massive 2D clusters; preserve full resolution along slim horizontal/vertical strips (e.g. bottles)
    if max_side > 320 and (min_side > 220 or aspect_full <= 2.2):
        ws = 300.0 / float(max_side)
        w, h = max(24, int(round(w_full * ws))), max(24, int(round(h_full * ws)))
        mask_s = cv2.resize(comp_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        bgr_s = cv2.resize(comp_bgr, (w, h), interpolation=cv2.INTER_AREA)
        peak_dist_s = max(6, int(round(min_peak_dist_px * ws)))
    else:
        ws = 1.0
        w, h = w_full, h_full
        mask_s = comp_mask
        bgr_s = comp_bgr
        peak_dist_s = min_peak_dist_px

    dist = cv2.distanceTransform(mask_s, cv2.DIST_L2, 5)
    max_d = float(dist.max())
    if max_d < 6.0 * ws:
        return [comp_mask]

    lab_u8 = cv2.cvtColor(cv2.GaussianBlur(bgr_s, (5, 5), 0), cv2.COLOR_BGR2LAB)
    lab = lab_u8.astype(np.float32)
    grad_sq = np.zeros((h, w), dtype=np.float32)
    for ch_idx, w_ch in [(0, 0.7), (1, 1.4), (2, 1.4)]:
        gx = cv2.Sobel(lab[:, :, ch_idx], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[:, :, ch_idx], cv2.CV_32F, 0, 1, ksize=3)
        grad_sq += w_ch * (gx * gx + gy * gy)
    color_grad = np.sqrt(grad_sq)

    # Black-hat catches narrow dark crevices between touching identical-color objects (e.g. 2 oranges)
    bh = cv2.morphologyEx(lab_u8[:, :, 0], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    seam_cue = color_grad + bh.astype(np.float32) * 2.4

    eroded = cv2.erode(mask_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if np.any(eroded > 0):
        internal_seam = seam_cue * (eroded > 0).astype(np.float32)
        g_ref = float(np.percentile(internal_seam[eroded > 0], 96))
        if g_ref > 15.0:
            norm_seam = np.clip(internal_seam / g_ref, 0.0, 1.0)
            dist_seamed = dist * (1.0 - 0.72 * norm_seam)
        else:
            dist_seamed = dist
    else:
        dist_seamed = dist

    dist_smooth = cv2.GaussianBlur(dist_seamed, (5, 5), 1.2)
    fp_size = max(7, peak_dist_s | 1)
    peak_floor = max(3.0 * ws, min(peak_rel_thresh * float(dist_smooth.max()), 0.68 * float(peak_dist_s)))
    dilated_dist = cv2.dilate(dist_smooth, np.ones((fp_size, fp_size), np.uint8))
    local_max = (dist_smooth == dilated_dist) & (dist_smooth >= peak_floor)

    num_p, _lbl, _st, centroids = cv2.connectedComponentsWithStats(local_max.astype(np.uint8))
    raw_peaks = [centroids[i] for i in range(1, num_p)]
    peaks: list[tuple[float, float]] = []

    def _has_real_valley(p_a: tuple[float, float], p_b: tuple[float, float]) -> bool:
        n_samples = 16
        xs = np.clip(np.round(np.linspace(p_a[0], p_b[0], n_samples)).astype(int), 0, w - 1)
        ys = np.clip(np.round(np.linspace(p_a[1], p_b[1], n_samples)).astype(int), 0, h - 1)
        prof = dist_smooth[ys, xs]
        end_min = min(float(prof[0]), float(prof[-1]))
        if end_min <= 1e-3:
            return False
        return float(prof.min()) < 0.86 * end_min

    for cx, cy in sorted(
        raw_peaks,
        key=lambda p: float(dist_smooth[int(round(p[1])), int(round(p[0]))]),
        reverse=True,
    ):
        cand_pt = (float(cx), float(cy))
        if all(
            ((cx - px) ** 2 + (cy - py) ** 2) >= (peak_dist_s * 0.85) ** 2
            and _has_real_valley(cand_pt, (px, py))
            for px, py in peaks
        ):
            peaks.append(cand_pt)

    if len(peaks) < 2:
        return [comp_mask]

    markers = np.zeros((h, w), dtype=np.int32)
    certain_bg = cv2.dilate(mask_s, np.ones((5, 5), np.uint8), iterations=1) == 0
    markers[certain_bg] = 1
    seed_r = max(3, min(7, peak_dist_s // 4))
    for idx, (px, py) in enumerate(peaks, start=2):
        cv2.circle(markers, (int(round(px)), int(round(py))), seed_r, idx, -1)

    grad_u8 = np.clip((seam_cue / max(1.0, float(seam_cue.max()))) * 255.0, 0, 255).astype(np.uint8)
    topo = cv2.merge([grad_u8, grad_u8, grad_u8])
    cv2.watershed(topo, markers)

    if ws < 1.0:
        markers_full = cv2.resize(markers.astype(np.int32), (w_full, h_full), interpolation=cv2.INTER_NEAREST)
    else:
        markers_full = markers

    parts: list[np.ndarray] = []
    for idx in range(2, len(peaks) + 2):
        part = ((markers_full == idx) & (comp_mask > 0)).astype(np.uint8) * 255
        if int(np.count_nonzero(part)) >= min_sub_area:
            parts.append(part)

    return parts if len(parts) >= 2 else [comp_mask]


def build_candidate_from_mask(
    mask_work: np.ndarray,
    region_id: int,
    scale_to_orig: float,
    orig_w: int,
    orig_h: int,
    min_area_px: int,
    max_area_px: int,
    min_solidity: float,
    crop_offset: tuple[int, int] | None = None,
    crop_mask: np.ndarray | None = None,
) -> CandidateRegion | None:
    """Validate and convert a binary working mask into a CandidateRegion."""
    if crop_mask is not None and crop_offset is not None:
        ox_off, oy_off = crop_offset
        cnts, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        sc = max(cnts, key=cv2.contourArea).copy()
        sc[:, 0, 0] += ox_off
        sc[:, 0, 1] += oy_off
    else:
        cnts, _ = cv2.findContours(mask_work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        sc = max(cnts, key=cv2.contourArea)
    s_area = int(cv2.contourArea(sc))
    if s_area < min_area_px or s_area > max_area_px:
        return None

    # Smooth contour slightly before arcLength so noisy background jitter doesn't deflate circularity
    eps = 0.008 * float(cv2.arcLength(sc, True))
    sc_smooth = cv2.approxPolyDP(sc, eps, True) if eps > 0.5 else sc
    perim = max(1.0, float(cv2.arcLength(sc_smooth, True)))
    circularity = float(4.0 * np.pi * s_area / (perim * perim))
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(sc))))
    solidity = float(s_area) / hull_area
    if solidity < min_solidity:
        return None

    wx, wy, ww, wh = cv2.boundingRect(sc)
    wx1, wy1, wx2, wy2 = wx, wy, wx + ww, wy + wh
    rect = cv2.minAreaRect(sc)
    rw, rh = rect[1]
    aspect_r = min(rw, rh) / max(1e-3, max(rw, rh))

    ox1 = max(0, int(round(wx1 * scale_to_orig)))
    oy1 = max(0, int(round(wy1 * scale_to_orig)))
    ox2 = min(orig_w, int(round(wx2 * scale_to_orig)))
    oy2 = min(orig_h, int(round(wy2 * scale_to_orig)))

    contour_orig = sc.copy().astype(np.float32) * scale_to_orig

    return CandidateRegion(
        region_id=region_id,
        bbox_orig=(ox1, oy1, ox2, oy2),
        bbox_work=(wx1, wy1, wx2, wy2),
        mask_work=mask_work,
        contour_orig=np.round(contour_orig).astype(np.int32),
        area_px_work=s_area,
        circularity=min(1.0, circularity),
        solidity=min(1.0, solidity),
        aspect_ratio=float(aspect_r),
    )


def extract_candidate_regions(
    image_bgr: np.ndarray,
    config: SearchConfig,
    bg_boxes_orig: list[tuple[int, int, int, int]] | None = None,
) -> tuple[list[CandidateRegion], np.ndarray, np.ndarray, float]:
    """Search image using pure classical CV and extract segmented candidate regions."""
    orig_h, orig_w = image_bgr.shape[:2]
    max_dim = max(orig_h, orig_w)
    if max_dim > config.max_image_dim:
        scale_work = float(config.max_image_dim) / float(max_dim)
        work_w = max(64, int(round(orig_w * scale_work)))
        work_h = max(64, int(round(orig_h * scale_work)))
        work_bgr = cv2.resize(image_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    else:
        scale_work = 1.0
        work_w, work_h = orig_w, orig_h
        work_bgr = image_bgr.copy()

    scale_to_orig = 1.0 / scale_work
    total_px = float(work_w * work_h)
    min_area_px = max(80, int(round(config.min_area_ratio * total_px)))
    max_area_px = int(round(config.max_area_ratio * total_px))
    min_peak_dist_px = max(12, int(round(config.min_peak_dist_ratio * min(work_w, work_h))))

    bg_boxes_work = None
    if bg_boxes_orig:
        bg_boxes_work = [
            (
                int(round(x1 * scale_work)),
                int(round(y1 * scale_work)),
                int(round(x2 * scale_work)),
                int(round(y2 * scale_work)),
            )
            for x1, y1, x2, y2 in bg_boxes_orig
        ]

    fg_mask = _build_foreground_mask(work_bgr, config, bg_boxes_work=bg_boxes_work)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)

    candidates: list[CandidateRegion] = []
    reg_id = 1

    for cid in range(1, num_labels):
        x, y, w, h, area_px = [int(v) for v in stats[cid]]
        if area_px < min_area_px or area_px > max_area_px * 3:
            continue

        pad = 3
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(work_w, x + w + pad), min(work_h, y + h + pad)
        comp_mask = ((labels[y0:y1, x0:x1] == cid).astype(np.uint8)) * 255
        comp_bgr = work_bgr[y0:y1, x0:x1]

        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c_main = max(cnts, key=cv2.contourArea)
        hull_a = max(1.0, float(cv2.contourArea(cv2.convexHull(c_main))))
        sol = float(cv2.contourArea(c_main)) / hull_a
        aspect = max(w / max(1.0, float(h)), h / max(1.0, float(w)))

        if config.split_touching and (sol < 0.89 or aspect > 1.38 or area_px > min_area_px * 10):
            sub_masks = _split_component_watershed(
                comp_mask,
                comp_bgr,
                min_peak_dist_px=min_peak_dist_px,
                min_sub_area=min_area_px,
                peak_rel_thresh=config.watershed_peak_rel_thresh,
            )
        else:
            sub_masks = [comp_mask]

        for sm in sub_masks:
            full_mask = np.zeros((work_h, work_w), dtype=np.uint8)
            full_mask[y0:y1, x0:x1] = sm
            cand = build_candidate_from_mask(
                full_mask,
                region_id=reg_id,
                scale_to_orig=scale_to_orig,
                orig_w=orig_w,
                orig_h=orig_h,
                min_area_px=min_area_px,
                max_area_px=max_area_px,
                min_solidity=config.min_solidity,
                crop_offset=(x0, y0),
                crop_mask=sm,
            )
            if cand is not None:
                candidates.append(cand)
                reg_id += 1

    return candidates, work_bgr, fg_mask, scale_to_orig
