"""Main EdgeVision Detector-Free New-SKU Finder orchestrator (100% classical CV)."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from .config import FinderConfig
from .descriptors import compute_region_descriptor, describe_candidates, extract_orb_patch
from .matcher import (
    MatchedInstance,
    ReferencePrototype,
    discover_unsupervised,
    match_one_shot,
)
from .region_search import (
    CandidateRegion,
    _split_component_watershed,
    build_candidate_from_mask,
    extract_candidate_regions,
)


@dataclass
class ReferenceBoxSpec:
    """User-drawn 1-shot reference bounding box on the image."""

    label: str
    bbox_orig: tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class FinderOutput:
    """Full result returned by ZeroShotFinder."""

    mode_used: str
    elapsed_ms: float
    total_found: int
    class_counts: dict[str, int]
    instances: list[MatchedInstance]
    annotated_bgr: np.ndarray
    mask_preview_bgr: np.ndarray


class ZeroShotFinder:
    """Finds and labels every instance of known or newly arrived products without neural detectors."""

    def __init__(self, config: FinderConfig | None = None) -> None:
        self.config = config or FinderConfig()
        try:
            cv2.ocl.setUseOpenCL(False)
        except Exception:
            pass
        # Warm OpenCV uint8 BGR->LAB LUT once at construction time
        _ = cv2.cvtColor(np.zeros((128, 128, 3), dtype=np.uint8), cv2.COLOR_BGR2LAB)

    def _build_prototype_from_box(
        self,
        image_bgr: np.ndarray,
        work_bgr: np.ndarray,
        fg_mask_work: np.ndarray,
        scale_to_orig: float,
        ref: ReferenceBoxSpec,
        precomputed_hsv: np.ndarray | None = None,
        precomputed_lab: np.ndarray | None = None,
        precomputed_gray: np.ndarray | None = None,
    ) -> ReferencePrototype:
        x1, y1, x2, y2 = ref.bbox_orig
        inv_s = 1.0 / max(1e-6, scale_to_orig)
        wh, ww = work_bgr.shape[:2]
        wx1 = max(0, min(ww - 1, int(round(x1 * inv_s))))
        wy1 = max(0, min(wh - 1, int(round(y1 * inv_s))))
        wx2 = max(wx1 + 2, min(ww, int(round(x2 * inv_s))))
        wy2 = max(wy1 + 2, min(wh, int(round(y2 * inv_s))))

        pad = 6
        cx0, cy0 = max(0, wx1 - pad), max(0, wy1 - pad)
        cx1, cy1 = min(ww, wx2 + pad), min(wh, wy2 + pad)
        ch_c, cw_c = cy1 - cy0, cx1 - cx0

        crop_fg = fg_mask_work[wy1:wy2, wx1:wx2]
        mask_crop = np.zeros((ch_c, cw_c), dtype=np.uint8)
        lw1, lh1 = wx1 - cx0, wy1 - cy0
        lw2, lh2 = wx2 - cx0, wy2 - cy0
        if np.count_nonzero(crop_fg) >= max(24, int(0.15 * crop_fg.size)):
            mask_crop[lh1:lh2, lw1:lw2] = crop_fg
        else:
            # Elliptical center core avoids background table corners in user box
            cx = (lw1 + lw2) // 2
            cy = (lh1 + lh2) // 2
            rx = max(3, int((wx2 - wx1) * 0.38))
            ry = max(3, int((wy2 - wy1) * 0.38))
            cv2.ellipse(mask_crop, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)

        area_px = max(1, int(np.count_nonzero(mask_crop)))
        cnts, _ = cv2.findContours(mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        circ, sol, aspect = 0.85, 0.92, 0.9
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            a = float(cv2.contourArea(c))
            p = max(1.0, float(cv2.arcLength(c, True)))
            ha = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
            circ = min(1.0, 4.0 * np.pi * a / (p * p))
            sol = min(1.0, a / ha)
            rw, rh = cv2.minAreaRect(c)[1]
            aspect = min(rw, rh) / max(1e-3, max(rw, rh))

        desc = compute_region_descriptor(
            work_bgr=work_bgr[cy0:cy1, cx0:cx1],
            mask_work=mask_crop,
            circularity=circ,
            solidity=sol,
            aspect_ratio=aspect,
            area_ratio=float(area_px) / float(wh * ww),
            config=self.config.descriptor,
            precomputed_hsv=precomputed_hsv[cy0:cy1, cx0:cx1] if precomputed_hsv is not None else None,
            precomputed_lab=precomputed_lab[cy0:cy1, cx0:cx1] if precomputed_lab is not None else None,
        )
        gray_crop = (
            precomputed_gray[wy1:wy2, wx1:wx2]
            if precomputed_gray is not None
            else cv2.cvtColor(work_bgr[wy1:wy2, wx1:wx2], cv2.COLOR_BGR2GRAY)
        )
        desc.orb_descs = extract_orb_patch(gray_crop)
        gx = cv2.Scharr(gray_crop, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray_crop, cv2.CV_32F, 0, 1)
        edge_patch = np.clip(cv2.magnitude(gx, gy) * 0.25, 0, 255).astype(np.uint8)
        return ReferencePrototype(
            label=ref.label.strip() or "NewSKU",
            descriptor=desc,
            edge_patch_u8=edge_patch,
            bgr_patch_u8=work_bgr[wy1:wy2, wx1:wx2].copy(),
            bbox_work_size=(wx2 - wx1, wy2 - wy1),
        )

    def _build_prototype_from_crop(self, crop_bgr: np.ndarray, label: str) -> ReferencePrototype:
        """Build 1-shot prototype from an uploaded standalone sample patch image."""
        ch, cw = crop_bgr.shape[:2]
        mask = np.zeros((ch, cw), dtype=np.uint8)
        cv2.ellipse(mask, (cw // 2, ch // 2), (max(4, int(cw * 0.4)), max(4, int(ch * 0.4))), 0, 0, 360, 255, -1)
        desc = compute_region_descriptor(
            work_bgr=crop_bgr,
            mask_work=mask,
            circularity=0.88,
            solidity=0.95,
            aspect_ratio=min(cw, ch) / max(1.0, float(max(cw, ch))),
            area_ratio=0.0,
            config=self.config.descriptor,
        )
        gray_crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        desc.orb_descs = extract_orb_patch(gray_crop)
        gx = cv2.Scharr(gray_crop, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(gray_crop, cv2.CV_32F, 0, 1)
        edge_patch = np.clip(cv2.magnitude(gx, gy) * 0.25, 0, 255).astype(np.uint8)
        return ReferencePrototype(
            label=label.strip() or "NewSKU",
            descriptor=desc,
            edge_patch_u8=edge_patch,
            bgr_patch_u8=crop_bgr.copy(),
            bbox_work_size=(cw, ch),
        )

    def find(
        self,
        image_bgr: np.ndarray,
        reference_boxes: list[ReferenceBoxSpec] | None = None,
        reference_crops: list[tuple[str, np.ndarray]] | None = None,
        mode_override: str | None = None,
        bg_boxes_orig: list[tuple[int, int, int, int]] | None = None,
    ) -> FinderOutput:
        t0 = time.perf_counter()
        candidates, work_bgr, fg_mask_work, scale_to_orig = extract_candidate_regions(
            image_bgr, self.config.search, bg_boxes_orig=bg_boxes_orig
        )
        work_hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
        work_lab = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
        work_gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)

        prototypes: list[ReferencePrototype] = []
        if reference_boxes:
            for ref in reference_boxes:
                prototypes.append(
                    self._build_prototype_from_box(
                        image_bgr,
                        work_bgr,
                        fg_mask_work,
                        scale_to_orig,
                        ref,
                        precomputed_hsv=work_hsv,
                        precomputed_lab=work_lab,
                        precomputed_gray=work_gray,
                    )
                )
        if reference_crops:
            for lbl, crop_img in reference_crops:
                prototypes.append(self._build_prototype_from_crop(crop_img, lbl))

        chosen_mode = mode_override or self.config.matcher.mode
        if chosen_mode == "auto":
            chosen_mode = "one_shot" if prototypes else "unsupervised"

        if chosen_mode == "one_shot" and prototypes:
            split_cands = self._split_oversized_with_prototypes(
                work_bgr=work_bgr,
                candidates=candidates,
                prototypes=prototypes,
                scale_to_orig=scale_to_orig,
                orig_w=image_bgr.shape[1],
                orig_h=image_bgr.shape[0],
            )
            if split_cands is not None:
                candidates = split_cands
            extra_cands = self._backproject_missing_proposals(
                work_bgr=work_bgr,
                existing_candidates=candidates,
                prototypes=prototypes,
                scale_to_orig=scale_to_orig,
                orig_w=image_bgr.shape[1],
                orig_h=image_bgr.shape[0],
                precomputed_hsv=work_hsv,
                precomputed_lab=work_lab,
                precomputed_gray=work_gray,
            )
            if extra_cands:
                split_extra = self._split_oversized_with_prototypes(
                    work_bgr=work_bgr,
                    candidates=extra_cands,
                    prototypes=prototypes,
                    scale_to_orig=scale_to_orig,
                    orig_w=image_bgr.shape[1],
                    orig_h=image_bgr.shape[0],
                    start_region_id=len(candidates) + 1,
                )
                if split_extra is not None:
                    extra_cands = split_extra
                max_area_px = int(round(self.config.search.max_area_ratio * float(work_bgr.shape[0] * work_bgr.shape[1])))
                extra_cands = [c for c in extra_cands if c.area_px_work <= max_area_px]
                candidates = candidates + extra_cands
            need_orb = any(p.descriptor.orb_descs is not None for p in prototypes)
            descriptors = describe_candidates(
                work_bgr,
                candidates,
                self.config.descriptor,
                compute_orb=need_orb,
                precomputed_hsv=work_hsv,
                precomputed_lab=work_lab,
                precomputed_gray=work_gray,
            )
            instances = match_one_shot(
                candidates, descriptors, prototypes, self.config.descriptor, self.config.matcher
            )
            instances = self._deduplicate_same_class(instances)
            mode_used = f"1-shot classical ({len(prototypes)} ref)"
        else:
            descriptors = describe_candidates(
                work_bgr,
                candidates,
                self.config.descriptor,
                compute_orb=False,
                precomputed_hsv=work_hsv,
                precomputed_lab=work_lab,
                precomputed_gray=work_gray,
            )
            instances = discover_unsupervised(
                candidates, descriptors, self.config.descriptor, self.config.matcher
            )
            mode_used = "unsupervised classical discovery"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        counts = dict(Counter(inst.label for inst in instances))
        annotated = self._render_annotations(image_bgr, instances, counts, mode_used, elapsed_ms)
        mask_preview = self._render_mask_preview(work_bgr, candidates, fg_mask_work)

        return FinderOutput(
            mode_used=mode_used,
            elapsed_ms=round(elapsed_ms, 2),
            total_found=len(instances),
            class_counts=counts,
            instances=instances,
            annotated_bgr=annotated,
            mask_preview_bgr=mask_preview,
        )

    @staticmethod
    def _compute_proto_color_affinity(
        l_f32: np.ndarray,
        a_map: np.ndarray,
        b_map: np.ndarray,
        hsv_u8: np.ndarray,
        proto: ReferencePrototype,
        proto_l_med: float,
    ) -> np.ndarray:
        """Shadow-resilient classical CIELAB directional chroma + circular HSV Hue affinity."""
        d = proto.descriptor
        pa, pb = d.lab_ab_med
        p_norm = float(np.hypot(pa, pb))

        if d.mean_sat >= 0.16:
            h_raw = d.hue_hist.astype(np.float32)
            h_smooth = (
                0.08 * np.roll(h_raw, 2)
                + 0.22 * np.roll(h_raw, 1)
                + 0.40 * h_raw
                + 0.22 * np.roll(h_raw, -1)
                + 0.08 * np.roll(h_raw, -2)
            )
            hist = h_smooth.reshape(-1, 1)
            h_max = float(hist.max())
            hist_norm = hist / h_max if h_max > 0 else hist
            bp_hue = cv2.calcBackProject([hsv_u8], [0], hist_norm, [0, 180], 1.0)
            bp_hue = np.where((hsv_u8[:, :, 1] > 24) & (hsv_u8[:, :, 2] > 25), bp_hue, 0.05)

            if p_norm >= 10.0:
                ua, ub = pa / p_norm, pb / p_norm
                proj = a_map * ua + b_map * ub
                perp = np.abs(-a_map * ub + b_map * ua)
                cand_norm = np.hypot(a_map, b_map)
                para_err = np.where(
                    (proj >= 0.22 * p_norm) & (proj <= 1.25 * p_norm),
                    np.maximum(0.0, p_norm - proj) / 44.0,
                    np.abs(proj - p_norm) / 24.0,
                )
                lab_aff = np.exp(-np.hypot(perp / 20.0, para_err))
                lab_aff = np.where(cand_norm >= max(7.5, 0.22 * p_norm), lab_aff, lab_aff * 0.25)
            else:
                dist_ab = np.hypot(a_map - pa, b_map - pb)
                lab_aff = np.exp(-dist_ab / 24.0)
            return (0.58 * lab_aff + 0.42 * bp_hue).astype(np.float32)

        dist_ab = np.hypot(a_map - pa, b_map - pb)
        return (0.55 * np.exp(-np.abs(l_f32 - proto_l_med) / 26.0) + 0.45 * np.exp(-dist_ab / 22.0)).astype(np.float32)

    def _split_oversized_with_prototypes(
        self,
        work_bgr: np.ndarray,
        candidates: list[CandidateRegion],
        prototypes: list[ReferencePrototype],
        scale_to_orig: float,
        orig_w: int,
        orig_h: int,
        start_region_id: int = 1,
    ) -> list[CandidateRegion] | None:
        """Split dense touching/stacked clusters using 1-shot prototype color+crown+template cues and watershed."""
        sized_protos = [p for p in prototypes if p.bbox_work_size is not None and p.bgr_patch_u8 is not None]
        if not sized_protos:
            return None

        proto_areas = [max(100, int(0.76 * p.bbox_work_size[0] * p.bbox_work_size[1])) for p in sized_protos if p.bbox_work_size]
        min_ref_area = min(proto_areas)
        needs_split = any(
            c.area_px_work > min_ref_area * 1.50
            or (c.area_px_work > min_ref_area * 1.15 and (c.solidity < 0.85 or c.aspect_ratio < 0.68))
            for c in candidates
        )
        if not needs_split:
            return None

        wh, ww = work_bgr.shape[:2]
        total_px = float(wh * ww)
        min_area_px = max(80, int(round(self.config.search.min_area_ratio * total_px)))
        max_area_px = int(round(self.config.search.max_area_ratio * total_px))

        # Precompute smoothed L* reference patches once per prototype
        proto_l_patches: list[tuple[np.ndarray, float]] = []
        for proto in sized_protos:
            plab = cv2.cvtColor(
                cv2.GaussianBlur(proto.bgr_patch_u8, (5, 5), 1.0),  # type: ignore[arg-type]
                cv2.COLOR_BGR2LAB,
            ).astype(np.float32)
            pl = plab[:, :, 0]
            proto_l_patches.append((pl, float(np.median(pl))))

        updated: list[CandidateRegion] = []
        changed = False
        next_id = start_region_id

        for cand in candidates:
            trigger_cand = (
                cand.area_px_work > min_ref_area * 1.50
                or (cand.area_px_work > min_ref_area * 1.15 and (cand.solidity < 0.85 or cand.aspect_ratio < 0.68))
            )
            if not trigger_cand:
                cand.region_id = next_id
                updated.append(cand)
                next_id += 1
                continue

            cx1, cy1, cx2, cy2 = cand.bbox_work
            cw, ch = cx2 - cx1, cy2 - cy1
            crop_bgr_full = work_bgr[cy1:cy2, cx1:cx2]
            comp_mask_full = cand.mask_work[cy1:cy2, cx1:cx2]

            min_p_dim = min(min(p.bbox_work_size) for p in sized_protos if p.bbox_work_size)
            max_side = max(cw, ch)
            min_side = min(cw, ch)
            if max_side > 260 and min_side > 160 and min_p_dim > 24:
                pyr_split = max(20.0 / float(min_p_dim), min(1.0, 260.0 / float(max_side)))
                if pyr_split < 0.92:
                    sw = max(24, int(round(cw * pyr_split)))
                    sh = max(24, int(round(ch * pyr_split)))
                    crop_bgr = cv2.resize(crop_bgr_full, (sw, sh), interpolation=cv2.INTER_AREA)
                    comp_mask = cv2.resize(comp_mask_full, (sw, sh), interpolation=cv2.INTER_NEAREST)
                else:
                    pyr_split = 1.0
                    sw, sh = cw, ch
                    crop_bgr = crop_bgr_full
                    comp_mask = comp_mask_full
            else:
                pyr_split = 1.0
                sw, sh = cw, ch
                crop_bgr = crop_bgr_full
                comp_mask = comp_mask_full

            min_p_dim_s = min_p_dim * pyr_split
            smooth_k = max(5, min(11, int(round(min_p_dim_s * 0.12)) | 1))
            blur_c = cv2.GaussianBlur(cv2.medianBlur(crop_bgr, 5 if min_p_dim_s >= 32 else 3), (smooth_k, smooth_k), 1.4)
            lab_u8 = cv2.cvtColor(blur_c, cv2.COLOR_BGR2LAB)
            lab_c = lab_u8.astype(np.float32)
            hsv_c = cv2.cvtColor(blur_c, cv2.COLOR_BGR2HSV)
            l_f32 = lab_c[:, :, 0]
            a_map = lab_c[:, :, 1] - 128.0
            b_map = lab_c[:, :, 2] - 128.0

            # Multi-channel color gradients + scale-matched black-hat highlight inter-object seams
            grad_sq = np.zeros((sh, sw), dtype=np.float32)
            for ch_idx, w_ch in [(0, 0.7), (1, 1.4), (2, 1.4)]:
                gx = cv2.Sobel(lab_c[:, :, ch_idx], cv2.CV_32F, 1, 0, ksize=3)
                gy = cv2.Sobel(lab_c[:, :, ch_idx], cv2.CV_32F, 0, 1, ksize=3)
                grad_sq += w_ch * (gx * gx + gy * gy)
            color_grad = np.sqrt(grad_sq)

            bh_k = max(7, int(round(min_p_dim_s * 0.22)) | 1)
            bh_u8 = cv2.morphologyEx(
                lab_u8[:, :, 0],
                cv2.MORPH_BLACKHAT,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k)),
            )
            seam_raw = color_grad + bh_u8.astype(np.float32) * 2.2
            fg_bool_s = comp_mask > 0
            seam_vals = seam_raw[fg_bool_s]
            seam_scale = max(12.0, float(np.percentile(seam_vals, 93))) if seam_vals.size > 0 else 12.0
            seam_norm = np.clip(seam_raw / seam_scale, 0.0, 1.0)
            seam_barrier = (seam_norm >= 0.54) & fg_bool_s
            seam_barrier = cv2.morphologyEx(seam_barrier.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            dist_seam = cv2.distanceTransform((fg_bool_s & (~seam_barrier)).astype(np.uint8) * 255, cv2.DIST_L2, 5)

            peaks: list[tuple[float, int, int, float]] = []  # (score, x, y, min_sep)
            combined_resp = np.zeros((sh, sw), dtype=np.float32)
            eligible = False

            for proto, (proto_l, proto_l_med) in zip(sized_protos, proto_l_patches, strict=False):
                pw_orig, ph_orig = proto.bbox_work_size  # type: ignore[misc]
                p_area = max(100, int(0.76 * pw_orig * ph_orig))
                is_concave_or_long = cand.solidity < 0.86 or cand.aspect_ratio < 0.68
                min_ratio = 1.22 if is_concave_or_long else 1.55
                if cand.area_px_work < p_area * min_ratio or pw_orig < 14 or ph_orig < 14 or cw < pw_orig * 0.64 or ch < ph_orig * 0.64:
                    continue
                eligible = True
                pw = float(pw_orig) * pyr_split
                ph = float(ph_orig) * pyr_split

                color_aff = self._compute_proto_color_affinity(l_f32, a_map, b_map, hsv_c, proto, proto_l_med)
                color_aff = np.where(fg_bool_s, color_aff, 0.0)
                fg_aff = color_aff[fg_bool_s]
                if fg_aff.size == 0 or float(fg_aff.mean()) < 0.22 or float(fg_aff.max()) < 0.44:
                    continue
                clear = np.clip(color_aff * (1.0 - 0.85 * seam_norm), 0.0, 1.0)
                sx, sy = max(2.5, 0.19 * pw), max(2.5, 0.19 * ph)
                crown_score = np.clip(cv2.GaussianBlur(clear, (0, 0), sigmaX=sx, sigmaY=sy) * 1.45, 0.0, 1.0)
                dist_norm = np.clip(dist_seam / max(5.0, 0.36 * min(pw, ph)), 0.0, 1.0)

                # Fast pyramid multi-scale illumination-normalized L* shading correlation
                pyr_s = 0.55 if max(sw, sh) > 180 else 1.0
                l_half = (
                    cv2.resize(l_f32, (max(12, int(round(sw * pyr_s))), max(12, int(round(sh * pyr_s)))), interpolation=cv2.INTER_AREA)
                    if pyr_s < 1.0
                    else l_f32
                )
                hh, hw = l_half.shape
                shad_half = np.zeros((hh, hw), dtype=np.float32)
                for sc in (0.64, 0.82, 1.0):
                    tw = max(8, int(round(pw * sc * pyr_s)))
                    th = max(8, int(round(ph * sc * pyr_s)))
                    if tw >= hw or th >= hh:
                        continue
                    tpl_l = cv2.resize(proto_l, (tw, th), interpolation=cv2.INTER_AREA)
                    res_l = cv2.matchTemplate(l_half, tpl_l, cv2.TM_CCOEFF_NORMED)
                    full_l = np.zeros((hh, hw), dtype=np.float32)
                    ox, oy = tw // 2, th // 2
                    sh_m, sw_m = res_l.shape
                    full_l[oy : oy + sh_m, ox : ox + sw_m] = res_l
                    shad_half = np.maximum(shad_half, full_l)
                shading_score = cv2.resize(shad_half, (sw, sh), interpolation=cv2.INTER_LINEAR) if pyr_s < 1.0 else shad_half

                aff_gate = np.clip((color_aff - 0.16) / 0.42, 0.0, 1.0)
                resp = (0.48 * crown_score + 0.28 * dist_norm + 0.24 * np.clip(shading_score, 0.0, 1.0)) * aff_gate
                resp[~fg_bool_s] = 0.0
                combined_resp = np.maximum(combined_resp, resp)

                fp = max(7, int(round(0.40 * min(pw, ph))) | 1)
                dil_resp = cv2.dilate(resp, np.ones((fp, fp), np.uint8))
                loc = (resp == dil_resp) & (resp >= 0.22)
                ys_p, xs_p = np.nonzero(loc)
                sep_px = 0.54 * min(pw, ph)
                for px, py in zip(xs_p, ys_p, strict=False):
                    peaks.append((float(resp[py, px]), int(px), int(py), sep_px))

            if not eligible or not peaks:
                cand.region_id = next_id
                updated.append(cand)
                next_id += 1
                continue

            def _has_resp_valley(
                p1: tuple[int, int],
                p2: tuple[int, int],
                _sw: int = sw,
                _sh: int = sh,
                _cr: np.ndarray = combined_resp,
                _sn: np.ndarray = seam_norm,
            ) -> bool:
                xs = np.clip(np.round(np.linspace(p1[0], p2[0], 16)).astype(int), 0, _sw - 1)
                ys = np.clip(np.round(np.linspace(p1[1], p2[1], 16)).astype(int), 0, _sh - 1)
                prof = _cr[ys, xs]
                seam_prof = _sn[ys, xs]
                end_min = min(float(prof[0]), float(prof[-1]))
                if end_min <= 1e-4:
                    return True
                has_dip = float(prof.min()) < 0.80 * end_min
                has_crease = float(seam_prof[2:-2].max()) >= 0.42 if len(seam_prof) > 5 else False
                return has_dip or (has_crease and float(prof.min()) < 0.91 * end_min)

            kept_peaks: list[tuple[int, int, float]] = []
            for _sc, px, py, sep_px in sorted(peaks, key=lambda t: t[0], reverse=True):
                too_close = False
                for kx, ky, k_sep in kept_peaks:
                    dist_sq = (px - kx) ** 2 + (py - ky) ** 2
                    min_req = min(sep_px, k_sep)
                    if dist_sq < min_req ** 2:
                        too_close = True
                        break
                    if dist_sq < (min_req * 1.40) ** 2 and not _has_resp_valley((px, py), (kx, ky)):
                        too_close = True
                        break
                if not too_close:
                    kept_peaks.append((px, py, sep_px))

            if len(kept_peaks) < 2:
                cand.region_id = next_id
                updated.append(cand)
                next_id += 1
                continue

            changed = True
            markers = np.zeros((sh, sw), dtype=np.int32)
            certain_bg = cv2.dilate(comp_mask, np.ones((5, 5), np.uint8), iterations=1) == 0
            markers[certain_bg] = 1
            for idx, (px, py, sep_px) in enumerate(kept_peaks, start=2):
                seed_r = max(2, int(round(sep_px * 0.16)))
                cv2.circle(markers, (px, py), seed_r, idx, -1)

            topo_u8 = np.clip(seam_norm * 255.0, 0, 255).astype(np.uint8)
            topo = cv2.merge([topo_u8, topo_u8, topo_u8])
            cv2.watershed(topo, markers)

            if pyr_split < 1.0:
                markers_full = cv2.resize(markers.astype(np.int32), (cw, ch), interpolation=cv2.INTER_NEAREST)
            else:
                markers_full = markers

            fg_bool_full = comp_mask_full > 0
            min_sub = max(int(min_area_px * 0.65), int(min_ref_area * 0.28))
            for idx in range(2, len(kept_peaks) + 2):
                part = ((markers_full == idx) & fg_bool_full).astype(np.uint8) * 255
                if int(np.count_nonzero(part)) < min_sub:
                    continue
                full_part = np.zeros((wh, ww), dtype=np.uint8)
                full_part[cy1:cy2, cx1:cx2] = part
                sub_cand = build_candidate_from_mask(
                    full_part,
                    region_id=next_id,
                    scale_to_orig=scale_to_orig,
                    orig_w=orig_w,
                    orig_h=orig_h,
                    min_area_px=min_sub,
                    max_area_px=max_area_px,
                    min_solidity=max(0.45, self.config.search.min_solidity - 0.08),
                    crop_offset=(cx1, cy1),
                    crop_mask=part,
                )
                if sub_cand is not None:
                    updated.append(sub_cand)
                    next_id += 1

        return updated if changed else None

    @staticmethod
    def _deduplicate_same_class(
        instances: list[MatchedInstance],
        iou_thresh: float = 0.36,
        contain_thresh: float = 0.56,
    ) -> list[MatchedInstance]:
        """Suppress overlapping duplicate boxes of the same class (e.g. crescent + backprojection fragment)."""
        if len(instances) <= 1:
            return instances

        ranked = sorted(instances, key=lambda inst: inst.confidence, reverse=True)
        kept: list[MatchedInstance] = []
        for cand in ranked:
            ax1, ay1, ax2, ay2 = cand.bbox_orig
            area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
            dup = False
            for k in kept:
                if k.label != cand.label:
                    continue
                bx1, by1, bx2, by2 = k.bbox_orig
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                inter = float((ix2 - ix1) * (iy2 - iy1))
                area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
                iou = inter / max(1.0, float(area_a) + area_b - inter)
                small = min(float(area_a), area_b)
                large = max(float(area_a), area_b)
                if iou >= iou_thresh or (inter / max(1.0, small) >= contain_thresh and large <= small * 7.5):
                    dup = True
                    break
            if not dup:
                kept.append(cand)

        kept.sort(key=lambda inst: inst.instance_id)
        for idx, inst in enumerate(kept, start=1):
            inst.instance_id = idx
        return kept

    def _backproject_missing_proposals(
        self,
        work_bgr: np.ndarray,
        existing_candidates: list[CandidateRegion],
        prototypes: list[ReferencePrototype],
        scale_to_orig: float,
        orig_w: int,
        orig_h: int,
        precomputed_hsv: np.ndarray | None = None,
        precomputed_lab: np.ndarray | None = None,
        precomputed_gray: np.ndarray | None = None,
    ) -> list[CandidateRegion]:
        """Backup classical LAB + Hue backprojection search for low-contrast items missed by segmentation."""
        wh, ww = work_bgr.shape[:2]
        covered = np.zeros((wh, ww), dtype=bool)
        for cand in existing_candidates:
            covered |= cand.mask_work > 0

        hsv = precomputed_hsv if precomputed_hsv is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
        lab_u8 = precomputed_lab if precomputed_lab is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2LAB)
        lab = lab_u8.astype(np.float32)
        work_edge: np.ndarray | None = None
        l_map = lab[:, :, 0]
        a_map = lab[:, :, 1] - 128.0
        b_map = lab[:, :, 2] - 128.0
        cand_chroma = np.hypot(a_map, b_map)

        total_px = float(wh * ww)
        min_area_px = max(80, int(round(self.config.search.min_area_ratio * total_px)))
        max_area_px = int(round(self.config.search.max_area_ratio * total_px))
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        extra: list[CandidateRegion] = []
        next_id = len(existing_candidates) + 1
        for proto in prototypes:
            d = proto.descriptor
            # Colorless / white / gray objects use multi-scale classical edge-template matching
            if d.mean_sat < 0.22 and proto.edge_patch_u8 is not None:
                if work_edge is None:
                    gray_w = precomputed_gray if precomputed_gray is not None else cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
                    wgx = cv2.Scharr(gray_w, cv2.CV_32F, 1, 0)
                    wgy = cv2.Scharr(gray_w, cv2.CV_32F, 0, 1)
                    work_edge = np.clip(cv2.magnitude(wgx, wgy) * 0.25, 0, 255).astype(np.uint8)
                ep = proto.edge_patch_u8
                eh, ew = ep.shape[:2]
                if 16 <= ew < ww and 16 <= eh < wh:
                    for sc in (0.90, 1.0, 1.12):
                        tw, th = max(12, int(round(ew * sc))), max(12, int(round(eh * sc)))
                        if tw >= ww or th >= wh:
                            continue
                        tpl = cv2.resize(ep, (tw, th), interpolation=cv2.INTER_AREA)
                        res = cv2.matchTemplate(work_edge, tpl, cv2.TM_CCOEFF_NORMED)
                        ys_m, xs_m = np.where(res >= 0.50)
                        for py, px in sorted(zip(ys_m, xs_m, strict=False), key=lambda pt: float(res[pt[0], pt[1]]), reverse=True)[:12]:
                            x_e = min(ww, px + tw - 2)
                            y_e = min(wh, py + th - 2)
                            x_s, y_s = max(0, px + 2), max(0, py + 2)
                            if x_e <= x_s or y_e <= y_s:
                                continue
                            box_area = float((x_e - x_s) * (y_e - y_s))
                            if float(np.count_nonzero(covered[y_s:y_e, x_s:x_e])) / max(1.0, box_area) >= 0.25:
                                continue
                            mask_t = np.zeros((wh, ww), dtype=np.uint8)
                            cv2.rectangle(mask_t, (x_s, y_s), (x_e, y_e), 255, -1)
                            cand = build_candidate_from_mask(
                                mask_t,
                                region_id=next_id,
                                scale_to_orig=scale_to_orig,
                                orig_w=orig_w,
                                orig_h=orig_h,
                                min_area_px=max(60, min_area_px // 2),
                                max_area_px=max_area_px,
                                min_solidity=self.config.search.min_solidity,
                                crop_offset=(x_s, y_s),
                                crop_mask=mask_t[y_s:y_e, x_s:x_e],
                            )
                            if cand is not None:
                                extra.append(cand)
                                covered |= mask_t > 0
                                next_id += 1

            # Color backprojection is only valid for chromatic SKUs; neutral gray/white SKUs rely on edge templates
            if d.mean_sat < 0.22:
                continue

            p_norm = float(np.hypot(d.lab_ab_med[0], d.lab_ab_med[1]))
            score_map = self._compute_proto_color_affinity(l_map, a_map, b_map, hsv, proto, 128.0)
            score_map[covered] = 0.0
            if p_norm >= 12.0:
                score_map[(hsv[:, :, 1] < 38) | (cand_chroma < 9.0)] = 0.0

            cand_bin = (score_map >= 0.50).astype(np.uint8) * 255
            cand_bin = cv2.morphologyEx(cand_bin, cv2.MORPH_OPEN, k_open)
            cand_bin = cv2.morphologyEx(cand_bin, cv2.MORPH_CLOSE, k_close)
            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand_bin)
            proto_area = (
                max(100, int(0.76 * proto.bbox_work_size[0] * proto.bbox_work_size[1]))
                if proto.bbox_work_size is not None
                else min_area_px * 3
            )
            for cid in range(1, num_lbl):
                x, y, bw, bh, area_px = [int(v) for v in stats[cid]]
                if area_px < max(80, int(min_area_px * 0.70)) or area_px > max_area_px * 6:
                    continue
                x0, y0 = max(0, x - 2), max(0, y - 2)
                x1, y1 = min(ww, x + bw + 2), min(wh, y + bh + 2)
                comp_mask = ((labels[y0:y1, x0:x1] == cid).astype(np.uint8)) * 255
                # Multi-item chromatic clusters larger than ~1.35x prototype size are passed intact so
                # prototype-guided crown/L*-shading splitting can separate occluded items cleanly
                if area_px > int(proto_area * 1.35):
                    sub_masks = [comp_mask]
                    allow_max = max_area_px * 6
                else:
                    aspect = max(bw / max(1.0, float(bh)), bh / max(1.0, float(bw)))
                    if self.config.search.split_touching and (aspect > 1.42 or area_px > min_area_px * 3.5):
                        sub_masks = _split_component_watershed(
                            comp_mask,
                            work_bgr[y0:y1, x0:x1],
                            min_peak_dist_px=max(8, int(round(0.04 * min(wh, ww)))),
                            min_sub_area=max(60, min_area_px // 2),
                            peak_rel_thresh=0.35,
                        )
                    else:
                        sub_masks = [comp_mask]
                    allow_max = max_area_px

                for sm in sub_masks:
                    full_sm = np.zeros((wh, ww), dtype=np.uint8)
                    full_sm[y0:y1, x0:x1] = sm
                    cand = build_candidate_from_mask(
                        full_sm,
                        region_id=next_id,
                        scale_to_orig=scale_to_orig,
                        orig_w=orig_w,
                        orig_h=orig_h,
                        min_area_px=max(60, int(min_area_px * 0.60)),
                        max_area_px=allow_max,
                        min_solidity=max(0.45, self.config.search.min_solidity - 0.08),
                        crop_offset=(x0, y0),
                        crop_mask=sm,
                    )
                    if cand is not None:
                        extra.append(cand)
                        covered[y0:y1, x0:x1] |= sm > 0
                        next_id += 1
        return extra

    @staticmethod
    def _palette_for_label(label: str) -> tuple[int, int, int]:
        low = label.lower()
        if "apple" in low or "sku-a" in low:
            return (68, 68, 239)  # vivid red-coral BGR
        if "orange" in low or "sku-b" in low:
            return (22, 145, 249)  # vivid orange BGR
        palette = [
            (56, 189, 248),
            (34, 197, 94),
            (234, 179, 8),
            (192, 132, 252),
            (45, 212, 191),
        ]
        idx = sum(ord(ch) for ch in label) % len(palette)
        return palette[idx]

    def _render_annotations(
        self,
        image_bgr: np.ndarray,
        instances: list[MatchedInstance],
        counts: dict[str, int],
        mode_used: str,
        elapsed_ms: float,
    ) -> np.ndarray:
        out = image_bgr.copy()
        h, w = out.shape[:2]
        font_scale = max(0.42, min(0.56, w / 1850.0))
        thick = max(1, int(round(w / 620.0)))

        # Soft contour overlay + crisp boxes
        overlay = out.copy()
        for inst in instances:
            col = self._palette_for_label(inst.label)
            cv2.drawContours(overlay, [inst.contour_orig], -1, col, -1)
        out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)

        banner_h = max(42, int(round(h * 0.068)))
        for inst in instances:
            col = self._palette_for_label(inst.label)
            cv2.drawContours(out, [inst.contour_orig], -1, col, thick, cv2.LINE_AA)
            x1, y1, x2, y2 = inst.bbox_orig
            cv2.rectangle(out, (x1, y1), (x2, y2), col, thick + 1)

        # Place label pills cleanly without clipping off frame borders or overlapping neighbors
        placed_rects: list[tuple[int, int, int, int]] = []
        for idx, inst in enumerate(instances, start=1):
            col = self._palette_for_label(inst.label)
            x1, y1, x2, y2 = inst.bbox_orig
            tag = f"{inst.label} #{idx} ({inst.confidence:.2f})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            box_w = tw + 10
            box_h = th + 9

            tx1 = max(4, min(w - box_w - 4, x1))
            candidate_ys = [
                max(banner_h + 4, y1 - box_h - 3),
                min(h - box_h - 4, y2 + 3),
                max(banner_h + 4, y1 - 2 * box_h - 6),
                min(h - box_h - 4, y2 + box_h + 6),
                max(banner_h + 4, y1 + 4),
            ]
            chosen_top = candidate_ys[0]
            for top_y in candidate_ys:
                cand_r = (tx1, top_y, tx1 + box_w, top_y + box_h)
                if not any(
                    not (cand_r[2] < pr[0] or cand_r[0] > pr[2] or cand_r[3] < pr[1] or cand_r[1] > pr[3])
                    for pr in placed_rects
                ):
                    chosen_top = top_y
                    break

            placed_rects.append((tx1, chosen_top, tx1 + box_w, chosen_top + box_h))
            cv2.rectangle(out, (tx1, chosen_top), (tx1 + box_w, chosen_top + box_h), (15, 23, 42), -1)
            cv2.rectangle(out, (tx1, chosen_top), (tx1 + box_w, chosen_top + box_h), col, 1)
            cv2.putText(
                out,
                tag,
                (tx1 + 5, chosen_top + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                col,
                1,
                cv2.LINE_AA,
            )

        # Header bar auto-scaled so summary never clips past right edge
        summary = " | ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "0 items found"
        banner_txt = f"EDGEVISION CLASSICAL ({mode_used}) | Total: {len(instances)} [{summary}] | {elapsed_ms:.0f} ms"
        b_scale = max(0.42, min(0.62, w / 1550.0))
        while b_scale > 0.30:
            (btw, _bth), _ = cv2.getTextSize(banner_txt, cv2.FONT_HERSHEY_SIMPLEX, b_scale, 1)
            if btw <= w - 26:
                break
            b_scale -= 0.04

        top_ov = out.copy()
        cv2.rectangle(top_ov, (0, 0), (w, banner_h), (11, 18, 32), -1)
        out = cv2.addWeighted(top_ov, 0.85, out, 0.15, 0)
        cv2.putText(
            out,
            banner_txt,
            (12, int(banner_h * 0.66)),
            cv2.FONT_HERSHEY_SIMPLEX,
            b_scale,
            (241, 245, 249),
            1,
            cv2.LINE_AA,
        )
        return out

    @staticmethod
    def _render_mask_preview(
        work_bgr: np.ndarray,
        candidates: list[CandidateRegion],
        fg_mask_work: np.ndarray,
    ) -> np.ndarray:
        vis = cv2.cvtColor(fg_mask_work, cv2.COLOR_GRAY2BGR)
        vis = cv2.addWeighted(work_bgr, 0.35, vis, 0.65, 0)
        for cand in candidates:
            x1, y1, x2, y2 = cand.bbox_work
            cv2.rectangle(vis, (x1, y1), (x2, y2), (56, 189, 248), 2)
            cv2.putText(
                vis,
                f"R{cand.region_id}",
                (x1 + 4, y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (56, 189, 248),
                1,
                cv2.LINE_AA,
            )
        return vis
