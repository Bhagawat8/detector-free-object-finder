"""1-shot classical reference matcher and unsupervised K-Means + Silhouette product discovery."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .config import DescriptorConfig, MatcherConfig
from .descriptors import RegionDescriptor
from .region_search import CandidateRegion


@dataclass
class ReferencePrototype:
    """Enrolled 1-shot product sample descriptor + optional color/edge template patches."""

    label: str
    descriptor: RegionDescriptor
    edge_patch_u8: np.ndarray | None = None
    bgr_patch_u8: np.ndarray | None = None
    bbox_work_size: tuple[int, int] | None = None


@dataclass
class MatchedInstance:
    """Final labeled instance output from classical CV matching/clustering."""

    instance_id: int
    label: str
    confidence: float
    bbox_orig: tuple[int, int, int, int]
    contour_orig: np.ndarray
    color_score: float
    texture_score: float
    shape_score: float
    lab_ab_med: tuple[float, float]
    circularity: float
    roughness: float


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))


def _bhattacharyya_sim(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.clip(np.sum(np.sqrt(np.maximum(0.0, p) * np.maximum(0.0, q))), 0.0, 1.0))


_ORB_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING)


def _orb_keypoint_similarity(des_a: np.ndarray | None, des_b: np.ndarray | None) -> float:
    """Classical ORB keypoint ratio-test similarity for patterned/printed labels & boxes."""
    if des_a is None or des_b is None or len(des_a) < 8 or len(des_b) < 8:
        return 0.0
    knn = _ORB_MATCHER.knnMatch(des_a, des_b, k=2)
    good = sum(1 for pair in knn if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance)
    return float(min(1.0, good / max(6.0, 0.35 * min(len(des_a), len(des_b)))))


def _compare_descriptors(
    cand: RegionDescriptor,
    proto: RegionDescriptor,
    d_cfg: DescriptorConfig,
    feature_profile: str = "balanced",
) -> tuple[float, float, float, float]:
    """Compare two classical region descriptors -> (total_score, color_s, tex_s, shape_s)."""
    hue_sim = _bhattacharyya_sim(cand.hue_hist, proto.hue_hist)
    ca, cb = cand.lab_ab_med
    pa, pb = proto.lab_ab_med
    da = ca - pa
    db = cb - pb
    lab_dist = math.hypot(da, db)
    lab_sim = math.exp(-lab_dist / 36.0)

    proto_chroma = math.hypot(pa, pb)
    cand_chroma = math.hypot(ca, cb)

    # Low-saturation items (white cartons / gray steel) have noisy hue; lean on LAB + edge structure
    if cand.mean_sat < 0.16 and proto.mean_sat < 0.16:
        color_s = 0.20 * hue_sim + 0.80 * lab_sim
    else:
        # Illumination-shadow chroma direction invariance: shadowed SKUs dim radially along (a*, b*) ray
        if cand_chroma >= 10.0 and proto_chroma >= 10.0 and cand_chroma >= 0.28 * proto_chroma:
            cos_ab = max(0.0, (ca * pa + cb * pb) / (cand_chroma * proto_chroma))
            lab_sim = max(lab_sim, 0.45 * lab_sim + 0.55 * (cos_ab * cos_ab))
            h_p = 0.18 * np.roll(proto.hue_hist, 1) + 0.64 * proto.hue_hist + 0.18 * np.roll(proto.hue_hist, -1)
            hue_sim = max(hue_sim, _bhattacharyya_sim(cand.hue_hist, h_p))
        color_s = 0.45 * hue_sim + 0.55 * lab_sim

    tex_cos = _cosine_sim(cand.texture_vec, proto.texture_vec)
    rough_sim = math.exp(-abs(cand.roughness - proto.roughness) * 1.4)
    tex_s = 0.65 * tex_cos + 0.35 * rough_sim

    shape_diff = float(np.linalg.norm(cand.shape_vec[:3] - proto.shape_vec[:3]))
    edge_cos = _cosine_sim(cand.edge_vec, proto.edge_vec)
    shape_s = 0.70 * math.exp(-shape_diff * 2.0) + 0.30 * edge_cos

    if feature_profile == "shape_texture":
        wc, wt, ws = 0.10, 0.50, 0.40
    elif cand.mean_sat < 0.16 and proto.mean_sat < 0.16:
        wc, wt, ws = 0.25, 0.35, 0.40
    else:
        wc, wt, ws = d_cfg.color_weight, d_cfg.texture_weight, d_cfg.shape_weight

    # Guard against dull metal rails / gray highlights falsely matching vibrant colored prototypes
    if feature_profile != "shape_texture" and proto_chroma >= 14.0 and cand_chroma < min(9.0, proto_chroma * 0.28):
        chroma_gate = max(0.35, cand_chroma / max(1e-3, 0.45 * proto_chroma))
        color_s *= chroma_gate

    w_sum = max(1e-6, wc + wt + ws)
    total = (wc * color_s + wt * tex_s + ws * shape_s) / w_sum

    orb_sim = _orb_keypoint_similarity(cand.orb_descs, proto.orb_descs)
    if orb_sim > 0.22:
        total = max(total, 0.62 * total + 0.38 * orb_sim)

    return float(total), float(color_s), float(tex_s), float(shape_s)


def _nms_instances(instances: list[MatchedInstance], iou_thresh: float) -> list[MatchedInstance]:
    if len(instances) <= 1:
        return instances
    boxes = [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in (i.bbox_orig for i in instances)]
    scores = [float(i.confidence) for i in instances]
    keep = cv2.dnn.NMSBoxes(boxes, scores, 0.01, iou_thresh)
    if len(keep) == 0:
        return []
    kept_idx = sorted(int(k) for k in np.asarray(keep).reshape(-1))
    return [instances[idx] for idx in kept_idx]


def match_one_shot(
    candidates: list[CandidateRegion],
    descriptors: list[RegionDescriptor],
    prototypes: list[ReferencePrototype],
    d_cfg: DescriptorConfig,
    m_cfg: MatcherConfig,
) -> list[MatchedInstance]:
    """Match all candidate regions against 1-shot enrolled reference prototypes."""
    if not candidates or not prototypes:
        return []

    matches: list[MatchedInstance] = []
    for idx, (cand, desc) in enumerate(zip(candidates, descriptors, strict=False), start=1):
        best_proto = None
        best_scores = (-1.0, 0.0, 0.0, 0.0)
        for proto in prototypes:
            scores = _compare_descriptors(desc, proto.descriptor, d_cfg, m_cfg.feature_profile)
            if scores[0] > best_scores[0]:
                best_scores = scores
                best_proto = proto

        total, c_s, t_s, s_s = best_scores
        if best_proto is not None:
            # Soft physical area and aspect consistency checks filter out rail slivers, fruit stickers & background patches
            cand_ar = float(desc.shape_vec[3])
            proto_ar = float(best_proto.descriptor.shape_vec[3])
            if proto_ar > 1e-4 and cand_ar > 0.0:
                scale_ratio = cand_ar / proto_ar
                if scale_ratio < 0.22:
                    total *= 0.62 if scale_ratio < 0.16 else 0.76
                elif scale_ratio > 6.5:
                    total *= 0.72
            cand_aspect = float(desc.shape_vec[2])
            proto_aspect = float(best_proto.descriptor.shape_vec[2])
            if m_cfg.feature_profile != "shape_texture" and proto_aspect >= 0.45 and cand_aspect < 0.28 and s_s < 0.30:
                total *= 0.85
        if best_proto is not None and total >= m_cfg.one_shot_threshold:
            matches.append(
                MatchedInstance(
                    instance_id=idx,
                    label=best_proto.label,
                    confidence=round(total, 3),
                    bbox_orig=cand.bbox_orig,
                    contour_orig=cand.contour_orig,
                    color_score=round(c_s, 3),
                    texture_score=round(t_s, 3),
                    shape_score=round(s_s, 3),
                    lab_ab_med=(round(desc.lab_ab_med[0], 1), round(desc.lab_ab_med[1], 1)),
                    circularity=round(desc.circularity, 3),
                    roughness=round(desc.roughness, 3),
                )
            )
    return _nms_instances(matches, m_cfg.nms_iou_threshold)


def _silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    n = len(X)
    unique = np.unique(labels)
    if len(unique) <= 1 or len(unique) >= n:
        return -1.0
    dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    sil = []
    for i in range(n):
        c = labels[i]
        same = labels == c
        if np.sum(same) > 1:
            a_i = float(np.sum(dists[i, same]) / (np.sum(same) - 1))
        else:
            a_i = 0.0
        b_i = min(
            float(np.mean(dists[i, labels == other]))
            for other in unique
            if other != c
        )
        sil.append((b_i - a_i) / max(1e-6, max(a_i, b_i)))
    return float(np.mean(sil))


def _suggest_semantic_labels(
    cluster_indices: dict[int, list[int]],
    descriptors: list[RegionDescriptor],
    auto_semantic: bool,
) -> dict[int, str]:
    """Assign clean SKU names (or apple/orange heuristic labels when clearly fruit-like)."""
    k = len(cluster_indices)
    generic = {cid: f"SKU-{chr(65 + idx)}" for idx, cid in enumerate(sorted(cluster_indices.keys()))}
    if not auto_semantic or k != 2:
        return generic

    cids = sorted(cluster_indices.keys())
    stats = {}
    for cid in cids:
        ds = [descriptors[i] for i in cluster_indices[cid]]
        med_a = float(np.median([d.lab_ab_med[0] for d in ds]))
        med_b = float(np.median([d.lab_ab_med[1] for d in ds]))
        med_angle = float(np.degrees(np.arctan2(med_b, med_a)))
        med_circ = float(np.median([d.circularity for d in ds]))
        med_rough = float(np.median([d.roughness for d in ds]))
        stats[cid] = (med_a, med_b, med_angle, med_circ, med_rough)

    # Check if both clusters are roughly round/compact produce-like items
    if all(stats[c][3] >= 0.35 for c in cids):
        # In CIELAB: oranges sit strongly toward yellow-orange (angle ~45..85 deg, b* > 22, a* > 6)
        # while apples sit either red (angle < 42 deg, high +a*) or green (a* < 4)
        def orange_likeness(s: tuple[float, float, float, float, float]) -> float:
            ma, mb, ang, _mc, mr = s
            ang_score = 1.0 - min(1.0, abs(ang - 62.0) / 35.0)
            chroma_ok = 1.0 if (mb > 20.0 and ma > 5.0) else -0.5
            return ang_score + chroma_ok + 0.25 * mr

        s0, s1 = orange_likeness(stats[cids[0]]), orange_likeness(stats[cids[1]])
        if max(s0, s1) > 0.75 and abs(s0 - s1) > 0.25:
            orange_cid = cids[0] if s0 > s1 else cids[1]
            apple_cid = cids[1] if orange_cid == cids[0] else cids[0]
            return {apple_cid: "apple", orange_cid: "orange"}

    return generic


def discover_unsupervised(
    candidates: list[CandidateRegion],
    descriptors: list[RegionDescriptor],
    d_cfg: DescriptorConfig,
    m_cfg: MatcherConfig,
) -> list[MatchedInstance]:
    """Group and label all detected foreground objects via classical K-Means without reference labels."""
    n = len(candidates)
    if n == 0:
        return []
    if n == 1:
        desc = descriptors[0]
        return [
            MatchedInstance(
                instance_id=1,
                label="SKU-A",
                confidence=1.0,
                bbox_orig=candidates[0].bbox_orig,
                contour_orig=candidates[0].contour_orig,
                color_score=1.0,
                texture_score=1.0,
                shape_score=1.0,
                lab_ab_med=(round(desc.lab_ab_med[0], 1), round(desc.lab_ab_med[1], 1)),
                circularity=round(desc.circularity, 3),
                roughness=round(desc.roughness, 3),
            )
        ]

    # Build weighted feature matrix across color, texture (LBP + explicit roughness), edge, and shape
    if m_cfg.feature_profile == "shape_texture":
        wc, wl, wr, ws = 0.04, 0.20, 0.56, 0.20
    else:
        wc, wl, wr, ws = d_cfg.color_weight, d_cfg.texture_weight * 0.65, d_cfg.texture_weight * 0.35, d_cfg.shape_weight

    rough_arr = np.array([[d.roughness, d.texture_vec[-1]] for d in descriptors], dtype=np.float32)
    r_mean = rough_arr.mean(axis=0, keepdims=True)
    r_std = np.maximum(0.08, rough_arr.std(axis=0, keepdims=True))
    rough_z = (rough_arr - r_mean) / r_std

    feats = []
    for idx_d, desc in enumerate(descriptors):
        c_norm = desc.color_vec / max(1e-6, float(np.linalg.norm(desc.color_vec)))
        lbp_part = desc.texture_vec[:-2]
        l_norm = lbp_part / max(1e-6, float(np.linalg.norm(lbp_part)))
        s_combined = np.concatenate([desc.shape_vec, desc.edge_vec * 0.8])
        s_norm = s_combined / max(1e-6, float(np.linalg.norm(s_combined)))
        vec = np.concatenate(
            [
                c_norm * math.sqrt(max(0.005, wc)),
                l_norm * math.sqrt(max(0.005, wl)),
                rough_z[idx_d] * math.sqrt(max(0.005, wr)),
                s_norm * math.sqrt(max(0.005, ws)),
            ]
        ).astype(np.float32)
        feats.append(vec)
    X = np.vstack(feats)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    if m_cfg.expected_classes is not None and 1 <= m_cfg.expected_classes <= n:
        best_k = int(m_cfg.expected_classes)
        _compact, best_labels, best_centers = cv2.kmeans(X, best_k, None, criteria, 15, cv2.KMEANS_PP_CENTERS)
    else:
        best_k = 1
        best_sil = -1.0
        best_labels = np.zeros((n, 1), dtype=np.int32)
        best_centers = np.mean(X, axis=0, keepdims=True)
        for k in range(2, min(5, n) + 1):
            _c, lbls, ctrs = cv2.kmeans(X, k, None, criteria, 12, cv2.KMEANS_PP_CENTERS)
            sil = _silhouette_score(X, lbls.reshape(-1))
            if sil > best_sil and sil > 0.18:
                best_sil = sil
                best_k = k
                best_labels = lbls
                best_centers = ctrs

    lbl_flat = best_labels.reshape(-1)
    cluster_indices: dict[int, list[int]] = {}
    for idx, cid in enumerate(lbl_flat):
        cluster_indices.setdefault(int(cid), []).append(idx)

    label_names = _suggest_semantic_labels(cluster_indices, descriptors, m_cfg.auto_semantic_hints)

    # Build representative prototype per cluster to report interpretable scores
    cluster_protos: dict[int, RegionDescriptor] = {}
    for cid, idxs in cluster_indices.items():
        # Choose medoid region closest to cluster center as clean representative
        medoid_i = min(idxs, key=lambda i: float(np.linalg.norm(X[i] - best_centers[cid])))
        cluster_protos[cid] = descriptors[medoid_i]

    results: list[MatchedInstance] = []
    for idx, (cand, desc, cid) in enumerate(zip(candidates, descriptors, lbl_flat, strict=False), start=1):
        cid_int = int(cid)
        _tot, c_s, t_s, s_s = _compare_descriptors(desc, cluster_protos[cid_int], d_cfg, m_cfg.feature_profile)
        d_own = float(np.linalg.norm(X[idx - 1] - best_centers[cid_int]))
        other_dists = [
            float(np.linalg.norm(X[idx - 1] - best_centers[oc]))
            for oc in cluster_indices.keys()
            if oc != cid_int
        ]
        if other_dists:
            d_other = min(other_dists)
            margin_conf = float(np.clip(d_other / max(1e-6, d_own + d_other), 0.5, 0.99))
        else:
            margin_conf = 0.95

        results.append(
            MatchedInstance(
                instance_id=idx,
                label=label_names[cid_int],
                confidence=round(margin_conf, 3),
                bbox_orig=cand.bbox_orig,
                contour_orig=cand.contour_orig,
                color_score=round(c_s, 3),
                texture_score=round(t_s, 3),
                shape_score=round(s_s, 3),
                lab_ab_med=(round(desc.lab_ab_med[0], 1), round(desc.lab_ab_med[1], 1)),
                circularity=round(desc.circularity, 3),
                roughness=round(desc.roughness, 3),
            )
        )

    return _nms_instances(results, m_cfg.nms_iou_threshold)
