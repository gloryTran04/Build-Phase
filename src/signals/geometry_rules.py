"""Signal Stream 2: Batch-Adaptive Universal Geometric, Perspective & Attribute Consistency Rules."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from src.config import VEHICLE_GROUP, VULNERABLE_ROAD_USERS
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction, SuspectRegion


def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    inter = intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = box_area(box_a) + box_area(box_b) - inter
    return inter / max(union, 1e-6)


def compute_ioa(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection over Smaller Area (containment ratio in [0, 1])."""
    inter = intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    min_area = min(box_area(box_a), box_area(box_b))
    return inter / max(min_area, 1e-6)


# Fallback bounds used ONLY when inspecting a single isolated frame (batch_stats=None)
PERSPECTIVE_BOUNDS: dict[str, tuple[float, float, float]] = {
    "car": (315.0, 0.72, 2.65),
    "truck": (305.0, 0.65, 2.95),
    "bus": (305.0, 0.65, 3.10),
    "train": (290.0, 0.60, 4.00),
    "pedestrian": (320.0, 0.20, 0.88),
    "rider": (320.0, 0.22, 0.95),
    "motorcycle": (325.0, 0.42, 1.65),
    "bicycle": (325.0, 0.42, 1.65),
}


@dataclass
class ClassGeometryDistribution:
    """Self-calibrated robust geometry profile for one category in a batch."""

    sample_count: int
    log_ar_median: float
    log_ar_sigma: float
    log_area_median: float
    log_area_sigma: float
    y2_median: float
    y2_sigma: float
    has_perspective_line: bool = False
    persp_slope: float = 0.0
    persp_intercept: float = 0.0
    resid_median: float = 0.0
    resid_sigma: float = 0.25


@dataclass
class BatchGeometryStats:
    """Dataset-agnostic batch context learned dynamically from input frames."""

    has_occluded_attr: bool
    has_truncated_attr: bool
    is_fixed_ground_camera: bool
    elevated_classes: set[str] = field(default_factory=set)
    class_stats: dict[str, ClassGeometryDistribution] = field(default_factory=dict)


def _robust_med_sigma(values: np.ndarray, floor: float) -> tuple[float, float]:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    sigma = max(1.4826 * mad, floor)
    return med, sigma


def _parse_bool_or_auto(val: Any, auto_detected: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"true", "yes", "1", "on"}:
            return True
        if low in {"false", "no", "0", "off"}:
            return False
    return auto_detected


def _resolve_overlap_groups(guideline_cfg: dict[str, Any]) -> dict[str, int]:
    groups = guideline_cfg.get("same_class_overlap_groups")
    if groups is None:
        groups = [sorted(VEHICLE_GROUP)]
    group_map: dict[str, int] = {}
    for g_idx, grp in enumerate(groups):
        for cat in grp:
            group_map[str(cat)] = g_idx
    return group_map


def _compute_mask_union_coverage(
    target: BBoxAnnotation,
    occluders: list[BBoxAnnotation],
) -> tuple[float, int | None, float]:
    """Compute exact union fraction of `target` covered by `occluders` without double-counting."""
    if not occluders or target.area <= 0.0:
        return 0.0, None, 0.0

    tx1, ty1, tx2, ty2 = target.bbox
    tw = max(tx2 - tx1, 1e-6)
    th = max(ty2 - ty1, 1e-6)
    # Cap raster resolution at 200x200 so 4K boxes run in <0.05ms with bounded memory
    gw = min(200, max(24, int(math.ceil(tw))))
    gh = min(200, max(24, int(math.ceil(th))))
    mask = np.zeros((gh, gw), dtype=np.uint8)

    best_fg_id: int | None = None
    best_single_cov = 0.0
    target_area = max(box_area(target.bbox), 1.0)

    for ob in occluders:
        inter = intersection_area(target.bbox, ob.bbox)
        if inter <= 0.0:
            continue
        single_cov = inter / target_area
        if single_cov > best_single_cov:
            best_single_cov = single_cov
            best_fg_id = ob.ann_id

        ix1 = max(tx1, ob.bbox[0])
        iy1 = max(ty1, ob.bbox[1])
        ix2 = min(tx2, ob.bbox[2])
        iy2 = min(ty2, ob.bbox[3])
        gx1 = max(0, min(gw, int(math.floor((ix1 - tx1) / tw * gw))))
        gy1 = max(0, min(gh, int(math.floor((iy1 - ty1) / th * gh))))
        gx2 = max(0, min(gw, int(math.ceil((ix2 - tx1) / tw * gw))))
        gy2 = max(0, min(gh, int(math.ceil((iy2 - ty1) / th * gh))))
        if gx2 > gx1 and gy2 > gy1:
            mask[gy1:gy2, gx1:gx2] = 1

    union_cov = float(mask.mean())
    return union_cov, best_fg_id, best_single_cov


def build_batch_geometry_stats(
    frames: list[FrameRecord],
    config: dict[str, Any],
) -> BatchGeometryStats:
    """Learn schema capabilities, camera perspective mode, and robust class bounds from a batch."""
    sig_cfg = config.get("signals", {})
    guide_cfg = sig_cfg.get("geometry_guideline", {})
    min_samples = int(guide_cfg.get("min_samples_per_class", 20))

    auto_occ = any(ann.occluded for f in frames for ann in f.annotations)
    auto_trunc = any(ann.truncated for f in frames for ann in f.annotations)
    has_occluded = _parse_bool_or_auto(guide_cfg.get("check_occluded", "auto"), auto_occ)
    has_truncated = _parse_bool_or_auto(guide_cfg.get("check_truncated", "auto"), auto_trunc)

    # Group normalized geometry observations per category
    # Tuple: (log_ar, log_area, yc_norm, y2_norm, log_h, is_clean)
    per_cat: dict[str, list[tuple[float, float, float, float, float, bool]]] = defaultdict(list)
    aspect_buckets: Counter[float] = Counter()

    for frame in frames:
        fw = float(max(frame.width, 1))
        fh = float(max(frame.height, 1))
        aspect_buckets[round(fw / fh, 2)] += 1
        img_area = fw * fh
        for ann in frame.annotations:
            w = ann.width
            h = ann.height
            if w <= 1.0 or h <= 1.0:
                continue
            yc_norm = 0.5 * (ann.bbox[1] + ann.bbox[3]) / fh
            y2_norm = ann.bbox[3] / fh
            h_norm = h / fh
            log_ar = math.log(w / h)
            log_area = math.log(max((w * h) / img_area, 1e-7))
            log_h = math.log(max(h_norm, 1e-6))
            is_clean = (not ann.truncated) and (not ann.occluded)
            per_cat[ann.category].append((log_ar, log_area, yc_norm, y2_norm, log_h, is_clean))

    # Auto-detect overhead / elevated classes (median centroid high in frame & non-ground depth sign)
    elevated_classes: set[str] = set()
    grounded_rhos: list[tuple[int, float]] = []

    for cat, rows in per_cat.items():
        arr = np.array(rows, dtype=np.float64)
        yc_vals = arr[:, 2]
        y2_vals = arr[:, 3]
        log_h_vals = arr[:, 4]
        valid_corr = np.exp(log_h_vals) >= 0.02

        rho = 0.0
        if (
            valid_corr.sum() >= 15
            and float(np.std(y2_vals[valid_corr])) > 1e-6
            and float(np.std(log_h_vals[valid_corr])) > 1e-6
        ):
            stat = float(spearmanr(y2_vals[valid_corr], log_h_vals[valid_corr]).statistic)
            rho = 0.0 if math.isnan(stat) else stat

        if len(rows) >= 10:
            med_yc = float(np.median(yc_vals))
            med_y2 = float(np.median(y2_vals))
            if med_yc < 0.42 or (med_y2 < 0.45 and rho <= 0.15):
                elevated_classes.add(cat)
                continue

        if len(rows) >= min_samples:
            grounded_rhos.append((len(rows), rho))

    # Determine camera perspective mode
    cam_mode = str(guide_cfg.get("camera_mode", "auto")).strip().lower()
    if cam_mode == "fixed_ground":
        is_fixed_ground = True
    elif cam_mode == "free_angle":
        is_fixed_ground = False
    else:
        n_frames = len(frames)
        top_ar_share = (aspect_buckets.most_common(1)[0][1] / max(n_frames, 1)) if aspect_buckets else 0.0
        if n_frames >= 25 and top_ar_share >= 0.88 and grounded_rhos:
            # Largest non-elevated grounded class shows positive ground-plane perspective correlation
            grounded_rhos.sort(key=lambda x: x[0], reverse=True)
            is_fixed_ground = grounded_rhos[0][1] >= 0.28
        else:
            is_fixed_ground = False

    # Fit per-class robust distributions (prefer clean non-truncated/non-occluded samples)
    class_stats: dict[str, ClassGeometryDistribution] = {}
    for cat, rows in per_cat.items():
        if len(rows) < min_samples:
            continue
        arr = np.array(rows, dtype=np.float64)
        clean_mask = arr[:, 5] > 0.5
        fit_arr = arr[clean_mask] if clean_mask.sum() >= min_samples else arr

        log_ar_med, log_ar_sig = _robust_med_sigma(fit_arr[:, 0], floor=0.14)
        log_area_med, log_area_sig = _robust_med_sigma(fit_arr[:, 1], floor=0.35)
        y2_med, y2_sig = _robust_med_sigma(fit_arr[:, 3], floor=0.05)

        dist = ClassGeometryDistribution(
            sample_count=int(len(fit_arr)),
            log_ar_median=log_ar_med,
            log_ar_sigma=log_ar_sig,
            log_area_median=log_area_med,
            log_area_sigma=log_area_sig,
            y2_median=y2_med,
            y2_sigma=y2_sig,
        )

        if is_fixed_ground and cat not in elevated_classes and len(fit_arr) >= min_samples:
            y2_fit = fit_arr[:, 3]
            log_h_fit = fit_arr[:, 4]
            inlier = np.abs(y2_fit - y2_med) <= 2.5 * y2_sig
            if inlier.sum() >= max(12, min_samples // 2) and float(np.std(y2_fit[inlier])) > 1e-3:
                slope, intercept = np.polyfit(y2_fit[inlier], log_h_fit[inlier], 1)
                if slope > 0.2:
                    resid = log_h_fit - (float(slope) * y2_fit + float(intercept))
                    r_med, r_sig = _robust_med_sigma(resid, floor=0.25)
                    dist.has_perspective_line = True
                    dist.persp_slope = float(slope)
                    dist.persp_intercept = float(intercept)
                    dist.resid_median = r_med
                    dist.resid_sigma = r_sig

        class_stats[cat] = dist

    return BatchGeometryStats(
        has_occluded_attr=has_occluded,
        has_truncated_attr=has_truncated,
        is_fixed_ground_camera=is_fixed_ground,
        elevated_classes=elevated_classes,
        class_stats=class_stats,
    )


def _has_same_class_detector_confirm(
    ann: BBoxAnnotation,
    predictions: list[ModelPrediction],
    min_iou: float,
    min_conf: float,
) -> bool:
    """Return True if a detector prediction of the same class confirms this box location."""
    for pred in predictions:
        if (
            pred.category == ann.category
            and pred.confidence >= min_conf
            and compute_iou(ann.bbox, pred.bbox) >= min_iou
        ):
            return True
    return False


def evaluate_geometry_and_attribute_rules(
    frame: FrameRecord,
    config: dict[str, Any],
    batch_stats: BatchGeometryStats | None = None,
) -> tuple[dict[str, float], list[SuspectRegion]]:
    """Check geometric, perspective, duplicate, occlusion, and truncation consistency."""
    sig_cfg = config["signals"]
    guide_cfg = sig_cfg.get("geometry_guideline", {})

    occ_thresh = float(sig_cfg.get("occlusion_overlap_ratio", 0.32))
    dup_thresh = float(sig_cfg.get("duplicate_iou_threshold", 0.72))
    ioa_thresh = float(guide_cfg.get("duplicate_ioa_threshold", 0.90))
    ioa_min_iou = float(guide_cfg.get("duplicate_ioa_min_iou", 0.62))
    robust_z_thresh = float(guide_cfg.get("robust_z_threshold", 3.5))
    persp_check_area = bool(guide_cfg.get("perspective_check_area", False))
    persp_ar_min = float(guide_cfg.get("perspective_extreme_ar_min", 0.12))
    persp_ar_max = float(guide_cfg.get("perspective_extreme_ar_max", 8.5))
    persp_sky_max_y2 = float(guide_cfg.get("perspective_sky_max_y2_norm", 0.38))
    persp_sky_min_z = float(guide_cfg.get("perspective_sky_min_joint_z", 5.0))
    persp_veto_iou = float(guide_cfg.get("perspective_detector_veto_iou", 0.45))
    persp_veto_conf = float(guide_cfg.get("perspective_detector_veto_conf", 0.45))
    ignore_top_edge = bool(guide_cfg.get("truncation_ignore_top_edge", True))
    trunc_edges_raw = guide_cfg.get("trunc_edges")
    active_trunc_edges = set(str(e) for e in trunc_edges_raw) if trunc_edges_raw is not None else (
        {"left", "right", "bottom"} if ignore_top_edge else {"left", "right", "bottom", "top"}
    )
    trunc_ignore_elevated = bool(guide_cfg.get("truncation_ignore_elevated", True))
    min_contact_ratio = float(guide_cfg.get("truncation_min_contact_ratio", 0.055))
    side_ar_ratio_max = float(guide_cfg.get("truncation_side_ar_ratio_max", 0.88))
    occ_single_min_u = max(occ_thresh, float(guide_cfg.get("occ_single_min_union_cov", 0.60)))
    occ_single_min_c = float(guide_cfg.get("occ_single_min_core_cov", 0.50))
    occ_require_larger_fg = bool(guide_cfg.get("occ_single_require_larger_fg", True))
    occ_ignore_same_vru = bool(guide_cfg.get("occ_ignore_same_class_vru", True))
    occ_min_area_ratio = float(guide_cfg.get("occ_min_target_area_ratio", 0.0016))
    occ_max_annotate_ratio = float(guide_cfg.get("occ_max_annotate_ratio", 0.80))
    occ_exempt_over_80 = bool(guide_cfg.get("occ_exempt_over_80", False))
    occ_veto_iou = float(guide_cfg.get("occ_visible_detector_veto_iou", 0.65))
    occ_veto_conf = float(guide_cfg.get("occ_visible_detector_veto_conf", 0.55))
    occ_risk_base = float(guide_cfg.get("occ_risk_base", 10.0))
    trunc_risk_base = float(guide_cfg.get("trunc_risk_base", 8.0))
    group_map = _resolve_overlap_groups(guide_cfg)
    enabled_checks = sig_cfg.get("enabled_checks") or {}
    allowed_classes_cfg = sig_cfg.get("allowed_classes")
    allowed_set = {str(c) for c in allowed_classes_cfg} if allowed_classes_cfg else None
    g_min_px = float(sig_cfg.get("guideline_min_box_px", 0.0))
    g_min_px_by_cls = {str(k): float(v) for k, v in (sig_cfg.get("guideline_min_box_px_by_class") or {}).items()}

    fw = float(max(frame.width, 1))
    fh = float(max(frame.height, 1))
    img_area = fw * fh

    if batch_stats is not None:
        check_occ = batch_stats.has_occluded_attr and (guide_cfg.get("check_occluded", True) is not False)
        check_trunc = batch_stats.has_truncated_attr and (guide_cfg.get("check_truncated", True) is not False)
        fixed_ground = batch_stats.is_fixed_ground_camera
        elevated_classes = batch_stats.elevated_classes
        edge_margin = max(1.0, float(guide_cfg.get("edge_truncation_margin_ratio", 0.0014)) * min(fw, fh))
        min_trunc_area = max(12000.0, float(guide_cfg.get("min_truncation_area_ratio", 0.013)) * img_area)
    else:
        check_occ = _parse_bool_or_auto(guide_cfg.get("check_occluded", True), True)
        check_trunc = _parse_bool_or_auto(guide_cfg.get("check_truncated", True), True)
        fixed_ground = str(guide_cfg.get("camera_mode", "fixed_ground")).lower() != "free_angle"
        elevated_classes = set()
        edge_margin = float(sig_cfg.get("edge_truncation_margin_px", 4.0))
        min_trunc_area = 250.0

    check_occ = check_occ and bool(enabled_checks.get("OCCLUSION_CONFLICT", True))
    check_trunc = check_trunc and bool(enabled_checks.get("TRUNCATION_CONFLICT", True))
    check_dup = bool(enabled_checks.get("DUPLICATE_BOX", True))
    check_persp = bool(enabled_checks.get("PERSPECTIVE_OUTLIER", True))
    check_scope = bool(enabled_checks.get("OUT_OF_SCOPE_CLASS", True)) and (allowed_set is not None)
    res_scale = img_area / (1280.0 * 720.0)

    anns = frame.annotations
    reasons: list[SuspectRegion] = []

    n_occ_conflict = 0
    n_trunc_conflict = 0
    n_duplicate = 0
    n_perspective_outlier = 0
    n_scope_violation = 0
    max_occ_ratio_unflagged = 0.0
    max_dup_iou = 0.0

    for i, ann_a in enumerate(anns):
        area_a = max(box_area(ann_a.bbox), 1.0)
        w_a = ann_a.width
        h_a = ann_a.height
        req_px = g_min_px_by_cls.get(ann_a.category, g_min_px)
        meets_size_guideline = (req_px <= 0.0) or (area_a >= (req_px * req_px) * res_scale)

        if check_scope and ann_a.category not in allowed_set:
            n_scope_violation += 1
            reasons.append(
                SuspectRegion(
                    issue_type="OUT_OF_SCOPE_CLASS",
                    severity="HIGH",
                    risk_contribution=22.0,
                    bbox_hint=ann_a.bbox,
                    annotation_id=ann_a.ann_id,
                    target_class=ann_a.category,
                    pattern_key=f"OUT_OF_SCOPE_CLASS:{ann_a.category}",
                    message_vi=(
                        f"Box #{ann_a.ann_id} gán lớp '{ann_a.category}' không nằm trong danh sách Taxonomy của Guideline"
                    ),
                )
            )

        # 1. Border truncation consistency (relative margin + contact length + side clipping check)
        if check_trunc and meets_size_guideline:
            touch_left = ("left" in active_trunc_edges) and (ann_a.bbox[0] <= edge_margin)
            touch_right = ("right" in active_trunc_edges) and (ann_a.bbox[2] >= fw - edge_margin)
            touch_top = ("top" in active_trunc_edges) and (ann_a.bbox[1] <= edge_margin)
            touch_bottom = ("bottom" in active_trunc_edges) and (ann_a.bbox[3] >= fh - edge_margin)

            if batch_stats is not None:
                touches_border = touch_left or touch_right or touch_top or touch_bottom
                contact_len = max(
                    h_a if (touch_left or touch_right) else 0.0,
                    w_a if (touch_bottom or touch_top) else 0.0,
                )
                trunc_valid = (
                    touches_border
                    and (not ann_a.truncated)
                    and (area_a > min_trunc_area)
                    and (contact_len >= min_contact_ratio * min(fw, fh))
                    and not (trunc_ignore_elevated and ann_a.category in elevated_classes)
                )
                if (
                    trunc_valid
                    and (touch_left or touch_right)
                    and (not touch_bottom)
                    and (ann_a.category in batch_stats.class_stats)
                ):
                    expected_ar = math.exp(batch_stats.class_stats[ann_a.category].log_ar_median)
                    actual_ar = w_a / max(h_a, 1.0)
                    if actual_ar > expected_ar * side_ar_ratio_max:
                        trunc_valid = False
            else:
                touches_border = touch_left or touch_right or touch_top or touch_bottom
                trunc_valid = touches_border and (not ann_a.truncated) and (area_a > min_trunc_area)

            if trunc_valid:
                n_trunc_conflict += 1
                reasons.append(
                    SuspectRegion(
                        issue_type="TRUNCATION_CONFLICT",
                        severity="LOW",
                        risk_contribution=trunc_risk_base,
                        bbox_hint=ann_a.bbox,
                        annotation_id=ann_a.ann_id,
                        target_class=ann_a.category,
                        pattern_key=f"TRUNCATION_CONFLICT:{ann_a.category}",
                        message_vi=(
                            f"Box #{ann_a.ann_id} ('{ann_a.category}') chạm sát mép khung hình "
                            f"nhưng đang để cờ truncated = False"
                        ),
                    )
                )

        # 2. Perspective & Statistical Geometry Outlier check
        if check_persp and meets_size_guideline and batch_stats is not None:
            if w_a > 1.0 and h_a > 1.0:
                dist = batch_stats.class_stats.get(ann_a.category)
                is_outlier = False
                is_high_sev = False
                detail = ""
                ar = w_a / h_a
                det_confirmed = _has_same_class_detector_confirm(
                    ann_a, frame.predictions, persp_veto_iou, persp_veto_conf
                )

                if (not ann_a.truncated and not ann_a.occluded) and (ar < persp_ar_min or ar > persp_ar_max):
                    if not det_confirmed:
                        is_outlier = True
                        detail = f"tỉ lệ rộng/cao cực đoan ({ar:.2f})"
                elif (
                    persp_check_area
                    and dist is not None
                    and (not ann_a.truncated and not ann_a.occluded)
                ):
                    log_area = math.log(max((w_a * h_a) / img_area, 1e-7))
                    z_area = abs(log_area - dist.log_area_median) / dist.log_area_sigma
                    if z_area > robust_z_thresh and not det_confirmed:
                        is_outlier = True
                        detail = f"diện tích bất thường so với batch (|z|={z_area:.1f})"

                if (
                    not is_outlier
                    and fixed_ground
                    and dist is not None
                    and dist.has_perspective_line
                    and ann_a.category not in elevated_classes
                    and not det_confirmed
                ):
                    y2_norm = ann_a.bbox[3] / fh
                    log_h = math.log(max(h_a / fh, 1e-6))
                    pred_log_h = dist.persp_slope * y2_norm + dist.persp_intercept
                    z_resid = (log_h - pred_log_h - dist.resid_median) / dist.resid_sigma
                    y2_z = (y2_norm - dist.y2_median) / dist.y2_sigma
                    joint_sky_z = -y2_z + z_resid
                    if (
                        y2_norm < persp_sky_max_y2
                        and y2_z <= -2.0
                        and z_resid >= 2.0
                        and joint_sky_z >= persp_sky_min_z
                    ):
                        is_outlier = True
                        is_high_sev = True
                        detail = (
                            f"nằm cao trên đường chân trời nhưng quá lớn "
                            f"(y2={ann_a.bbox[3]:.0f}px, joint_z={joint_sky_z:.1f})"
                        )

                if is_outlier:
                    n_perspective_outlier += 1
                    reasons.append(
                        SuspectRegion(
                            issue_type="PERSPECTIVE_OUTLIER",
                            severity="HIGH" if is_high_sev else "MEDIUM",
                            risk_contribution=22.0 if is_high_sev else 13.0,
                            bbox_hint=ann_a.bbox,
                            annotation_id=ann_a.ann_id,
                            target_class=ann_a.category,
                            pattern_key=f"PERSPECTIVE_OUTLIER:{ann_a.category}",
                            message_vi=(
                                f"Box #{ann_a.ann_id} ('{ann_a.category}') bất thường hình học/phối cảnh: {detail}"
                            ),
                        )
                    )
        elif check_persp and meets_size_guideline and ann_a.category in PERSPECTIVE_BOUNDS:
            # Backward-compatible isolated single-frame heuristic
            min_y2, min_ar, max_ar = PERSPECTIVE_BOUNDS[ann_a.category]
            scaled_min_y2 = min_y2 * (fh / 720.0)
            ar = w_a / max(h_a, 1.0)
            floating_high = ann_a.bbox[3] < scaled_min_y2 and h_a > (36.0 * fh / 720.0)
            bad_aspect = (ar < min_ar or ar > max_ar) and not ann_a.truncated and not ann_a.occluded
            if (floating_high or bad_aspect) and not _has_same_class_detector_confirm(
                ann_a, frame.predictions, persp_veto_iou, persp_veto_conf
            ):
                n_perspective_outlier += 1
                detail = (
                    f"nằm lơ lửng phía trên đường chân trời (y2={ann_a.bbox[3]:.0f}px)"
                    if floating_high
                    else f"tỉ lệ rộng/cao bất thường ({ar:.2f})"
                )
                reasons.append(
                    SuspectRegion(
                        issue_type="PERSPECTIVE_OUTLIER",
                        severity="HIGH" if floating_high else "MEDIUM",
                        risk_contribution=22.0 if floating_high else 13.0,
                        bbox_hint=ann_a.bbox,
                        annotation_id=ann_a.ann_id,
                        target_class=ann_a.category,
                        pattern_key=f"PERSPECTIVE_OUTLIER:{ann_a.category}",
                        message_vi=(
                            f"Box #{ann_a.ann_id} ('{ann_a.category}') bất thường phối cảnh camera: {detail}"
                        ),
                    )
                )

        # 3. Pairwise checks: Duplicate boxes (IoU + same-class IoA) & Occlusion candidates
        occluders: list[BBoxAnnotation] = []
        grp_a = group_map.get(ann_a.category)
        depth_gap_px = max(2.0, 0.005 * fh) if batch_stats is not None else 4.0

        for j, ann_b in enumerate(anns):
            if i == j:
                continue
            iou = compute_iou(ann_a.bbox, ann_b.bbox)
            same_cls = ann_a.category == ann_b.category
            grp_b = group_map.get(ann_b.category)
            same_or_group = same_cls or (grp_a is not None and grp_a == grp_b)

            if check_dup and meets_size_guideline and j > i:
                ioa = compute_ioa(ann_a.bbox, ann_b.bbox) if same_cls else 0.0
                is_dup_iou = iou >= dup_thresh and same_or_group
                is_dup_ioa = same_cls and ioa >= ioa_thresh and iou >= ioa_min_iou
                if is_dup_iou or is_dup_ioa:
                    n_duplicate += 1
                    dup_metric = max(iou, ioa)
                    max_dup_iou = max(max_dup_iou, dup_metric)
                    kind_txt = f"IoU = {iou:.2f}" if is_dup_iou else f"lồng nhau IoA = {ioa:.2f}, IoU = {iou:.2f}"
                    reasons.append(
                        SuspectRegion(
                            issue_type="DUPLICATE_BOX",
                            severity="HIGH",
                            risk_contribution=24.0,
                            bbox_hint=ann_b.bbox,
                            annotation_id=ann_b.ann_id,
                            target_class=ann_b.category,
                            pattern_key=f"DUPLICATE_BOX:{ann_b.category}",
                            message_vi=(
                                f"Nghi vẽ đúp Box #{ann_b.ann_id} trùng với Box #{ann_a.ann_id} "
                                f"('{ann_b.category}', {kind_txt})"
                            ),
                        )
                    )

            # Foreground occluder candidates for Mask Union (must overlap target)
            if check_occ and iou > 0.0 and iou < dup_thresh and (ann_a.category not in elevated_classes):
                # Rider/pedestrian straddling a bike is not occluded by that bike
                if ann_a.category in {"rider", "pedestrian"} and ann_b.category in {"bicycle", "motorcycle"}:
                    continue
                if occ_ignore_same_vru and ann_a.category in VULNERABLE_ROAD_USERS and ann_b.category == ann_a.category:
                    continue
                if fixed_ground:
                    if ann_b.category in elevated_classes:
                        continue
                    if ann_b.bbox[3] >= ann_a.bbox[3] + depth_gap_px:
                        occluders.append(ann_b)
                else:
                    # Free-angle fallback when dataset uses explicit occlusion flags: only larger box covering smaller box
                    if box_area(ann_b.bbox) > area_a * 1.15:
                        occluders.append(ann_b)

        # 4. Occlusion flag consistency via multi-box Mask Union + 80% Core-Box + Detector Visible-Body Veto
        occ_area_ok = (batch_stats is None) or (area_a >= occ_min_area_ratio * img_area)
        if check_occ and meets_size_guideline and not ann_a.occluded and occluders and occ_area_ok:
            union_cov, best_fg_id, _ = _compute_mask_union_coverage(ann_a, occluders)
            if len(occluders) == 1:
                # Single-box overlap must penetrate the 80% central body core, not just graze empty 2D box corners
                cx1 = ann_a.bbox[0] + 0.10 * w_a
                cy1 = ann_a.bbox[1] + 0.10 * h_a
                cx2 = ann_a.bbox[2] - 0.10 * w_a
                cy2 = ann_a.bbox[3] - 0.10 * h_a
                core_area = max((cx2 - cx1) * (cy2 - cy1), 1.0)
                core_cov = intersection_area([cx1, cy1, cx2, cy2], occluders[0].bbox) / core_area
                fg_area_ok = (not occ_require_larger_fg) or (box_area(occluders[0].bbox) >= 0.90 * area_a)
                occ_triggered = (
                    union_cov >= occ_single_min_u
                    and core_cov >= occ_single_min_c
                    and fg_area_ok
                )
            else:
                occ_triggered = union_cov >= occ_thresh

            if occ_triggered and frame.predictions:
                has_intact_pred = any(
                    p.category == ann_a.category
                    and p.confidence >= occ_veto_conf
                    and compute_iou(ann_a.bbox, p.bbox) >= occ_veto_iou
                    for p in frame.predictions
                )
                if has_intact_pred:
                    occ_triggered = False

            if occ_triggered and occ_exempt_over_80 and union_cov > occ_max_annotate_ratio:
                occ_triggered = False

            if occ_triggered and best_fg_id is not None:
                n_occ_conflict += 1
                max_occ_ratio_unflagged = max(max_occ_ratio_unflagged, union_cov)
                fg_text = (
                    f"bởi {len(occluders)} box (chính: Box #{best_fg_id})"
                    if len(occluders) > 1
                    else f"bởi Box #{best_fg_id}"
                )
                reasons.append(
                    SuspectRegion(
                        issue_type="OCCLUSION_CONFLICT",
                        severity="MEDIUM" if union_cov >= 0.75 else "LOW",
                        risk_contribution=round(occ_risk_base + 8.0 * min(1.0, union_cov), 2),
                        bbox_hint=ann_a.bbox,
                        annotation_id=ann_a.ann_id,
                        target_class=ann_a.category,
                        pattern_key=f"OCCLUSION_CONFLICT:{ann_a.category}",
                        message_vi=(
                            f"Box #{ann_a.ann_id} ('{ann_a.category}') bị che khuất {union_cov * 100:.0f}% "
                            f"{fg_text} nhưng đang để cờ occluded = False"
                        ),
                    )
                )

    features = {
        "geom_occ_conflict_count": float(n_occ_conflict),
        "geom_trunc_conflict_count": float(n_trunc_conflict),
        "geom_duplicate_count": float(n_duplicate),
        "geom_perspective_outlier_count": float(n_perspective_outlier),
        "geom_max_unflagged_occ_ratio": float(max_occ_ratio_unflagged),
        "geom_max_dup_iou": float(max_dup_iou),
        "geom_total_rule_violations": float(
            n_occ_conflict + n_trunc_conflict + n_duplicate + n_perspective_outlier + n_scope_violation
        ),
    }
    return features, reasons
