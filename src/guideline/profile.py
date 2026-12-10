"""Configurable 2D Bounding Box Guideline Profile and config synchronization helpers."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

DEFAULT_ALLOWED_CLASSES: list[str] = [
    "car",
    "traffic sign",
    "traffic light",
    "pedestrian",
    "truck",
    "bus",
]

DEFAULT_ENABLED_CHECKS: dict[str, bool] = {
    "MISSING_OBJECT": True,
    "CLASS_CONFUSION": True,
    "BOUNDARY_MISMATCH": True,
    "OCCLUSION_CONFLICT": True,
    "TRUNCATION_CONFLICT": True,
    "DUPLICATE_BOX": True,
    "OUT_OF_SCOPE_CLASS": True,
    "PERSPECTIVE_OUTLIER": True,
    "GHOST_BOX": False,
}

DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "completeness": 1.35,
    "taxonomy": 1.15,
    "geometry": 1.10,
    "attributes": 1.00,
    "safety_vru_mult": 1.50,
    "low_vis_boost": 1.15,
}


@dataclass
class GuidelineProfile:
    """Dataset-agnostic 2D Bounding Box QC Guideline configuration."""

    name: str = "Guideline V1 (Cân bằng)"
    description: str = ""

    # 1. Taxonomy scope (no rigid cross-class semantic redefinitions)
    allowed_classes: list[str] = field(default_factory=lambda: list(DEFAULT_ALLOWED_CLASSES))

    # 2. Enabled defect checks
    enabled_checks: dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_ENABLED_CHECKS))

    # 3. Minimum object size guideline (px at 720p; 0.0 = check all sizes)
    min_box_px: float = 24.0
    min_box_px_by_class: dict[str, float] = field(default_factory=dict)

    # 4. Bounding box tightness & duplicate thresholds
    good_boundary_iou: float = 0.58
    boundary_sym4_min: float = 0.10
    boundary_min_conf: float = 0.62
    duplicate_iou_threshold: float = 0.72

    # 5. Occlusion rules
    check_occluded: bool = True
    occ_min_overlap_ratio: float = 0.35
    occ_max_annotate_ratio: float = 0.80
    occ_exempt_over_80: bool = False
    occ_ignore_same_class_vru: bool = True

    # 6. Truncation rules (standard `truncated`, never `outside`)
    check_truncated: bool = True
    trunc_edges: list[str] = field(default_factory=lambda: ["left", "right", "bottom"])
    trunc_margin_px: float = 4.0
    trunc_min_span_ratio: float = 0.45
    trunc_min_border_px: float = 45.0
    trunc_ignore_elevated: bool = True

    # 7. Detector confidence & LOW_VISIBILITY context
    detector_conf_floor: float = 0.68
    class_swap_margin_floor: float = 0.60
    night_conf_shift: float = 0.12
    rain_conf_shift: float = 0.10
    flag_low_visibility_context: bool = True

    # 8. Dynamic prioritization scoring weights by Guideline group
    scoring_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SCORING_WEIGHTS))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GuidelineProfile":
        defaults = cls()
        return cls(
            name=str(data.get("name", defaults.name)),
            description=str(data.get("description", defaults.description)),
            allowed_classes=[str(c) for c in data.get("allowed_classes", defaults.allowed_classes)],
            enabled_checks={**DEFAULT_ENABLED_CHECKS, **(data.get("enabled_checks") or {})},
            min_box_px=float(data.get("min_box_px", defaults.min_box_px)),
            min_box_px_by_class={
                str(k): float(v) for k, v in (data.get("min_box_px_by_class") or {}).items()
            },
            good_boundary_iou=float(data.get("good_boundary_iou", defaults.good_boundary_iou)),
            boundary_sym4_min=float(data.get("boundary_sym4_min", defaults.boundary_sym4_min)),
            boundary_min_conf=float(data.get("boundary_min_conf", defaults.boundary_min_conf)),
            duplicate_iou_threshold=float(
                data.get("duplicate_iou_threshold", defaults.duplicate_iou_threshold)
            ),
            check_occluded=bool(data.get("check_occluded", defaults.check_occluded)),
            occ_min_overlap_ratio=float(
                data.get("occ_min_overlap_ratio", defaults.occ_min_overlap_ratio)
            ),
            occ_max_annotate_ratio=float(
                data.get("occ_max_annotate_ratio", defaults.occ_max_annotate_ratio)
            ),
            occ_exempt_over_80=bool(data.get("occ_exempt_over_80", defaults.occ_exempt_over_80)),
            occ_ignore_same_class_vru=bool(
                data.get("occ_ignore_same_class_vru", defaults.occ_ignore_same_class_vru)
            ),
            check_truncated=bool(data.get("check_truncated", defaults.check_truncated)),
            trunc_edges=[str(e) for e in data.get("trunc_edges", defaults.trunc_edges)],
            trunc_margin_px=float(data.get("trunc_margin_px", defaults.trunc_margin_px)),
            trunc_min_span_ratio=float(
                data.get("trunc_min_span_ratio", defaults.trunc_min_span_ratio)
            ),
            trunc_min_border_px=float(
                data.get("trunc_min_border_px", defaults.trunc_min_border_px)
            ),
            trunc_ignore_elevated=bool(
                data.get("trunc_ignore_elevated", defaults.trunc_ignore_elevated)
            ),
            detector_conf_floor=float(data.get("detector_conf_floor", defaults.detector_conf_floor)),
            class_swap_margin_floor=float(
                data.get("class_swap_margin_floor", defaults.class_swap_margin_floor)
            ),
            night_conf_shift=float(data.get("night_conf_shift", defaults.night_conf_shift)),
            rain_conf_shift=float(data.get("rain_conf_shift", defaults.rain_conf_shift)),
            flag_low_visibility_context=bool(
                data.get("flag_low_visibility_context", defaults.flag_low_visibility_context)
            ),
            scoring_weights={**DEFAULT_SCORING_WEIGHTS, **(data.get("scoring_weights") or {})},
        )


def builtin_guideline_presets() -> dict[str, GuidelineProfile]:
    """Return built-in 2D BBox Guideline presets."""
    return {
        "v1_balanced": GuidelineProfile(
            name="Guideline V1 Thực chiến (Cân bằng 24px)",
            description="Cân bằng độ phủ & báo giả thấp: lọc vật nhỏ <24px, kiểm 3 mép truncated, occ >=35%.",
            min_box_px=24.0,
            good_boundary_iou=0.58,
            boundary_sym4_min=0.10,
            boundary_min_conf=0.62,
            duplicate_iou_threshold=0.72,
            occ_min_overlap_ratio=0.35,
            trunc_edges=["left", "right", "bottom"],
            trunc_margin_px=4.0,
            trunc_min_span_ratio=0.45,
            trunc_min_border_px=45.0,
            trunc_ignore_elevated=True,
            detector_conf_floor=0.68,
            class_swap_margin_floor=0.60,
        ),
        "v1_strict_docx": GuidelineProfile(
            name="Guideline V1 Nghiêm ngặt (Theo .docx)",
            description="Bám sát quy chuẩn .docx: kiểm mọi kích thước (0px), cả 4 mép truncated, occ >=20%.",
            min_box_px=0.0,
            good_boundary_iou=0.64,
            boundary_sym4_min=0.07,
            boundary_min_conf=0.54,
            duplicate_iou_threshold=0.68,
            occ_min_overlap_ratio=0.20,
            trunc_edges=["left", "right", "bottom", "top"],
            trunc_margin_px=4.0,
            trunc_min_span_ratio=0.30,
            trunc_min_border_px=24.0,
            trunc_ignore_elevated=False,
            detector_conf_floor=0.58,
            class_swap_margin_floor=0.50,
        ),
        "high_recall_sweep": GuidelineProfile(
            name="Quét sâu Tối đa (High-Recall)",
            description="Ưu tiên gom tối đa lỗi (>=14px, nới ngưỡng missing/boundary/swap/dup).",
            min_box_px=14.0,
            good_boundary_iou=0.64,
            boundary_sym4_min=0.075,
            boundary_min_conf=0.52,
            duplicate_iou_threshold=0.62,
            occ_min_overlap_ratio=0.25,
            trunc_edges=["left", "right", "bottom"],
            trunc_margin_px=4.0,
            trunc_min_span_ratio=0.40,
            trunc_min_border_px=36.0,
            trunc_ignore_elevated=True,
            detector_conf_floor=0.56,
            class_swap_margin_floor=0.48,
            scoring_weights={
                "completeness": 1.60,
                "taxonomy": 1.25,
                "geometry": 1.20,
                "attributes": 1.40,
                "safety_vru_mult": 1.50,
                "low_vis_boost": 1.15,
            },
        ),
    }


def apply_guideline_to_config(config: dict[str, Any], profile: GuidelineProfile) -> dict[str, Any]:
    """Synchronize a GuidelineProfile into a deep copy of the pipeline config dict."""
    cfg = copy.deepcopy(config)
    sig = cfg.setdefault("signals", {})
    geom = sig.setdefault("geometry_guideline", {})
    sam = sig.setdefault("sam_refiner", {})

    cfg["guideline_profile"] = profile.to_dict()
    sig["allowed_classes"] = list(profile.allowed_classes)
    sig["enabled_checks"] = dict(profile.enabled_checks)
    sig["enable_ghost_box_alerts"] = bool(profile.enabled_checks.get("GHOST_BOX", False))

    # Size guideline
    sig["guideline_min_box_px"] = float(profile.min_box_px)
    sig["guideline_min_box_px_by_class"] = dict(profile.min_box_px_by_class)
    if profile.min_box_px <= 0.0:
        sig["min_missing_area_small_px"] = 64.0
        sig["min_missing_area_vehicle_px"] = 100.0
        sig["min_missing_area_by_class"] = {
            "traffic sign": 64.0,
            "pedestrian": 64.0,
            "truck": 144.0,
            "bus": 144.0,
        }
    else:
        area_sq = float(profile.min_box_px) ** 2
        sig["min_missing_area_small_px"] = max(120.0, round(area_sq * 0.35, 1))
        sig["min_missing_area_vehicle_px"] = max(180.0, round(area_sq * 0.85, 1))
        sig["min_missing_area_by_class"] = {
            "traffic sign": max(144.0, round(area_sq * 0.60, 1)),
            "pedestrian": max(160.0, round(area_sq * 0.70, 1)),
            "truck": max(400.0, round(area_sq * 1.80, 1)),
            "bus": max(400.0, round(area_sq * 1.80, 1)),
        }
    for cls_name, px_val in profile.min_box_px_by_class.items():
        sig["min_missing_area_by_class"][cls_name] = max(36.0, float(px_val) ** 2)

    # Boundary & duplicate rules
    sig["good_boundary_iou"] = float(profile.good_boundary_iou)
    sig["boundary_sym_max_iou"] = float(profile.good_boundary_iou)
    sig["boundary_sym4_min"] = float(profile.boundary_sym4_min)
    sig["boundary_sym_min_conf"] = float(profile.boundary_min_conf)
    sig["boundary_min_conf"] = max(0.45, float(profile.boundary_min_conf) + 0.04)
    sig["duplicate_iou_threshold"] = float(profile.duplicate_iou_threshold)

    # Confidence floors scaled cleanly around detector_conf_floor (baseline 0.68)
    base_th = sig.setdefault("base_class_thresholds", {})
    delta = float(profile.detector_conf_floor) - 0.68
    for cls_name, default_val in {
        "pedestrian": 0.74,
        "rider": 0.68,
        "car": 0.68,
        "truck": 0.76,
        "bus": 0.76,
        "train": 0.65,
        "motorcycle": 0.56,
        "bicycle": 0.56,
        "traffic light": 0.68,
        "traffic sign": 0.76,
    }.items():
        base_th[cls_name] = round(min(0.92, max(0.35, default_val + delta)), 3)

    swap_delta = float(profile.class_swap_margin_floor) - 0.60
    sig["class_swap_known_min_margin"] = round(min(0.90, max(0.30, float(profile.class_swap_margin_floor))), 3)
    sig["class_swap_ambig_veh_min_margin"] = round(min(0.92, max(0.40, 0.78 + swap_delta)), 3)
    sig["class_swap_other_min_margin"] = round(min(0.92, max(0.45, 0.82 + swap_delta)), 3)

    w_shift = sig.setdefault("weather_lighting_threshold_shift", {})
    w_shift["night"] = float(profile.night_conf_shift)
    w_shift["rainy"] = float(profile.rain_conf_shift)

    # Occlusion & Truncation rules
    geom["check_occluded"] = bool(profile.check_occluded) and bool(
        profile.enabled_checks.get("OCCLUSION_CONFLICT", True)
    )
    geom["check_truncated"] = bool(profile.check_truncated) and bool(
        profile.enabled_checks.get("TRUNCATION_CONFLICT", True)
    )
    geom["trunc_edges"] = [str(e) for e in profile.trunc_edges]
    geom["truncation_ignore_top_edge"] = "top" not in set(profile.trunc_edges)
    geom["truncation_ignore_elevated"] = bool(profile.trunc_ignore_elevated)
    geom["occ_ignore_same_class_vru"] = bool(profile.occ_ignore_same_class_vru)
    geom["occ_max_annotate_ratio"] = float(profile.occ_max_annotate_ratio)
    geom["occ_exempt_over_80"] = bool(profile.occ_exempt_over_80)
    geom["occ_single_min_union_cov"] = max(0.20, min(0.85, float(profile.occ_min_overlap_ratio) + 0.15))
    geom["occ_single_min_core_cov"] = max(0.15, min(0.75, float(profile.occ_min_overlap_ratio) + 0.08))

    sam["trunc_candidate_margin_px"] = float(profile.trunc_margin_px)
    sam["trunc_mask_min_span_ratio"] = float(profile.trunc_min_span_ratio)
    sam["trunc_mask_min_border_px"] = float(profile.trunc_min_border_px)
    sam["occ_fg_mask_min_box_ratio"] = float(profile.occ_min_overlap_ratio)
    sam["occ_fg_mask_min_core_ratio"] = max(0.12, round(float(profile.occ_min_overlap_ratio) * 0.80, 3))

    return cfg


def guideline_from_config(config: dict[str, Any]) -> GuidelineProfile:
    """Extract active GuidelineProfile from config or reconstruct defaults from signals."""
    if isinstance(config.get("guideline_profile"), dict):
        return GuidelineProfile.from_dict(config["guideline_profile"])

    sig = config.get("signals", {})
    geom = sig.get("geometry_guideline", {})
    sam = sig.get("sam_refiner", {})

    trunc_edges = list(geom.get("trunc_edges", []))
    if not trunc_edges:
        trunc_edges = ["left", "right", "bottom"]
        if not bool(geom.get("truncation_ignore_top_edge", True)):
            trunc_edges.append("top")

    enabled = dict(DEFAULT_ENABLED_CHECKS)
    enabled.update(sig.get("enabled_checks") or {})
    enabled["GHOST_BOX"] = bool(sig.get("enable_ghost_box_alerts", False))

    return GuidelineProfile(
        name="Cấu hình config.yaml",
        allowed_classes=[str(c) for c in sig.get("allowed_classes", DEFAULT_ALLOWED_CLASSES)],
        enabled_checks=enabled,
        min_box_px=float(sig.get("guideline_min_box_px", 0.0)),
        min_box_px_by_class=dict(sig.get("guideline_min_box_px_by_class") or {}),
        good_boundary_iou=float(sig.get("boundary_sym_max_iou", sig.get("good_boundary_iou", 0.58))),
        boundary_sym4_min=float(sig.get("boundary_sym4_min", 0.10)),
        boundary_min_conf=float(sig.get("boundary_sym_min_conf", 0.62)),
        duplicate_iou_threshold=float(sig.get("duplicate_iou_threshold", 0.72)),
        check_occluded=geom.get("check_occluded", True) is not False,
        occ_min_overlap_ratio=float(sam.get("occ_fg_mask_min_box_ratio", 0.35)),
        occ_max_annotate_ratio=float(geom.get("occ_max_annotate_ratio", 0.80)),
        occ_exempt_over_80=bool(geom.get("occ_exempt_over_80", False)),
        occ_ignore_same_class_vru=bool(geom.get("occ_ignore_same_class_vru", True)),
        check_truncated=geom.get("check_truncated", True) is not False,
        trunc_edges=trunc_edges,
        trunc_margin_px=float(sam.get("trunc_candidate_margin_px", 4.0)),
        trunc_min_span_ratio=float(sam.get("trunc_mask_min_span_ratio", 0.45)),
        trunc_min_border_px=float(sam.get("trunc_mask_min_border_px", 45.0)),
        trunc_ignore_elevated=bool(geom.get("truncation_ignore_elevated", True)),
        detector_conf_floor=float(sig.get("base_class_thresholds", {}).get("car", 0.68)),
        class_swap_margin_floor=float(sig.get("class_swap_known_min_margin", 0.60)),
        night_conf_shift=float(sig.get("weather_lighting_threshold_shift", {}).get("night", 0.12)),
        rain_conf_shift=float(sig.get("weather_lighting_threshold_shift", {}).get("rainy", 0.10)),
    )
