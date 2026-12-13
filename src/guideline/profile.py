"""2D Bounding Box guideline profile and its mapping onto the SpotlightQC signal config.

``apply_guideline_to_config`` only writes keys
that the signal code here actually reads, always starting from the pristine
``configs/config.yaml`` values so applying several profiles never compounds,
and it reports which profile fields have no effect in this engine.
"""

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

# Detectors a guideline can switch off (the other 4 are telemetry / pre-label checks).
DEFAULT_ENABLED_CHECKS: dict[str, bool] = {
    "MISSING_OBJECT": True,
    "CLASS_CONFUSION": True,
    "BOUNDARY_MISMATCH": True,
    "GHOST_BOX": True,
    "OCCLUSION_CONFLICT": True,
    "TRUNCATION_CONFLICT": True,
    "DUPLICATE_BOX": True,
    "PERSPECTIVE_OUTLIER": True,
}

DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "completeness": 1.35,
    "taxonomy": 1.15,
    "geometry": 1.10,
    "attributes": 1.00,
    "safety_vru_mult": 1.50,
    "low_vis_boost": 1.15,
}

# Reference point for detector_conf_floor: the profile shifts every per-class floor by
# (detector_conf_floor - 0.68), so 0.68 keeps config.yaml thresholds unchanged.
_CONF_FLOOR_REFERENCE = 0.68

# Profile fields read by apply_guideline_to_config below.
MAPPED_FIELDS: tuple[str, ...] = (
    "allowed_classes",
    "enabled_checks",
    "min_box_px",
    "good_boundary_iou",
    "boundary_sym4_min",
    "boundary_min_conf",
    "duplicate_iou_threshold",
    "check_occluded",
    "occ_min_overlap_ratio",
    "check_truncated",
    "trunc_margin_px",
    "detector_conf_floor",
    "night_conf_shift",
    "rain_conf_shift",
)


@dataclass
class GuidelineProfile:
    """Dataset-agnostic 2D Bounding Box QC Guideline configuration."""

    name: str = "Default (config.yaml)"
    description: str = ""

    # 1. Taxonomy scope (empty = every class the detector knows is in scope)
    allowed_classes: list[str] = field(default_factory=list)

    # 2. Enabled defect checks
    enabled_checks: dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_ENABLED_CHECKS))

    # 3. Minimum object size (px side at 720p; 0.0 = keep config.yaml floors)
    min_box_px: float = 0.0
    min_box_px_by_class: dict[str, float] = field(default_factory=dict)

    # 4. Box tightness & duplicates (defaults = config.yaml)
    good_boundary_iou: float = 0.58
    boundary_sym4_min: float = 0.075
    boundary_min_conf: float = 0.66
    duplicate_iou_threshold: float = 0.72

    # 5. Occlusion rules
    check_occluded: bool = True
    occ_min_overlap_ratio: float = 0.32
    occ_max_annotate_ratio: float = 0.80
    occ_exempt_over_80: bool = False
    occ_ignore_same_class_vru: bool = True

    # 6. Truncation rules
    check_truncated: bool = True
    trunc_edges: list[str] = field(default_factory=lambda: ["left", "right", "bottom"])
    trunc_margin_px: float = 4.0
    trunc_min_span_ratio: float = 0.45
    trunc_min_border_px: float = 45.0
    trunc_ignore_elevated: bool = True

    # 7. Detector confidence & low-visibility context
    detector_conf_floor: float = _CONF_FLOOR_REFERENCE
    class_swap_margin_floor: float = 0.60
    night_conf_shift: float = 0.14
    rain_conf_shift: float = 0.10
    flag_low_visibility_context: bool = True

    # 8. Scoring weights by guideline group (kept for profile compatibility; not read by this engine)
    scoring_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SCORING_WEIGHTS))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuidelineProfile:
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for key, default_val in asdict(defaults).items():
            if key not in data or data[key] is None:
                continue
            raw = data[key]
            if isinstance(default_val, bool):
                kwargs[key] = bool(raw)
            elif isinstance(default_val, float):
                kwargs[key] = float(raw)
            elif isinstance(default_val, list):
                kwargs[key] = [str(v) for v in raw]
            elif key == "enabled_checks":
                kwargs[key] = {**DEFAULT_ENABLED_CHECKS, **{str(k): bool(v) for k, v in dict(raw).items()}}
            elif key == "scoring_weights":
                kwargs[key] = {**DEFAULT_SCORING_WEIGHTS, **{str(k): float(v) for k, v in dict(raw).items()}}
            elif key == "min_box_px_by_class":
                kwargs[key] = {str(k): float(v) for k, v in dict(raw).items()}
            else:
                kwargs[key] = str(raw)
        return cls(**kwargs)


def builtin_guideline_presets() -> dict[str, GuidelineProfile]:
    """Built-in presets: the config.yaml defaults plus three 2D BBox presets."""
    return {
        "default": GuidelineProfile(
            name="Default (config.yaml)",
            description="Thresholds tuned on the eval_2k benchmark; no guideline overrides.",
        ),
        "v1_balanced": GuidelineProfile(
            name="Guideline V1 Balanced (24px)",
            description="Skip objects under 24px, occlusion overlap >= 35%, moderate boundary rules.",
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
            name="Guideline V1 Strict (.docx)",
            description="Follow the .docx literally: every object size, all 4 truncation edges, occlusion >= 20%.",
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
            name="High-Recall Sweep",
            description="Catch as many errors as possible (>= 14px, looser missing/boundary/duplicate thresholds).",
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


def unmapped_fields(profile: GuidelineProfile) -> list[str]:
    """Profile fields that differ from the defaults but have no effect in this engine."""
    base = GuidelineProfile().to_dict()
    cur = profile.to_dict()
    skip = set(MAPPED_FIELDS) | {"name", "description"}
    return [k for k in cur if k not in skip and cur[k] != base[k]]


def apply_guideline_to_config(base_config: dict[str, Any], profile: GuidelineProfile) -> dict[str, Any]:
    """Return a deep copy of ``base_config`` (pristine config.yaml) with the profile applied."""
    cfg = copy.deepcopy(base_config)
    sig = cfg.setdefault("signals", {})
    geom = sig.setdefault("geometry_guideline", {})
    base_sig = base_config.get("signals", {})

    cfg["guideline_profile"] = profile.to_dict()

    # Scope & detector switches
    allowed = [str(c) for c in profile.allowed_classes]
    sig["allowed_classes"] = allowed
    checks = dict(DEFAULT_ENABLED_CHECKS)
    checks.update({k: bool(v) for k, v in profile.enabled_checks.items() if k in DEFAULT_ENABLED_CHECKS})
    sig["enabled_checks"] = checks

    # Minimum object size: a missing object smaller than min_box_px x min_box_px is not flagged
    if profile.min_box_px > 0.0:
        area = float(profile.min_box_px) ** 2
        sig["guideline_min_box_area_px"] = area
        sig["min_missing_area_small_px"] = max(float(base_sig.get("min_missing_area_small_px", 100.0)), area)
        sig["min_missing_area_vehicle_px"] = max(float(base_sig.get("min_missing_area_vehicle_px", 220.0)), area)

    # Box tightness: shift the per-class IoU table by the same delta as the global value
    base_good = float(base_sig.get("good_boundary_iou", 0.58))
    delta_iou = float(profile.good_boundary_iou) - base_good
    sig["good_boundary_iou"] = round(float(profile.good_boundary_iou), 3)
    sig["per_class_good_boundary_iou"] = {
        k: round(min(0.90, max(0.30, float(v) + delta_iou)), 3)
        for k, v in (base_sig.get("per_class_good_boundary_iou") or {}).items()
    }
    sig["boundary_sym_max_iou"] = round(
        min(0.90, max(0.30, float(base_sig.get("boundary_sym_max_iou", 0.64)) + delta_iou)), 3
    )
    sig["boundary_sym4_min"] = float(profile.boundary_sym4_min)
    delta_conf = float(profile.boundary_min_conf) - float(base_sig.get("boundary_min_conf", 0.66))
    sig["boundary_min_conf"] = round(float(profile.boundary_min_conf), 3)
    sig["boundary_sym_min_conf"] = round(
        min(0.95, max(0.30, float(base_sig.get("boundary_sym_min_conf", 0.52)) + delta_conf)), 3
    )
    sig["duplicate_iou_threshold"] = float(profile.duplicate_iou_threshold)

    # Detector confidence floors (per class), shifted around the 0.68 reference
    delta_floor = float(profile.detector_conf_floor) - _CONF_FLOOR_REFERENCE
    sig["base_class_thresholds"] = {
        k: round(min(0.95, max(0.30, float(v) + delta_floor)), 3)
        for k, v in (base_sig.get("base_class_thresholds") or {}).items()
    }
    shifts = dict(base_sig.get("weather_lighting_threshold_shift") or {})
    shifts["night"] = float(profile.night_conf_shift)
    shifts["rainy"] = float(profile.rain_conf_shift)
    sig["weather_lighting_threshold_shift"] = shifts

    # Occlusion & truncation
    base_geom = base_sig.get("geometry_guideline", {})
    occ_on = bool(profile.check_occluded) and checks.get("OCCLUSION_CONFLICT", True)
    trunc_on = bool(profile.check_truncated) and checks.get("TRUNCATION_CONFLICT", True)
    geom["check_occluded"] = base_geom.get("check_occluded", "auto") if occ_on else False
    geom["check_truncated"] = base_geom.get("check_truncated", "auto") if trunc_on else False
    checks["OCCLUSION_CONFLICT"] = occ_on
    checks["TRUNCATION_CONFLICT"] = trunc_on
    sig["occlusion_overlap_ratio"] = float(profile.occ_min_overlap_ratio)
    sig["edge_truncation_margin_px"] = float(profile.trunc_margin_px)
    return cfg


def guideline_from_config(config: dict[str, Any]) -> GuidelineProfile:
    """Active profile stored in the config, else the defaults read back from config.yaml."""
    if isinstance(config.get("guideline_profile"), dict):
        return GuidelineProfile.from_dict(config["guideline_profile"])
    sig = config.get("signals", {})
    geom = sig.get("geometry_guideline", {})
    enabled = dict(DEFAULT_ENABLED_CHECKS)
    enabled.update({k: bool(v) for k, v in (sig.get("enabled_checks") or {}).items() if k in enabled})
    shifts = sig.get("weather_lighting_threshold_shift") or {}
    return GuidelineProfile(
        name="Default (config.yaml)",
        allowed_classes=[str(c) for c in (sig.get("allowed_classes") or DEFAULT_ALLOWED_CLASSES)],
        enabled_checks=enabled,
        good_boundary_iou=float(sig.get("good_boundary_iou", 0.58)),
        boundary_sym4_min=float(sig.get("boundary_sym4_min", 0.075)),
        boundary_min_conf=float(sig.get("boundary_min_conf", 0.66)),
        duplicate_iou_threshold=float(sig.get("duplicate_iou_threshold", 0.72)),
        check_occluded=geom.get("check_occluded", "auto") is not False,
        occ_min_overlap_ratio=float(sig.get("occlusion_overlap_ratio", 0.32)),
        check_truncated=geom.get("check_truncated", "auto") is not False,
        trunc_margin_px=float(sig.get("edge_truncation_margin_px", 4.0)),
        night_conf_shift=float(shifts.get("night", 0.14)),
        rain_conf_shift=float(shifts.get("rainy", 0.10)),
    )
