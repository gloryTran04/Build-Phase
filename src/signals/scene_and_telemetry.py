"""Signal Streams 3 & 4: Scene Optical Hazard, ADAS Safety Context & Annotator Telemetry."""

from __future__ import annotations

from typing import Any

from src.config import VULNERABLE_ROAD_USERS
from src.schemas import FrameRecord, SuspectRegion


def evaluate_scene_and_telemetry(
    frame: FrameRecord,
    config: dict[str, Any],
    batch_median_sec_per_box: float = 3.8,
) -> tuple[dict[str, float], list[SuspectRegion]]:
    """Compute optical difficulty priors, ADAS safety exposure, and annotator rushing telemetry."""
    sa = frame.scene_attrs
    anns = frame.annotations
    reasons: list[SuspectRegion] = []

    n_boxes = len(anns)
    n_small_boxes = sum(1 for a in anns if a.area < 40.0 * 40.0)
    n_vru_boxes = sum(1 for a in anns if a.category in VULNERABLE_ROAD_USERS)
    n_ego_close_vru = sum(1 for a in anns if a.category in VULNERABLE_ROAD_USERS and a.bbox[3] > 460.0)

    is_night = 1.0 if sa.timeofday == "night" else 0.0
    is_adverse_weather = 1.0 if sa.weather in {"rainy", "foggy", "snowy"} else 0.0
    darkness_score = max(0.0, (110.0 - sa.brightness) / 110.0)
    blur_hazard = max(0.0, (130.0 - sa.blur_score) / 130.0)

    scene_hazard_index = (
        0.30 * is_night
        + 0.25 * is_adverse_weather
        + 0.20 * darkness_score
        + 0.15 * min(1.0, sa.glare_ratio * 8.0)
        + 0.10 * blur_hazard
    )

    # Annotator speed vs frame complexity check (Stream 4)
    expected_sec = 6.5 + batch_median_sec_per_box * max(1, n_boxes) * (1.15 if is_night else 1.0)
    speed_ratio = sa.annotation_time_sec / max(expected_sec, 1.0)
    is_rushed = 1.0 if (n_boxes >= 5 and speed_ratio < 0.40) else 0.0

    if is_rushed > 0.5:
        sec_per_obj = sa.annotation_time_sec / max(1, n_boxes)
        reasons.append(
            SuspectRegion(
                issue_type="RUSHED_ANNOTATION",
                severity="MEDIUM",
                risk_contribution=15.0,
                bbox_hint=None,
                annotation_id=None,
                target_class="frame",
                pattern_key=f"RUSHED_ANNOTATION:{sa.annotator_id}",
                message_vi=(
                    f"Tốc độ gán nhanh bất thường: {sa.annotator_id} chỉ mất "
                    f"{sa.annotation_time_sec:.1f}s cho {n_boxes} vật thể ({sec_per_obj:.1f}s/box)"
                ),
                message_en=(
                    f"Unusually fast annotation: {sa.annotator_id} spent only "
                    f"{sa.annotation_time_sec:.1f}s on {n_boxes} objects ({sec_per_obj:.1f}s/box)"
                ),
            )
        )

    features = {
        "scene_box_count": float(n_boxes),
        "scene_small_box_ratio": float(n_small_boxes / max(1, n_boxes)),
        "scene_vru_count": float(n_vru_boxes),
        "scene_ego_close_vru_count": float(n_ego_close_vru),
        "scene_is_night": is_night,
        "scene_is_adverse_weather": is_adverse_weather,
        "scene_brightness": float(sa.brightness),
        "scene_glare_ratio": float(sa.glare_ratio),
        "scene_blur_score": float(sa.blur_score),
        "scene_hazard_index": float(scene_hazard_index),
        "tel_annotation_time_sec": float(sa.annotation_time_sec),
        "tel_speed_ratio": float(speed_ratio),
        "tel_is_rushed": is_rushed,
    }
    return features, reasons
