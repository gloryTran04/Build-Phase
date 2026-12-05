"""Unit tests for all 4 SpotlightQC signal streams & false-alarm suppression."""

from __future__ import annotations

from src.config import load_config
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction, SceneAttributes
from src.signals.geometry_rules import evaluate_geometry_and_attribute_rules
from src.signals.model_disagreement import evaluate_model_disagreement
from src.signals.scene_and_telemetry import evaluate_scene_and_telemetry


def test_geometry_rules_catch_occlusion_truncation_duplicate_and_sky_box() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="geo_test.jpg",
        cvat_frame=1,
        annotations=[
            # Farther car heavily covered by closer car (#2) but occluded=False!
            BBoxAnnotation(ann_id=1, category="car", bbox=[400, 380, 520, 460], occluded=False, truncated=False),
            BBoxAnnotation(ann_id=2, category="car", bbox=[410, 395, 560, 510], occluded=False, truncated=False),
            # Duplicate of #2
            BBoxAnnotation(ann_id=3, category="car", bbox=[414, 398, 558, 508], occluded=False, truncated=False),
            # Touching left border x1=1.0 but truncated=False
            BBoxAnnotation(ann_id=4, category="truck", bbox=[1, 360, 140, 520], occluded=False, truncated=False),
            # Floating car in the sky y2=180
            BBoxAnnotation(ann_id=5, category="car", bbox=[600, 110, 710, 180], occluded=False, truncated=False),
        ],
    )
    feats, reasons = evaluate_geometry_and_attribute_rules(frame, cfg)
    issue_types = {r.issue_type for r in reasons}

    assert feats["geom_occ_conflict_count"] >= 1.0
    assert feats["geom_duplicate_count"] >= 1.0
    assert feats["geom_trunc_conflict_count"] >= 1.0
    assert feats["geom_perspective_outlier_count"] >= 1.0
    assert {"OCCLUSION_CONFLICT", "DUPLICATE_BOX", "TRUNCATION_CONFLICT", "PERSPECTIVE_OUTLIER"}.issubset(
        issue_types
    )


def test_clean_geometry_frame_triggers_zero_violations() -> None:
    cfg = load_config()
    clean_frame = FrameRecord(
        image_id="clean_geo.jpg",
        cvat_frame=2,
        annotations=[
            BBoxAnnotation(ann_id=1, category="car", bbox=[220, 390, 360, 485], occluded=False, truncated=False),
            BBoxAnnotation(ann_id=2, category="pedestrian", bbox=[820, 400, 865, 510], occluded=False, truncated=False),
        ],
    )
    feats, reasons = evaluate_geometry_and_attribute_rules(clean_frame, cfg)
    assert feats["geom_total_rule_violations"] == 0.0
    assert reasons == []


def test_model_disagreement_catches_sahi_missing_class_swap_and_suppresses_night_glare() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="night_rain_test.jpg",
        cvat_frame=3,
        scene_attrs=SceneAttributes(
            weather="rainy",
            timeofday="night",
            brightness=42.0,
            glare_ratio=0.12,
        ),
        annotations=[
            # Human labeled 'pedestrian', but detector strongly sees 'rider'
            BBoxAnnotation(ann_id=1, category="pedestrian", bbox=[500, 410, 560, 545]),
        ],
        predictions=[
            ModelPrediction(
                pred_id=1,
                category="rider",
                bbox=[502, 412, 558, 544],
                confidence=0.88,
                class_probs={"rider": 0.88, "pedestrian": 0.08, "car": 0.04},
                source="full",
            ),
            # Missed small pedestrian caught by SAHI with strong confidence!
            ModelPrediction(
                pred_id=2,
                category="pedestrian",
                bbox=[960, 420, 990, 495],
                confidence=0.81,
                class_probs={"pedestrian": 0.81, "rider": 0.12},
                source="sahi",
            ),
            # Night/rain wet-road glare false positive (uncalibrated full-frame conf = 0.54) -> MUST BE SUPPRESSED!
            ModelPrediction(
                pred_id=3,
                category="car",
                bbox=[150, 410, 260, 490],
                confidence=0.54,
                class_probs={"car": 0.54, "truck": 0.20},
                source="full",
            ),
        ],
    )
    feats, reasons = evaluate_model_disagreement(frame, cfg)
    assert feats["mdl_missing_count"] == 1.0  # SAHI pedestrian caught, glare car suppressed!
    assert feats["mdl_sahi_missing_count"] == 1.0
    assert feats["mdl_class_conflict_count"] == 1.0
    assert any(r.issue_type == "MISSING_OBJECT" and r.target_class == "pedestrian" for r in reasons)
    assert not any(r.issue_type == "MISSING_OBJECT" and r.target_class == "car" for r in reasons)
    assert any(r.issue_type == "CLASS_CONFUSION" and r.target_class == "rider" for r in reasons)


def test_rushed_annotation_telemetry_detection() -> None:
    cfg = load_config()
    boxes = [
        BBoxAnnotation(ann_id=i + 1, category="car", bbox=[60.0 * i + 20, 400, 60.0 * i + 70, 450])
        for i in range(10)
    ]
    rushed_frame = FrameRecord(
        image_id="rushed.jpg",
        cvat_frame=4,
        scene_attrs=SceneAttributes(annotator_id="ann_fast", annotation_time_sec=4.2),
        annotations=boxes,
    )
    feats, reasons = evaluate_scene_and_telemetry(rushed_frame, cfg, batch_median_sec_per_box=3.8)
    assert feats["tel_is_rushed"] == 1.0
    assert any(r.issue_type == "RUSHED_ANNOTATION" for r in reasons)


def test_prelabel_human_diff_catches_deletion_and_rubber_stamp() -> None:
    from src.signals.prelabel_diff import evaluate_prelabel_human_diff

    pre_boxes = [
        ModelPrediction(pred_id=i + 1, category="car", bbox=[60.0 * i + 10, 380, 60.0 * i + 55, 430], confidence=0.90)
        for i in range(8)
    ]
    edited = FrameRecord(
        image_id="diff1.jpg",
        cvat_frame=1,
        scene_attrs=SceneAttributes(annotation_time_sec=20.0),
        annotations=[
            BBoxAnnotation(ann_id=i + 1, category="car", bbox=[60.0 * i + 10, 380, 60.0 * i + 55, 430])
            for i in range(1, 8)
        ],
    )
    feats1, reasons1 = evaluate_prelabel_human_diff(pre_boxes, edited)
    assert feats1["diff_deleted_high_conf"] == 1.0
    assert any(r.issue_type == "ACCIDENTAL_DELETION" for r in reasons1)

    untouched = FrameRecord(
        image_id="diff2.jpg",
        cvat_frame=2,
        scene_attrs=SceneAttributes(annotation_time_sec=3.0),
        annotations=[
            BBoxAnnotation(ann_id=i + 1, category="car", bbox=[60.0 * i + 10, 380, 60.0 * i + 55, 430])
            for i in range(8)
        ],
    )
    feats2, reasons2 = evaluate_prelabel_human_diff(pre_boxes, untouched)
    assert feats2["diff_rubber_stamp"] == 1.0
    assert any(r.issue_type == "RUBBER_STAMP_SUBMISSION" for r in reasons2)
