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


def test_mask_union_multi_box_occlusion_and_auto_elevated_exclusion() -> None:
    from src.signals.geometry_rules import build_batch_geometry_stats

    cfg = load_config()
    # Build 30 dashcam-like frames so BatchGeometryStats learns elevated class "hanging_lamp" & ground "sedan"
    batch_frames: list[FrameRecord] = []
    for k in range(30):
        scale = 0.5 + 0.5 * (k / 29.0)
        y2 = 340.0 + 300.0 * scale
        h = 35.0 + 115.0 * scale
        w = 1.6 * h
        batch_frames.append(
            FrameRecord(
                image_id=f"cam_{k:02d}.jpg",
                cvat_frame=k,
                width=1280,
                height=720,
                annotations=[
                    BBoxAnnotation(ann_id=1, category="sedan", bbox=[300, y2 - h, 300 + w, y2], occluded=(k == 0)),
                    # Non-BDD100K overhead class sitting high in frame
                    BBoxAnnotation(ann_id=2, category="hanging_lamp", bbox=[500, 120, 540, 190], occluded=False),
                ],
            )
        )

    stats = build_batch_geometry_stats(batch_frames, cfg)
    assert stats.has_occluded_attr is True
    assert stats.is_fixed_ground_camera is True
    assert "hanging_lamp" in stats.elevated_classes
    assert "sedan" not in stats.elevated_classes

    # Target box covered ~20% on left + ~22% on right by two foreground boxes (neither alone hits 32%)
    multi_occ_frame = FrameRecord(
        image_id="multi_occ.jpg",
        cvat_frame=31,
        width=1280,
        height=720,
        annotations=[
            BBoxAnnotation(ann_id=10, category="sedan", bbox=[400, 380, 500, 460], occluded=False),
            BBoxAnnotation(ann_id=11, category="sedan", bbox=[380, 380, 420, 480], occluded=False),  # covers 20%
            BBoxAnnotation(ann_id=12, category="sedan", bbox=[478, 380, 520, 480], occluded=False),  # covers 22%
            # Elevated object overlapped by closer sedan must NOT raise OCCLUSION_CONFLICT
            BBoxAnnotation(ann_id=13, category="hanging_lamp", bbox=[600, 220, 660, 290], occluded=False),
            BBoxAnnotation(ann_id=14, category="sedan", bbox=[580, 230, 700, 500], occluded=False),
        ],
    )
    feats, reasons = evaluate_geometry_and_attribute_rules(multi_occ_frame, cfg, batch_stats=stats)
    occ_ids = {r.annotation_id for r in reasons if r.issue_type == "OCCLUSION_CONFLICT"}
    assert 10 in occ_ids
    assert 13 not in occ_ids
    assert feats["geom_max_unflagged_occ_ratio"] >= 0.38


def test_ioa_same_class_vs_cross_class_and_free_angle_auto_disable() -> None:
    from src.signals.geometry_rules import build_batch_geometry_stats

    cfg = load_config()
    # Dataset without occluded/truncated attributes & mixed portrait/landscape aspect ratios (non-BDD100K)
    frames = [
        FrameRecord(
            image_id="coco_a.jpg",
            cvat_frame=0,
            width=640,
            height=480,
            annotations=[
                # Nested same-class sloppy duplicate (IoA=1.0, IoU=0.66 < 0.72) -> MUST flag DUPLICATE_BOX
                BBoxAnnotation(ann_id=1, category="product", bbox=[100, 100, 300, 300]),
                BBoxAnnotation(ann_id=2, category="product", bbox=[105, 110, 265, 275]),
                # Cross-class nested child part inside parent (e.g. cap inside person) -> MUST NOT flag DUPLICATE_BOX
                BBoxAnnotation(ann_id=3, category="person", bbox=[350, 80, 480, 380]),
                BBoxAnnotation(ann_id=4, category="helmet", bbox=[370, 85, 460, 155]),
                # Touching border & high in frame on free-angle photo without truncated/occluded flags -> 0 false alarms
                BBoxAnnotation(ann_id=5, category="person", bbox=[1, 20, 90, 160]),
            ],
        ),
        FrameRecord(
            image_id="coco_b.jpg",
            cvat_frame=1,
            width=480,
            height=640,
            annotations=[
                BBoxAnnotation(ann_id=6, category="product", bbox=[80, 90, 240, 260]),
            ],
        ),
    ]

    stats = build_batch_geometry_stats(frames, cfg)
    assert stats.has_occluded_attr is False
    assert stats.has_truncated_attr is False
    assert stats.is_fixed_ground_camera is False

    _, reasons = evaluate_geometry_and_attribute_rules(frames[0], cfg, batch_stats=stats)
    issue_types = [r.issue_type for r in reasons]
    assert issue_types.count("DUPLICATE_BOX") == 1
    assert "TRUNCATION_CONFLICT" not in issue_types
    assert "OCCLUSION_CONFLICT" not in issue_types
    assert "PERSPECTIVE_OUTLIER" not in issue_types


def test_occlusion_detector_visible_body_veto_and_vru_pair_suppression() -> None:
    cfg = load_config()
    # Two overlapping pedestrians (occluded=False) must NOT trigger OCCLUSION_CONFLICT
    ped_frame = FrameRecord(
        image_id="vru_overlap.jpg",
        cvat_frame=10,
        annotations=[
            BBoxAnnotation(ann_id=1, category="pedestrian", bbox=[300, 380, 340, 500], occluded=False),
            BBoxAnnotation(ann_id=2, category="pedestrian", bbox=[302, 390, 345, 515], occluded=False),
        ],
    )
    _, ped_reasons = evaluate_geometry_and_attribute_rules(ped_frame, cfg)
    assert not any(r.issue_type == "OCCLUSION_CONFLICT" for r in ped_reasons)

    # Car heavily overlapped (>=70%) by a larger foreground car: flags without intact detector prediction
    base_anns = [
        BBoxAnnotation(ann_id=1, category="car", bbox=[400, 380, 500, 460], occluded=False),
        BBoxAnnotation(ann_id=2, category="car", bbox=[405, 390, 550, 505], occluded=False),
    ]
    car_no_pred = FrameRecord(image_id="car_occ_no_pred.jpg", cvat_frame=11, annotations=base_anns)
    _, r_no_pred = evaluate_geometry_and_attribute_rules(car_no_pred, cfg)
    assert any(r.issue_type == "OCCLUSION_CONFLICT" and r.annotation_id == 1 for r in r_no_pred)

    # Same scene, but detector sees the target car intact with high IoU & confidence -> veto FP
    car_with_pred = FrameRecord(
        image_id="car_occ_veto.jpg",
        cvat_frame=12,
        annotations=base_anns,
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[402, 381, 499, 459], confidence=0.86, source="full"),
        ],
    )
    _, r_veto = evaluate_geometry_and_attribute_rules(car_with_pred, cfg)
    assert not any(r.issue_type == "OCCLUSION_CONFLICT" and r.annotation_id == 1 for r in r_veto)

    # Moderate-high visible prediction (IoU ~ 0.78 >= 0.65, conf = 0.62 >= 0.55) also vetoes
    car_with_mid_pred = FrameRecord(
        image_id="car_occ_mid_veto.jpg",
        cvat_frame=13,
        annotations=base_anns,
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[406, 384, 504, 464], confidence=0.62, source="full"),
        ],
    )
    _, r_mid_veto = evaluate_geometry_and_attribute_rules(car_with_mid_pred, cfg)
    assert not any(r.issue_type == "OCCLUSION_CONFLICT" and r.annotation_id == 1 for r in r_mid_veto)


def test_truncation_strict_border_and_top_edge_suppression() -> None:
    from src.signals.geometry_rules import build_batch_geometry_stats

    cfg = load_config()
    batch_frames: list[FrameRecord] = []
    for k in range(25):
        batch_frames.append(
            FrameRecord(
                image_id=f"tr_{k:02d}.jpg",
                cvat_frame=k,
                width=1280,
                height=720,
                annotations=[
                    BBoxAnnotation(
                        ann_id=1,
                        category="sedan",
                        bbox=[260, 400, 420, 500],  # ar = 1.6
                        truncated=(k == 0),
                    ),
                ],
            )
        )
    stats = build_batch_geometry_stats(batch_frames, cfg)
    assert stats.has_truncated_attr is True

    test_frame = FrameRecord(
        image_id="trunc_cases.jpg",
        cvat_frame=26,
        width=1280,
        height=720,
        annotations=[
            # (a) 3.0px away from left edge -> NOT flagged under ~1.0px strict border
            BBoxAnnotation(ann_id=1, category="sedan", bbox=[3.0, 400, 123, 520], truncated=False),
            # (b) touching ONLY top edge y1=0 -> NOT flagged when truncation_ignore_top_edge=True
            BBoxAnnotation(ann_id=2, category="sedan", bbox=[500, 0.0, 680, 110], truncated=False),
            # (c) clipped narrow on left edge (x1=0.5, w=90, h=140, area=12600, ar=0.64 < 0.88*1.6) -> MUST flag
            BBoxAnnotation(ann_id=3, category="sedan", bbox=[0.5, 420, 90.5, 560], truncated=False),
            # (d) wide unclipped sedan touching left edge (w=240, h=150, ar=1.60) -> MUST NOT flag
            BBoxAnnotation(ann_id=4, category="sedan", bbox=[0.5, 400, 240.5, 550], truncated=False),
        ],
    )
    _, reasons = evaluate_geometry_and_attribute_rules(test_frame, cfg, batch_stats=stats)
    trunc_ids = {r.annotation_id for r in reasons if r.issue_type == "TRUNCATION_CONFLICT"}
    assert 1 not in trunc_ids
    assert 2 not in trunc_ids
    assert 3 in trunc_ids
    assert 4 not in trunc_ids


def test_sam_truncation_mask_catches_sideways_and_rejects_unclipped() -> None:
    import numpy as np
    from src.signals.sam_refiner import evaluate_sam_truncation_mask

    # Sideways bus mask flush against left edge x=0 for 95px (H=720, W=1280)
    bus_mask = np.zeros((720, 1280), dtype=bool)
    bus_mask[380:475, 0:260] = True
    ok_bus, info_bus = evaluate_sam_truncation_mask(
        bus_mask, bbox=[0.0, 380.0, 260.0, 490.0], fw=1280, fh=720
    )
    assert ok_bus is True
    assert info_bus["mask_dist_to_edge_px"] == 0.0
    assert info_bus["mask_border_px_max"] >= 45.0

    # Car box touching border at x1=1.0, but SAM mask actually begins cleanly inside at x=5 -> MUST reject
    car_mask = np.zeros((720, 1280), dtype=bool)
    car_mask[400:520, 5:180] = True
    ok_car, info_car = evaluate_sam_truncation_mask(
        car_mask, bbox=[1.0, 400.0, 180.0, 520.0], fw=1280, fh=720
    )
    assert ok_car is False
    assert info_car["mask_dist_to_edge_px"] >= 5.0


def test_sam_occlusion_mask_distinguishes_true_intrusion_vs_empty_2d_corner() -> None:
    import numpy as np
    from src.signals.sam_refiner import evaluate_sam_occlusion_masks

    target_bbox = [400.0, 380.0, 500.0, 460.0]

    # Foreground mask touching only empty bottom-right 2D corner (ratio=0.05) -> MUST reject
    corner_fg = np.zeros((720, 1280), dtype=bool)
    corner_fg[440:460, 480:500] = True
    ok_corner, info_corner = evaluate_sam_occlusion_masks(target_bbox, [corner_fg])
    assert ok_corner is False
    assert info_corner["fg_box_ratio"] < 0.10

    # Foreground mask covering ~65% of target box & core -> MUST trigger
    heavy_fg = np.zeros((720, 1280), dtype=bool)
    heavy_fg[385:460, 400:470] = True
    ok_heavy, info_heavy = evaluate_sam_occlusion_masks(target_bbox, [heavy_fg])
    assert ok_heavy is True
    assert info_heavy["fg_box_ratio"] >= 0.35
    assert info_heavy["fg_core_ratio"] >= 0.28


def test_perspective_outlier_suppresses_close_sideways_sloped_and_catches_sky_sliver() -> None:
    from src.signals.geometry_rules import build_batch_geometry_stats

    cfg = load_config()
    batch_frames: list[FrameRecord] = []
    for k in range(30):
        scale = 0.5 + 0.5 * (k / 29.0)
        y2 = 340.0 + 300.0 * scale
        h = 35.0 + 115.0 * scale
        w = 1.6 * h
        batch_frames.append(
            FrameRecord(
                image_id=f"persp_{k:02d}.jpg",
                cvat_frame=k,
                width=1280,
                height=720,
                annotations=[
                    BBoxAnnotation(
                        ann_id=1,
                        category="sedan",
                        bbox=[300.0, y2 - h, 300.0 + w, y2],
                        occluded=False,
                        truncated=False,
                    ),
                ],
            )
        )

    stats = build_batch_geometry_stats(batch_frames, cfg)
    test_frame = FrameRecord(
        image_id="persp_eval.jpg",
        cvat_frame=31,
        width=1280,
        height=720,
        annotations=[
            # 1. Large close sedan -> valid under 1/d^2 perspective
            BBoxAnnotation(ann_id=1, category="sedan", bbox=[200.0, 330.0, 720.0, 680.0], occluded=False, truncated=False),
            # 2. Wide sideways sedan (ar=3.71) -> valid orientation
            BBoxAnnotation(ann_id=2, category="sedan", bbox=[500.0, 410.0, 760.0, 480.0], occluded=False, truncated=False),
            # 3. Sloped-road sedan moderately above median horizon (y2_norm=0.444) -> valid terrain
            BBoxAnnotation(ann_id=3, category="sedan", bbox=[100.0, 260.0, 200.0, 320.0], occluded=False, truncated=False),
            # 4. Degenerate paper-thin sliver (ar=16.67, no detector confirm) -> MUST flag
            BBoxAnnotation(ann_id=4, category="sedan", bbox=[300.0, 420.0, 500.0, 432.0], occluded=False, truncated=False),
            # 5. Genuine sky-floating large sedan (y2_norm=0.25, h=120, no detector confirm) -> MUST flag
            BBoxAnnotation(ann_id=5, category="sedan", bbox=[800.0, 60.0, 980.0, 180.0], occluded=False, truncated=False),
            # 6. Same sky-floating sedan WITH matching detector confirmation -> MUST be vetoed
            BBoxAnnotation(ann_id=6, category="sedan", bbox=[990.0, 60.0, 1170.0, 180.0], occluded=False, truncated=False),
        ],
        predictions=[
            ModelPrediction(
                pred_id=1,
                category="sedan",
                bbox=[992.0, 62.0, 1168.0, 178.0],
                confidence=0.80,
                source="full",
            ),
        ],
    )
    _, reasons = evaluate_geometry_and_attribute_rules(test_frame, cfg, batch_stats=stats)
    persp_ids = {r.annotation_id for r in reasons if r.issue_type == "PERSPECTIVE_OUTLIER"}
    assert 1 not in persp_ids
    assert 2 not in persp_ids
    assert 3 not in persp_ids
    assert 4 in persp_ids
    assert 5 in persp_ids
    assert 6 not in persp_ids


def test_boundary_mismatch_allows_slightly_loose_and_1side_occlusion_but_catches_severe_loose_tight_shift() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="bm_eval.jpg",
        cvat_frame=1,
        width=1280,
        height=720,
        annotations=[
            # 1. Slightly loose car box (~5% padding, IoU ~0.82) -> MUST NOT flag
            BBoxAnnotation(ann_id=1, category="car", bbox=[94.0, 396.0, 226.0, 484.0], occluded=False, truncated=False),
            # 2. 1-side occluded car (3 edges within 1px, left edge cut by occluder) -> MUST NOT flag
            BBoxAnnotation(ann_id=2, category="car", bbox=[382.0, 401.0, 419.0, 479.0], occluded=True, truncated=False),
            # 3. All-around loose car box even with occluded=True (+25px/20px all 4 sides, IoU=0.44) -> MUST flag
            BBoxAnnotation(ann_id=3, category="car", bbox=[475.0, 380.0, 625.0, 500.0], occluded=True, truncated=False),
            # 4. All-around tight car box (-22px/-16px all 4 sides, IoU=0.38) -> MUST flag
            BBoxAnnotation(ann_id=4, category="car", bbox=[722.0, 416.0, 798.0, 464.0], occluded=False, truncated=False),
            # 5. Unoccluded severely shifted car box (+55px horizontal shift, IoU=0.36) -> MUST flag
            BBoxAnnotation(ann_id=5, category="car", bbox=[955.0, 402.0, 1075.0, 482.0], occluded=False, truncated=False),
        ],
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[100.0, 400.0, 220.0, 480.0], confidence=0.85, source="full"),
            ModelPrediction(pred_id=2, category="car", bbox=[300.0, 400.0, 420.0, 480.0], confidence=0.85, source="full"),
            ModelPrediction(pred_id=3, category="car", bbox=[500.0, 400.0, 600.0, 480.0], confidence=0.85, source="full"),
            ModelPrediction(pred_id=4, category="car", bbox=[700.0, 400.0, 820.0, 480.0], confidence=0.85, source="full"),
            ModelPrediction(pred_id=5, category="car", bbox=[900.0, 400.0, 1020.0, 480.0], confidence=0.85, source="full"),
        ],
    )
    _, reasons = evaluate_model_disagreement(frame, cfg)
    bm_ids = {r.annotation_id for r in reasons if r.issue_type == "BOUNDARY_MISMATCH"}
    assert bm_ids == {3, 4, 5}


def test_missing_object_guideline_dual_scale_and_class_area_floor() -> None:
    from collections import Counter

    cfg = load_config()
    frame = FrameRecord(
        image_id="miss_eval.jpg",
        cvat_frame=1,
        width=1280,
        height=720,
        scene_attrs=SceneAttributes(weather="clear", timeofday="daytime"),
        annotations=[],
        predictions=[
            # 1. Tiny distant dual-scale car (15x15 = 225 px^2 < 480) -> MUST NOT flag
            ModelPrediction(pred_id=1, category="car", bbox=[100.0, 350.0, 115.0, 365.0], confidence=0.86, source="full"),
            ModelPrediction(pred_id=2, category="car", bbox=[100.0, 350.0, 115.0, 365.0], confidence=0.84, source="sahi"),
            # 2. Single-source noisy SAHI traffic sign -> MUST NOT flag
            ModelPrediction(pred_id=3, category="traffic sign", bbox=[200.0, 200.0, 225.0, 225.0], confidence=0.72, source="sahi"),
            # 3. Dual-scale medium car (2400 px^2, geo_conf ~ 0.75 >= 0.70) -> MUST flag
            ModelPrediction(pred_id=4, category="car", bbox=[300.0, 380.0, 360.0, 420.0], confidence=0.76, source="full"),
            ModelPrediction(pred_id=5, category="car", bbox=[300.0, 380.0, 360.0, 420.0], confidence=0.74, source="sahi"),
            # 4. Huge foreground full-only car (25200 px^2 >= 8000, conf=0.88 >= 0.84) -> MUST flag
            ModelPrediction(pred_id=6, category="car", bbox=[500.0, 350.0, 680.0, 490.0], confidence=0.88, source="full"),
            # 5. Dual-scale small traffic light (330 px^2 >= 180, geo_conf ~ 0.75 >= 0.70) -> MUST flag
            ModelPrediction(pred_id=7, category="traffic light", bbox=[800.0, 180.0, 815.0, 202.0], confidence=0.76, source="full"),
            ModelPrediction(pred_id=8, category="traffic light", bbox=[800.0, 180.0, 815.0, 202.0], confidence=0.74, source="sahi"),
        ],
    )
    feats, reasons = evaluate_model_disagreement(frame, cfg)
    miss_reasons = [r for r in reasons if r.issue_type == "MISSING_OBJECT"]
    assert feats["mdl_missing_count"] == 3.0
    assert Counter(r.target_class for r in miss_reasons) == Counter({"car": 2, "traffic light": 1})


def test_class_confusion_same_class_veto_dual_scale_and_non_confusion_iou_guard() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="swap_eval.jpg",
        cvat_frame=1,
        width=1280,
        height=720,
        scene_attrs=SceneAttributes(weather="clear", timeofday="daytime"),
        annotations=[
            # 1. Ambiguous truck/car where detector ALSO predicts 'truck' (conf=0.35 >= 0.22) -> MUST veto
            BBoxAnnotation(ann_id=1, category="truck", bbox=[100.0, 380.0, 220.0, 460.0], occluded=False, truncated=False),
            # 2. Non-confusion pair (pedestrian vs car) with loose overlap IoU ~ 0.47 < 0.75 -> MUST NOT flag
            BBoxAnnotation(ann_id=2, category="pedestrian", bbox=[350.0, 380.0, 400.0, 480.0], occluded=False, truncated=False),
            # 3. Genuine known confusion pair (traffic light -> traffic sign), dual-scale tight IoU -> MUST flag
            BBoxAnnotation(ann_id=3, category="traffic light", bbox=[600.0, 180.0, 625.0, 220.0], occluded=False, truncated=False),
            # 4. Genuine truck -> car with tight dual-scale IoU ~ 0.94, conf ~ 0.85, no same-class pred -> MUST flag
            BBoxAnnotation(ann_id=4, category="truck", bbox=[800.0, 380.0, 920.0, 460.0], occluded=False, truncated=False),
        ],
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[100.0, 380.0, 220.0, 460.0], confidence=0.84, source="full"),
            ModelPrediction(pred_id=2, category="car", bbox=[100.0, 380.0, 220.0, 460.0], confidence=0.82, source="sahi"),
            ModelPrediction(pred_id=3, category="truck", bbox=[100.0, 380.0, 220.0, 460.0], confidence=0.35, source="full"),
            ModelPrediction(pred_id=4, category="car", bbox=[340.0, 390.0, 440.0, 480.0], confidence=0.88, source="full"),
            ModelPrediction(pred_id=5, category="car", bbox=[340.0, 390.0, 440.0, 480.0], confidence=0.86, source="sahi"),
            ModelPrediction(pred_id=6, category="traffic sign", bbox=[601.0, 181.0, 624.0, 219.0], confidence=0.75, source="full"),
            ModelPrediction(pred_id=7, category="traffic sign", bbox=[601.0, 181.0, 624.0, 219.0], confidence=0.72, source="sahi"),
            ModelPrediction(pred_id=8, category="car", bbox=[802.0, 381.0, 918.0, 459.0], confidence=0.86, source="full"),
            ModelPrediction(pred_id=9, category="car", bbox=[802.0, 381.0, 918.0, 459.0], confidence=0.84, source="sahi"),
        ],
    )
    _, reasons = evaluate_model_disagreement(frame, cfg)
    cc_ids = {r.annotation_id for r in reasons if r.issue_type == "CLASS_CONFUSION"}
    assert cc_ids == {3, 4}




