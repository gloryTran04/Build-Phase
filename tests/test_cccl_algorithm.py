"""Unit tests for CCCL (Consensus- & Containment-Calibrated Confident Learning) and Dual-Mode Ranker."""

from __future__ import annotations

import numpy as np

from src.config import load_config
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.schemas import BBoxAnnotation, ErrorGroundTruth, FrameRecord, ModelPrediction, SceneAttributes
from src.signals.cccl_confident_learning import (
    estimate_cleanlab_class_thresholds,
    evaluate_cccl_frame,
)
from src.signals.extractor import extract_batch_signals


def test_cleanlab_threshold_estimation_and_containment_suppression() -> None:
    cfg = load_config()
    frames = [
        FrameRecord(
            image_id=f"img_{i}.jpg",
            cvat_frame=i,
            annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[100, 300, 300, 460])],
            predictions=[
                ModelPrediction(
                    pred_id=1,
                    category="car",
                    bbox=[102, 302, 298, 458],
                    confidence=0.68,
                    class_probs={"car": 0.68, "__votes__": 2.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
                )
            ],
        )
        for i in range(6)
    ]
    t_c = estimate_cleanlab_class_thresholds(frames, cfg)
    assert abs(t_c["car"] - 0.68) < 1e-3

    # Add an unmatched prediction mostly contained inside human car box (IoA >= 0.70, IoU < 0.35) -> must suppress MISSING_OBJECT
    sub_frame = FrameRecord(
        image_id="contain.jpg",
        cvat_frame=10,
        annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[100, 300, 420, 560])],
        predictions=[
            ModelPrediction(
                pred_id=1,
                category="car",
                bbox=[102, 302, 418, 558],
                confidence=0.92,
                class_probs={"car": 0.92, "__votes__": 3.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
            ),
            ModelPrediction(
                pred_id=2,
                category="truck",
                bbox=[180, 350, 290, 450],
                confidence=0.88,
                class_probs={"truck": 0.88, "__votes__": 2.0, "__vote_ratio__": 0.67, "__has_yolo__": 1.0},
            ),
        ],
    )
    feats, reasons = evaluate_cccl_frame(sub_frame, cfg, class_thresholds=t_c)
    assert feats["cccl_overlooked_cnt"] == 0.0
    assert not any(r.issue_type == "MISSING_OBJECT" for r in reasons)


def test_asymmetric_containment_gap_catches_loose_sloppy_box() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="loose.jpg",
        cvat_frame=0,
        annotations=[
            # Sloppy loose human box wrapping around true vehicle ([200,380,320,460]), IoU=0.39, IoA=1.0
            BBoxAnnotation(ann_id=5, category="car", bbox=[165, 355, 355, 485], occluded=False, truncated=False),
        ],
        predictions=[
            ModelPrediction(
                pred_id=1,
                category="car",
                bbox=[200, 380, 320, 460],
                confidence=0.91,
                class_probs={"car": 0.91, "__votes__": 3.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
            )
        ],
    )
    feats, reasons = evaluate_cccl_frame(frame, cfg)
    assert feats["cccl_contain_gap_max"] >= 0.40
    assert feats["cccl_contain_gap_cnt"] >= 1.0
    assert any(r.issue_type == "BOUNDARY_MISMATCH" and r.annotation_id == 5 for r in reasons)


def test_extractor_and_dual_mode_ranker_without_telemetry(tmp_path) -> None:
    cfg = load_config()
    frames: list[FrameRecord] = []
    gts: list[ErrorGroundTruth] = []

    for i in range(16):
        is_err = i % 4 == 0
        anns = [
            BBoxAnnotation(ann_id=j + 1, category="car", bbox=[80.0 * j + 10, 390, 80.0 * j + 65, 450])
            for j in range(10)
        ]
        preds = [
            ModelPrediction(
                pred_id=j + 1,
                category="car",
                bbox=[80.0 * j + 10, 390, 80.0 * j + 65, 450],
                confidence=0.90,
                class_probs={"car": 0.90, "__votes__": 3.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
            )
            for j in range(10)
        ]
        if is_err:
            # Drop one car -> error frame
            anns = anns[:-1]
        # Realistic CVAT export: constant annotation_time_sec=25.0 (no stopwatch!)
        frames.append(
            FrameRecord(
                image_id=f"cvat_{i:02d}.jpg",
                cvat_frame=i,
                scene_attrs=SceneAttributes(annotation_time_sec=25.0),
                annotations=anns,
                predictions=preds,
            )
        )
        gts.append(ErrorGroundTruth(image_id=f"cvat_{i:02d}.jpg", has_error=is_err))

    f_df, r_map = extract_batch_signals(frames, cfg)
    assert float(f_df["tel_speed_ratio"].std(ddof=0)) == 0.0
    assert float(f_df["tel_is_rushed"].sum()) == 0.0
    assert not any(r.issue_type == "RUSHED_ANNOTATION" for rs in r_map.values() for r in rs)

    ranker = SpotlightQCMetaRanker(random_state=42)
    probs = ranker.fit_predict_oof(f_df, gts, n_splits=4)
    assert len(probs) == len(frames)
    assert not ranker._has_telemetry_signal(f_df)

    # Save & reload dual-mode checkpoint and verify pure-vision routing
    ckpt = tmp_path / "dual_ranker.joblib"
    ranker.save(ckpt)
    loaded = SpotlightQCMetaRanker.load(ckpt)
    assert loaded.vision_model is not None
    pred_probs = loaded.predict_scores(f_df)
    assert np.all((pred_probs > 0.0) & (pred_probs < 1.0))


def test_stage2_boundary_recovery_and_tiny_jitter_or_distant_sign_ghost_suppression() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="stage2_and_guards.jpg",
        cvat_frame=0,
        width=1280,
        height=720,
        scene_attrs=SceneAttributes(timeofday="night"),
        annotations=[
            # 1. Severely shrunken box inside true car (IoU=0.18 < 0.30, IoA=1.0) -> Stage-2 BOUNDARY_MISMATCH
            BBoxAnnotation(ann_id=10, category="car", bbox=[220, 405, 265, 435], occluded=False, truncated=False),
            # 2. Tiny distant traffic sign (16x20=320 px^2) with 3px WBF padding -> MUST NOT trigger BOUNDARY_MISMATCH
            BBoxAnnotation(ann_id=11, category="traffic sign", bbox=[600, 240, 616, 260], occluded=False, truncated=False),
            # 3. Small distant traffic sign missed by detector at night (20x25=500 px^2) -> MUST NOT trigger GHOST_BOX
            BBoxAnnotation(ann_id=12, category="traffic sign", bbox=[810, 230, 830, 255], occluded=False, truncated=False),
            # 4. Large sky reflection ghost box (90x80=7200 px^2, y2=210 < 0.40*720) -> MUST trigger GHOST_BOX
            BBoxAnnotation(ann_id=13, category="car", bbox=[350, 130, 440, 210], occluded=False, truncated=False),
        ],
        predictions=[
            ModelPrediction(
                pred_id=1,
                category="car",
                bbox=[190, 385, 315, 465],
                confidence=0.89,
                class_probs={"car": 0.89, "__votes__": 3.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
            ),
            ModelPrediction(
                pred_id=2,
                category="traffic sign",
                bbox=[597, 237, 619, 263],
                confidence=0.84,
                class_probs={"traffic sign": 0.84, "__votes__": 2.0, "__vote_ratio__": 0.67, "__has_yolo__": 1.0},
            ),
        ],
    )
    _, reasons = evaluate_cccl_frame(frame, cfg)
    by_type_id = {(r.issue_type, r.annotation_id) for r in reasons}

    assert ("BOUNDARY_MISMATCH", 10) in by_type_id
    assert ("BOUNDARY_MISMATCH", 11) not in by_type_id
    assert ("GHOST_BOX", 12) not in by_type_id
    assert ("GHOST_BOX", 13) not in by_type_id
    assert not any(r.issue_type == "MISSING_OBJECT" for r in reasons)

    cfg["signals"]["enable_ghost_box_alerts"] = True
    _, reasons_enabled = evaluate_cccl_frame(frame, cfg)
    by_type_id_enabled = {(r.issue_type, r.annotation_id) for r in reasons_enabled}
    assert ("GHOST_BOX", 12) not in by_type_id_enabled
    assert ("GHOST_BOX", 13) in by_type_id_enabled

