"""Unit tests for SpotlightQC visual overlays, side-by-side comparison, and zoomed crops."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageStat

from src.schemas import (
    BBoxAnnotation,
    FrameRecord,
    ModelPrediction,
    RankedFrameResult,
    SuspectRegion,
)
from src.visualizer import (
    render_gt_error_crop,
    render_issue_zoom_comparison,
    render_side_by_side_full,
    render_spotlight_overlay,
)


def _mean_luma(img: Image.Image) -> float:
    return float(ImageStat.Stat(img.convert("L")).mean[0])


def _make_sample_frame(img_path: Path, brightness_rgb: tuple[int, int, int]) -> FrameRecord:
    img = Image.new("RGB", (640, 360), brightness_rgb)
    img.save(img_path)
    return FrameRecord(
        image_id=img_path.name,
        cvat_frame=1,
        width=640,
        height=360,
        image_path=str(img_path),
        annotations=[
            BBoxAnnotation(ann_id=1, category="car", bbox=[100.0, 120.0, 220.0, 200.0], occluded=False, truncated=False),
            BBoxAnnotation(ann_id=2, category="traffic light", bbox=[300.0, 80.0, 312.0, 92.0], occluded=False, truncated=False),
            BBoxAnnotation(ann_id=3, category="car", bbox=[0.0, 150.0, 70.0, 240.0], occluded=False, truncated=False),
            BBoxAnnotation(ann_id=4, category="pedestrian", bbox=[160.0, 130.0, 210.0, 210.0], occluded=False, truncated=False),
        ],
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[108.0, 124.0, 232.0, 204.0], confidence=0.88, source="full"),
            ModelPrediction(pred_id=2, category="traffic sign", bbox=[299.0, 79.0, 313.0, 93.0], confidence=0.82, source="sahi"),
            ModelPrediction(pred_id=3, category="pedestrian", bbox=[450.0, 140.0, 475.0, 210.0], confidence=0.91, source="full"),
        ],
    )


def _make_sample_result(image_id: str) -> RankedFrameResult:
    return RankedFrameResult(
        rank=1,
        image_id=image_id,
        cvat_frame=1,
        risk_score=91.5,
        raw_prob=0.915,
        priority_tier="CRITICAL",
        estimated_manual_sec=20.0,
        estimated_spotlight_sec=6.0,
        cvat_url="http://localhost:8080/tasks/1/jobs/1?frame=1",
        reasons=[
            SuspectRegion(
                issue_type="CLASS_CONFUSION",
                severity="HIGH",
                risk_contribution=28.0,
                bbox_hint=[300.0, 80.0, 312.0, 92.0],
                annotation_id=2,
                target_class="traffic sign",
                pattern_key="CLASS_CONFUSION|traffic light|traffic sign",
                message_vi="Nghi nhầm traffic light thành traffic sign",
            ),
            SuspectRegion(
                issue_type="BOUNDARY_MISMATCH",
                severity="HIGH",
                risk_contribution=24.0,
                bbox_hint=[100.0, 120.0, 220.0, 200.0],
                annotation_id=1,
                target_class="car",
                pattern_key="BOUNDARY_MISMATCH|car",
                message_vi="Khung lệch so với AI",
            ),
            SuspectRegion(
                issue_type="MISSING_OBJECT",
                severity="CRITICAL",
                risk_contribution=30.0,
                bbox_hint=[450.0, 140.0, 475.0, 210.0],
                annotation_id=None,
                target_class="pedestrian",
                pattern_key="MISSING_OBJECT|pedestrian",
                message_vi="Nghi bỏ sót pedestrian",
            ),
            SuspectRegion(
                issue_type="TRUNCATION_CONFLICT",
                severity="MEDIUM",
                risk_contribution=15.0,
                bbox_hint=[0.0, 150.0, 70.0, 240.0],
                annotation_id=3,
                target_class="car",
                pattern_key="TRUNCATION_CONFLICT|car",
                message_vi="Chạm mép ảnh trái nhưng chưa bật truncated",
            ),
            SuspectRegion(
                issue_type="OCCLUSION_CONFLICT",
                severity="MEDIUM",
                risk_contribution=14.0,
                bbox_hint=[160.0, 130.0, 210.0, 210.0],
                annotation_id=4,
                target_class="pedestrian",
                pattern_key="OCCLUSION_CONFLICT|pedestrian",
                message_vi="Chồng lấn với box khác nhưng chưa bật occluded",
            ),
        ],
    )


def test_spotlight_overlay_backward_compatible_and_auto_brighten(tmp_path: Path) -> None:
    dark_path = tmp_path / "dark_scene.jpg"
    dark_frame = _make_sample_frame(dark_path, (18, 20, 26))
    dark_res = _make_sample_result(dark_frame.image_id)

    plain = render_spotlight_overlay(dark_frame, dark_res, enable_spotlight=False, show_human_boxes=False)
    spot_default = render_spotlight_overlay(dark_frame, dark_res)
    spot_bright = render_spotlight_overlay(
        dark_frame, dark_res, enable_spotlight=True, show_human_boxes=True, show_all_labels=False, auto_brighten=True
    )

    assert plain.size == (640, 360)
    assert spot_default.size == (640, 360)
    assert _mean_luma(spot_bright) > _mean_luma(spot_default) + 20.0

    bright_path = tmp_path / "day_scene.jpg"
    day_frame = _make_sample_frame(bright_path, (165, 175, 185))
    day_res = _make_sample_result(day_frame.image_id)
    day_no_boost = render_spotlight_overlay(day_frame, day_res, enable_spotlight=False, show_human_boxes=False, auto_brighten=False)
    day_auto = render_spotlight_overlay(day_frame, day_res, enable_spotlight=False, show_human_boxes=False, auto_brighten=True)
    assert abs(_mean_luma(day_auto) - _mean_luma(day_no_boost)) < 1.0


def test_side_by_side_full_matches_dimensions(tmp_path: Path) -> None:
    img_path = tmp_path / "night.jpg"
    frame = _make_sample_frame(img_path, (28, 30, 36))
    result = _make_sample_result(frame.image_id)

    left_img, right_img = render_side_by_side_full(frame, result, show_all_labels=False, auto_brighten=True)
    assert left_img.size == (640, 360)
    assert right_img.size == (640, 360)
    assert left_img.tobytes() != right_img.tobytes()


def test_zoom_comparison_all_issue_types_and_tiny_edge_boxes(tmp_path: Path) -> None:
    img_path = tmp_path / "night_zoom.jpg"
    frame = _make_sample_frame(img_path, (24, 26, 32))
    result = _make_sample_result(frame.image_id)

    for idx, reason in enumerate(result.reasons, start=1):
        comp = render_issue_zoom_comparison(frame, reason, idx=idx, auto_brighten=True, panel_size=(360, 250))
        assert comp["raw_crop"].size == (360, 250)
        assert comp["human_crop"].size == (360, 250)
        assert comp["ai_crop"].size == (360, 250)
        assert comp["was_brightened"] is True
        assert comp["raw_crop"].tobytes() != comp["ai_crop"].tobytes()
        cx1, cy1, cx2, cy2 = comp["crop_box"]
        assert 0 <= cx1 < cx2 <= 640
        assert 0 <= cy1 < cy2 <= 360


def test_render_gt_error_crop(tmp_path: Path) -> None:
    img_path = tmp_path / "gt_crop.jpg"
    frame = _make_sample_frame(img_path, (25, 25, 30))

    pair = render_gt_error_crop(
        frame,
        {
            "type": "CLASS_CONFUSION",
            "from_category": "traffic sign",
            "to_category": "traffic light",
            "bbox": [300.0, 80.0, 312.0, 92.0],
        },
        auto_brighten=True,
        panel_size=(320, 220),
    )
    assert pair is not None
    raw_g, gt_g = pair
    assert raw_g.size == (320, 220)
    assert gt_g.size == (320, 220)
    assert raw_g.tobytes() != gt_g.tobytes()
    assert render_gt_error_crop(frame, {"type": "MISSING_OBJECT"}) is None
