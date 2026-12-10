"""Unit tests for dynamic GuidelineProfile, .docx parser, and guideline-driven ranking."""

from __future__ import annotations

import io
from pathlib import Path
import zipfile

import numpy as np

from src.config import load_config
from src.guideline import (
    GuidelineProfile,
    apply_guideline_to_config,
    builtin_guideline_presets,
    parse_guideline_docx,
)
from src.ranker.meta_ranker import SpotlightQCMetaRanker, compute_guideline_compliance_score
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction, SceneAttributes
from src.signals.extractor import extract_batch_signals
from src.signals.sam_refiner import evaluate_sam_truncation_mask


def _build_minimal_guideline_docx_bytes() -> bytes:
    xml_doc = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:r><w:t>ANNOTATION GUIDELINE Bounding Box, Polygon &amp; Polyline</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Object instance</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Rectangle / Bounding Box</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Drivable area</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Polygon</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>area/direct, area/alternative</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p><w:r><w:t>Phần bị che khuất hoặc nằm ngoài khung hình không quá 80% cần phải được annotate.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>occluded = true</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>truncated = true</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>UNCERTAIN_CLASS</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>ATTRIBUTE_CHECK</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>LOW_VISIBILITY</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", xml_doc.encode("utf-8"))
    return buf.getvalue()


def test_parse_sample_guideline_docx() -> None:
    real_docx = Path(r"D:\Downloads\BBox_Polygon_Polyline_Annotation_Guideline_V1 (5).docx")
    src = real_docx if real_docx.exists() else _build_minimal_guideline_docx_bytes()
    profile, report = parse_guideline_docx(src)

    assert len(report["detected_bbox_classes"]) == 10
    assert "pedestrian" in profile.allowed_classes
    assert "area/direct" not in profile.allowed_classes
    assert profile.occ_max_annotate_ratio == 0.80
    assert profile.check_occluded is True
    assert profile.check_truncated is True
    assert set(profile.trunc_edges) == {"left", "right", "bottom", "top"}
    assert "ATTRIBUTE_CHECK" in report["cvat_issue_types"]


def test_guideline_disables_specific_error_and_updates_ranking() -> None:
    cfg = load_config()
    f_occ = FrameRecord(
        image_id="occ_only.jpg",
        cvat_frame=1,
        width=1280,
        height=720,
        scene_attrs=SceneAttributes(weather="clear", timeofday="daytime"),
        annotations=[
            BBoxAnnotation(ann_id=1, category="car", bbox=[200.0, 300.0, 340.0, 420.0], occluded=False),
            BBoxAnnotation(ann_id=2, category="car", bbox=[190.0, 310.0, 360.0, 460.0], occluded=False),
        ],
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[190.0, 310.0, 360.0, 460.0], confidence=0.90, source="full"),
        ],
    )
    f_miss = FrameRecord(
        image_id="miss_only.jpg",
        cvat_frame=2,
        width=1280,
        height=720,
        scene_attrs=SceneAttributes(weather="clear", timeofday="daytime"),
        annotations=[
            BBoxAnnotation(ann_id=1, category="car", bbox=[100.0, 350.0, 220.0, 440.0], occluded=False),
        ],
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[100.0, 350.0, 220.0, 440.0], confidence=0.90, source="full"),
            ModelPrediction(pred_id=2, category="car", bbox=[500.0, 350.0, 620.0, 450.0], confidence=0.88, source="full"),
            ModelPrediction(pred_id=3, category="car", bbox=[500.0, 350.0, 620.0, 450.0], confidence=0.86, source="sahi"),
        ],
    )

    p_no_occ = GuidelineProfile(
        enabled_checks={"MISSING_OBJECT": True, "OCCLUSION_CONFLICT": False},
    )
    df1, r1 = extract_batch_signals([f_occ, f_miss], cfg, guideline=p_no_occ)
    assert all(r.issue_type != "OCCLUSION_CONFLICT" for r in r1["occ_only.jpg"])
    assert any(r.issue_type == "MISSING_OBJECT" for r in r1["miss_only.jpg"])

    p_attr_heavy = GuidelineProfile(
        scoring_weights={"completeness": 0.1, "taxonomy": 1.0, "geometry": 1.0, "attributes": 3.5, "safety_vru_mult": 1.0, "low_vis_boost": 1.0}
    )
    df2, r2 = extract_batch_signals([f_occ, f_miss], cfg, guideline=p_attr_heavy)
    assert any(r.issue_type == "OCCLUSION_CONFLICT" for r in r2["occ_only.jpg"])

    sc_no_occ = compute_guideline_compliance_score(df1, r1, p_no_occ)
    sc_attr_heavy = compute_guideline_compliance_score(df2, r2, p_attr_heavy)
    assert sc_no_occ[1] > sc_no_occ[0]
    assert sc_attr_heavy[0] > sc_attr_heavy[1]


def test_guideline_trunc_edges_and_size_filter() -> None:
    mask = np.zeros((100, 200), dtype=bool)
    mask[0:40, 50:120] = True  # touches ONLY top edge (y=0)

    ok_no_top, _ = evaluate_sam_truncation_mask(
        mask, [50.0, 0.0, 120.0, 40.0], fw=200, fh=100, trunc_edges=["left", "right", "bottom"], min_span_ratio=0.3, min_border_px=20.0
    )
    ok_with_top, _ = evaluate_sam_truncation_mask(
        mask, [50.0, 0.0, 120.0, 40.0], fw=200, fh=100, trunc_edges=["left", "right", "bottom", "top"], min_span_ratio=0.3, min_border_px=20.0
    )
    assert ok_no_top is False
    assert ok_with_top is True

    cfg = load_config()
    small_miss = FrameRecord(
        image_id="small_miss.jpg",
        cvat_frame=1,
        width=1280,
        height=720,
        annotations=[],
        predictions=[
            ModelPrediction(pred_id=1, category="car", bbox=[100.0, 350.0, 122.0, 372.0], confidence=0.88, source="full"),
            ModelPrediction(pred_id=2, category="car", bbox=[100.0, 350.0, 122.0, 372.0], confidence=0.86, source="sahi"),
        ],
    )
    p32 = GuidelineProfile(min_box_px=32.0)
    _, r32 = extract_batch_signals([small_miss], cfg, guideline=p32)
    assert len(r32["small_miss.jpg"]) == 0


def test_sam_refiner_continuous_features_present() -> None:
    cfg = load_config()
    frame = FrameRecord(
        image_id="feat_chk.jpg",
        cvat_frame=1,
        width=1280,
        height=720,
        annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[100.0, 300.0, 220.0, 400.0])],
        predictions=[],
    )
    df, _ = extract_batch_signals([frame], cfg, guideline=builtin_guideline_presets()["v1_balanced"])
    for col in (
        "sam_trunc_max_span",
        "sam_trunc_min_dist",
        "sam_occ_max_fg_ratio",
        "sam_occ_max_core_ratio",
        "guideline_weighted_risk",
    ):
        assert col in df.columns
    ranker = SpotlightQCMetaRanker()
    assert "sam_occ_max_fg_ratio" in ranker.feature_cols
