"""Integration & End-to-End MVP tests: CVAT XML bridge, active calibration, visual overlay, and M13 metrics."""

from __future__ import annotations

import json
from pathlib import Path

from src.cli import run_full_benchmark_pipeline
from src.cvat_bridge.client import export_frames_to_cvat_xml, parse_cvat_xml
from src.data.error_simulator import generate_synthetic_bdd100k_benchmark
from src.ranker.triage_queue import build_cvat_deep_link, recompute_queue_with_dismissed_patterns
from src.schemas import RankedFrameResult, SuspectRegion
from src.visualizer import render_spotlight_overlay


def test_cvat_xml_roundtrip_and_deeplink(tmp_path: Path) -> None:
    clean_frames, _, _ = generate_synthetic_bdd100k_benchmark(n_frames=8, seed=7)
    xml_file = tmp_path / "cvat_export.xml"
    export_frames_to_cvat_xml(clean_frames, xml_file)

    parsed = parse_cvat_xml(xml_file)
    assert len(parsed) == 8
    assert parsed[0].image_id == clean_frames[0].image_id
    assert len(parsed[0].annotations) == len(clean_frames[0].annotations)
    assert parsed[0].annotations[0].occluded == clean_frames[0].annotations[0].occluded

    url = build_cvat_deep_link("https://app.cvat.ai/", task_id=55, job_id=88, cvat_frame=14)
    assert url == "https://app.cvat.ai/tasks/55/jobs/88?frame=14"


def test_active_false_alarm_pattern_suppression_reorders_queue() -> None:
    q = [
        RankedFrameResult(
            rank=1,
            image_id="false_alarm_heavy.jpg",
            cvat_frame=0,
            risk_score=88.0,
            raw_prob=0.88,
            priority_tier="CRITICAL",
            estimated_manual_sec=25.0,
            estimated_spotlight_sec=14.0,
            cvat_url="https://app.cvat.ai/tasks/1/jobs/1?frame=0",
            reasons=[
                SuspectRegion(
                    issue_type="MISSING_OBJECT",
                    severity="HIGH",
                    risk_contribution=65.0,
                    bbox_hint=[100, 400, 180, 470],
                    annotation_id=None,
                    target_class="car",
                    pattern_key="MISSING_OBJECT:car:night",
                    message_vi="Bóng kính phản chiếu",
                )
            ],
        ),
        RankedFrameResult(
            rank=2,
            image_id="real_bug.jpg",
            cvat_frame=1,
            risk_score=76.0,
            raw_prob=0.76,
            priority_tier="CRITICAL",
            estimated_manual_sec=25.0,
            estimated_spotlight_sec=14.0,
            cvat_url="https://app.cvat.ai/tasks/1/jobs/1?frame=1",
            reasons=[
                SuspectRegion(
                    issue_type="OCCLUSION_CONFLICT",
                    severity="MEDIUM",
                    risk_contribution=25.0,
                    bbox_hint=[300, 400, 450, 500],
                    annotation_id=2,
                    target_class="car",
                    pattern_key="OCCLUSION_CONFLICT:car",
                    message_vi="Sai cờ occluded",
                )
            ],
        ),
    ]
    updated = recompute_queue_with_dismissed_patterns(q, {"MISSING_OBJECT:car:night"})
    assert updated[0].image_id == "real_bug.jpg"
    assert updated[1].image_id == "false_alarm_heavy.jpg"
    assert updated[1].risk_score < 25.0


def test_end_to_end_mvp_benchmark_beats_all_baselines(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    summary = run_full_benchmark_pipeline(
        n_frames=250,
        error_rate=0.25,
        data_dir=data_dir,
        output_dir=out_dir,
        seed=42,
    )

    comp = {row["method"]: row for row in summary["comparison"]}
    rand_r20 = comp["Baseline 1: Random Spot-Check 20%"]["error_recall_at_20pct"]
    box_r20 = comp["Baseline 2: Box-Count Heuristic"]["error_recall_at_20pct"]
    naive_r20 = comp["Baseline 3: Single-Model YOLO (Naive)"]["error_recall_at_20pct"]
    pilot = comp["Pilot: SpotlightQC (4-Signal + GBDT)"]
    pilot_r20 = pilot["error_recall_at_20pct"]
    pilot_time_saved = pilot["review_time_saved_top20_pct"]

    # Core M13 quantitative guarantees
    assert pilot_r20 > rand_r20 + 40.0
    assert pilot_r20 > box_r20 + 25.0
    assert pilot_r20 > naive_r20 + 8.0
    assert pilot_r20 >= 75.0
    assert pilot_time_saved >= 60.0

    # Verify Ranked Review Queue JSON output & Vietnamese explanations
    queue_data = json.loads((out_dir / "ranked_review_queue.json").read_text(encoding="utf-8"))
    assert len(queue_data) == 250
    assert queue_data[0]["rank"] == 1
    assert queue_data[0]["risk_score"] >= queue_data[-1]["risk_score"]
    assert len(queue_data[0]["reasons"]) >= 1
    assert "tasks/" in queue_data[0]["cvat_url"]

    # Verify Spotlight overlay renders cleanly to 1280x720 RGB image
    clean_frames, _, _ = generate_synthetic_bdd100k_benchmark(n_frames=2, seed=42)
    dummy_res = RankedFrameResult(
        rank=1,
        image_id=clean_frames[0].image_id,
        cvat_frame=0,
        risk_score=85.0,
        raw_prob=0.85,
        priority_tier="CRITICAL",
        estimated_manual_sec=22.0,
        estimated_spotlight_sec=11.0,
        cvat_url="https://app.cvat.ai/tasks/101/jobs/201?frame=0",
        reasons=[
            SuspectRegion(
                issue_type="MISSING_OBJECT",
                severity="CRITICAL",
                risk_contribution=42.0,
                bbox_hint=[500.0, 390.0, 560.0, 510.0],
                annotation_id=None,
                target_class="pedestrian",
                pattern_key="MISSING_OBJECT:pedestrian:daytime",
                message_vi="Nghi bỏ sót pedestrian",
            )
        ],
    )
    img = render_spotlight_overlay(clean_frames[0], dummy_res, enable_spotlight=True)
    assert img.size == (1280, 720)
    assert img.mode == "RGB"
