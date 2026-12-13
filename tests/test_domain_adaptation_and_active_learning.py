"""Unit & integration tests for Domain Adaptation (t_{c,d}, Covariate Shift) and Online Active Learning."""

from __future__ import annotations

import numpy as np

from src.config import load_config
from src.ranker.active_learning import (
    ActiveLabelCleaningEngine,
    simulate_active_learning_session,
)
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.schemas import (
    BBoxAnnotation,
    ErrorGroundTruth,
    FrameRecord,
    ModelPrediction,
    RankedFrameResult,
    SceneAttributes,
    SuspectRegion,
)
from src.signals.domain_adaptation import (
    assign_frame_domain,
    compute_covariate_shift_weights,
    estimate_domain_cleanlab_thresholds,
    resolve_cleanlab_threshold,
)
from src.signals.extractor import extract_batch_signals


def test_domain_assignment_and_empirical_bayes_cleanlab_thresholds() -> None:
    cfg = load_config()
    assert (
        assign_frame_domain(SceneAttributes(weather="rainy", timeofday="daytime", brightness=130.0))
        == "adverse_weather"
    )
    assert assign_frame_domain(SceneAttributes(weather="clear", timeofday="night", brightness=45.0)) == "night_clear"
    assert assign_frame_domain(SceneAttributes(weather="clear", timeofday="dawn/dusk", brightness=90.0)) == "dawn_dusk"
    assert (
        assign_frame_domain(SceneAttributes(weather="clear", timeofday="daytime", brightness=150.0)) == "daytime_clear"
    )
    # Optical fallback when timeofday is daytime/unknown but image is very dark
    assert assign_frame_domain(SceneAttributes(weather="clear", timeofday="daytime", brightness=52.0)) == "night_clear"

    frames: list[FrameRecord] = []
    # 20 daytime frames with high detector confidence (~0.84) + 20 night frames with lower detector confidence (~0.56)
    for i in range(20):
        frames.append(
            FrameRecord(
                image_id=f"day_{i}.jpg",
                cvat_frame=i,
                scene_attrs=SceneAttributes(timeofday="daytime", weather="clear", brightness=145.0),
                annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[100, 360, 260, 470])],
                predictions=[ModelPrediction(pred_id=1, category="car", bbox=[102, 362, 258, 468], confidence=0.84)],
            )
        )
    for i in range(20):
        frames.append(
            FrameRecord(
                image_id=f"night_{i}.jpg",
                cvat_frame=20 + i,
                scene_attrs=SceneAttributes(timeofday="night", weather="clear", brightness=42.0),
                annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[100, 360, 260, 470])],
                predictions=[ModelPrediction(pred_id=1, category="car", bbox=[102, 362, 258, 468], confidence=0.56)],
            )
        )

    t_strat = estimate_domain_cleanlab_thresholds(frames, cfg, shrinkage_tau=8.0)
    assert "__global__" in t_strat
    assert t_strat["night_clear"]["car"] < t_strat["__global__"]["car"] < t_strat["daytime_clear"]["car"]

    # Rare domain (0 samples in adverse_weather) must safely shrink to global threshold
    assert abs(t_strat["adverse_weather"]["car"] - t_strat["__global__"]["car"]) < 1e-6

    # Verify seamless resolution for both stratified and flat legacy threshold maps
    assert resolve_cleanlab_threshold(t_strat, frames[25], "car") == t_strat["night_clear"]["car"]
    assert resolve_cleanlab_threshold({"car": 0.65}, frames[25], "car") == 0.65


def test_covariate_shift_weights_and_domain_adapted_ranker() -> None:
    cfg = load_config()
    rng = np.random.default_rng(7)
    source_frames: list[FrameRecord] = []
    source_gts: list[ErrorGroundTruth] = []
    target_frames: list[FrameRecord] = []

    # Source: mostly daytime (85% day, 15% night); Target: 90% night/rain
    for i in range(40):
        is_night = i >= 34
        is_err = i % 4 == 0
        anns = [BBoxAnnotation(ann_id=1, category="car", bbox=[120, 380, 260, 470])]
        preds = [ModelPrediction(pred_id=1, category="car", bbox=[120, 380, 260, 470], confidence=0.88)]
        if is_err:
            preds.append(
                ModelPrediction(
                    pred_id=2,
                    category="pedestrian",
                    bbox=[520, 390, 575, 510],
                    confidence=0.86,
                    class_probs={"pedestrian": 0.86, "__votes__": 3.0, "__vote_ratio__": 1.0, "__has_yolo__": 1.0},
                )
            )
        source_frames.append(
            FrameRecord(
                image_id=f"src_{i:02d}.jpg",
                cvat_frame=i,
                scene_attrs=SceneAttributes(
                    timeofday="night" if is_night else "daytime",
                    weather="rainy" if is_night else "clear",
                    brightness=42.0 if is_night else 148.0,
                    glare_ratio=0.11 if is_night else 0.01,
                    annotation_time_sec=float(rng.uniform(12.0, 28.0)),
                ),
                annotations=anns,
                predictions=preds,
            )
        )
        source_gts.append(
            ErrorGroundTruth(image_id=f"src_{i:02d}.jpg", has_error=is_err, has_safety_critical_error=is_err)
        )

    for j in range(24):
        target_frames.append(
            FrameRecord(
                image_id=f"tgt_{j:02d}.jpg",
                cvat_frame=j,
                scene_attrs=SceneAttributes(
                    timeofday="night",
                    weather="rainy" if j % 2 == 0 else "clear",
                    brightness=40.0,
                    glare_ratio=0.12,
                    annotation_time_sec=25.0,
                ),
                annotations=[BBoxAnnotation(ann_id=1, category="car", bbox=[120, 380, 260, 470])],
                predictions=[ModelPrediction(pred_id=1, category="car", bbox=[120, 380, 260, 470], confidence=0.82)],
            )
        )

    src_df, _ = extract_batch_signals(source_frames, cfg)
    tgt_df, _ = extract_batch_signals(target_frames, cfg)

    w_da = compute_covariate_shift_weights(src_df, tgt_df)
    assert len(w_da) == len(src_df)
    assert abs(float(np.mean(w_da)) - 1.0) < 0.05
    # Night source samples (indices 34..39) must receive higher importance weight toward Night target domain!
    assert float(np.mean(w_da[34:])) > float(np.mean(w_da[:34]))

    ranker = SpotlightQCMetaRanker(random_state=42)
    ranker.fit_domain_adapted(src_df, source_gts, tgt_df)
    probs, uncs = ranker.predict_scores_with_uncertainty(src_df)
    assert len(probs) == len(src_df) and len(uncs) == len(src_df)
    assert np.all((probs > 0.0) & (probs < 1.0))
    assert np.all((uncs >= 0.01) & (uncs <= 0.99))


def test_online_active_learning_reranking_and_sequential_lift() -> None:
    cfg = load_config()
    frames: list[FrameRecord] = []
    gts: list[ErrorGroundTruth] = []

    # Build 100 frames:
    # - 18 frames with high initial score BUT systematic false-alarm pattern (MISSING_OBJECT:traffic sign:night)
    # - 20 frames with true errors (OCCLUSION_CONFLICT:car) initially scored slightly below the false alarms
    # - 62 clean normal frames
    base_probs = np.zeros(100, dtype=np.float64)
    uncs = np.full(100, 0.25, dtype=np.float64)
    base_queue: list[RankedFrameResult] = []
    rows = []

    for i in range(100):
        iid = f"al_{i:03d}.jpg"
        if i < 18:
            is_err = False
            p0 = 0.86 - 0.004 * i
            pk = "MISSING_OBJECT:traffic sign:night"
            itype = "MISSING_OBJECT"
            occ_cnt = 0.0
            ov_cnt = 2.0
        elif i < 38:
            is_err = True
            p0 = 0.74 - 0.004 * (i - 18)
            pk = "OCCLUSION_CONFLICT:car"
            itype = "OCCLUSION_CONFLICT"
            occ_cnt = 1.0
            ov_cnt = 0.0
        else:
            is_err = False
            p0 = 0.12
            pk = "COMPLEX_SCENE:daytime:clear"
            itype = "HIGH_COMPLEXITY_SCENE"
            occ_cnt = 0.0
            ov_cnt = 0.0

        base_probs[i] = p0
        uncs[i] = 0.45 if i < 38 else 0.10
        frames.append(FrameRecord(image_id=iid, cvat_frame=i))
        gts.append(ErrorGroundTruth(image_id=iid, has_error=is_err, has_safety_critical_error=is_err))
        rows.append(
            {
                "image_id": iid,
                "cccl_overlooked_cnt": ov_cnt,
                "cccl_overlooked_max": 0.75 if ov_cnt > 0 else 0.0,
                "geom_occ_conflict_count": occ_cnt,
                "geom_max_unflagged_occ_ratio": 0.62 if occ_cnt > 0 else 0.0,
                "geom_total_rule_violations": occ_cnt,
                "scene_box_count": 10.0,
                "scene_is_night": 1.0 if i < 18 else 0.0,
                "scene_is_adverse_weather": 0.0,
                "scene_hazard_index": 0.35 if i < 18 else 0.05,
                "total_suspect_regions": 1.0 if i < 38 else 0.0,
                "raw_issue_sum": 48.0 if i < 18 else (36.0 if i < 38 else 0.0),
            }
        )
        base_queue.append(
            RankedFrameResult(
                rank=i + 1,
                image_id=iid,
                cvat_frame=i,
                risk_score=round(p0 * 100.0, 2),
                raw_prob=p0,
                priority_tier="CRITICAL" if p0 >= 0.72 else "LOW",
                estimated_manual_sec=20.0,
                estimated_spotlight_sec=10.0,
                cvat_url=f"http://localhost:8080/tasks/1/jobs/1?frame={i}",
                reasons=[
                    SuspectRegion(
                        issue_type=itype,
                        severity="HIGH",
                        risk_contribution=35.0,
                        bbox_hint=[100.0, 200.0, 180.0, 280.0],
                        annotation_id=1,
                        target_class="car",
                        pattern_key=pk,
                        message_vi="Cảnh báo kiểm thử",
                    )
                ]
                if i < 38
                else [],
            )
        )

    import pandas as pd

    f_df = pd.DataFrame(rows)
    base_queue.sort(key=lambda r: r.risk_score, reverse=True)
    for rk, it in enumerate(base_queue, start=1):
        it.rank = rk

    # 1. Verify online interactive reranking (< 200ms) after 6 clicks (4 FPs dismissed, 2 TPs confirmed)
    engine = ActiveLabelCleaningEngine()
    decisions = {
        "al_000.jpg": "clean_pass",
        "al_001.jpg": "clean_pass",
        "al_002.jpg": "clean_pass",
        "al_003.jpg": "clean_pass",
        "al_018.jpg": "confirmed_bug",
        "al_019.jpg": "confirmed_bug",
    }
    reranked, meta = engine.rerank_queue_online(base_queue, f_df, base_probs, uncs, decisions)
    assert meta["elapsed_ms"] < 250.0
    assert meta["newly_promoted_to_top20"] >= 4
    assert meta["pattern_posteriors"]["MISSING_OBJECT:traffic sign:night"]["reliability_multiplier"] < 0.70
    assert meta["pattern_posteriors"]["OCCLUSION_CONFLICT:car"]["reliability_multiplier"] > 1.25
    assert len(reranked) == 100

    # 2. Verify leak-free Sequential Active Label Cleaning beats Static Top-20% under identical 20-frame budget
    sim = simulate_active_learning_session(
        frames=frames,
        feature_df=f_df,
        base_queue=base_queue,
        base_probs=base_probs,
        uncertainties=uncs,
        ground_truths=gts,
        config=cfg,
        budget_pct=20.0,
        step_size=5,
    )
    assert sim["active_metrics"]["error_recall_at_20pct"] > sim["static_metrics"]["error_recall_at_20pct"] + 25.0
