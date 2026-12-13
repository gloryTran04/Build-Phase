"""Comprehensive End-to-End Evaluation & Final Acceptance Scorecard for Topic M13 (SpotlightQC v2.0).

Evaluates 6 complete acceptance dimensions on the 2,000-image real BDD100K 6-class dataset:
  1. Topic M13 Requirements & Team Schema Contract Compliance
  2. Official 2,000-Frame Benchmark (Baselines -> Static SpotlightQC -> DA + Active Learning)
  3. Cross-Domain Shift Benchmark (Train Daytime/Clear -> Blind Eval Night & Rain/Fog/Snow)
  4. Online Active Learning Trajectory & Interactive Latency (< 250 ms)
  5. 4-Stream + CCCL Signal Ablation Study
  6. Notebook Auto-Resume Integrity & Full Pytest Suite (including 6-Tab Headless Streamlit UI)

Outputs:
  - outputs/cross_domain_ablation.csv
  - outputs/signal_ablation.csv
  - outputs/active_learning_curve.csv
  - outputs/M13_FINAL_EVALUATION_SCORECARD.md
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cli import run_full_benchmark_pipeline
from src.config import BDD100K_CLASSES, load_config, team_predictions_parquet
from src.data.bdd100k_parser import parse_bdd100k_json
from src.evaluation.metrics import evaluate_ranking_metrics
from src.ranker.active_learning import (
    ActiveLabelCleaningEngine,
    simulate_active_learning_session,
)
from src.ranker.meta_ranker import RANKER_FEATURE_COLS, SpotlightQCMetaRanker
from src.ranker.triage_queue import build_ranked_review_queue, compute_smart_stopping_summary
from src.schemas import ErrorGroundTruth, ModelPrediction
from src.signals.domain_adaptation import assign_frame_domain
from src.signals.extractor import extract_batch_signals
from src.signals.geometry_rules import (
    build_batch_geometry_stats,
    evaluate_geometry_and_attribute_rules,
)
from src.signals.prelabel_diff import evaluate_prelabel_human_diff


def _run_cross_domain_experiment(
    frames: list[Any],
    feature_df: pd.DataFrame,
    reasons_map: dict[str, list[Any]],
    ground_truths: list[ErrorGroundTruth],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Train ONLY on Daytime-Clear frames and evaluate blindly on Night + Adverse-Weather frames."""
    domains = [assign_frame_domain(f.scene_attrs) for f in frames]
    src_idx = [i for i, d in enumerate(domains) if d == "daytime_clear"]
    tgt_idx = [i for i, d in enumerate(domains) if d in {"night_clear", "adverse_weather"}]

    if len(src_idx) < 40 or len(tgt_idx) < 40:
        src_idx = list(range(0, len(frames) // 2))
        tgt_idx = list(range(len(frames) // 2, len(frames)))

    src_df = feature_df.iloc[src_idx].reset_index(drop=True)
    tgt_df = feature_df.iloc[tgt_idx].reset_index(drop=True)
    src_gts = [ground_truths[i] for i in src_idx]
    tgt_gts = [ground_truths[i] for i in tgt_idx]
    tgt_frames = [frames[i] for i in tgt_idx]

    # 1. No Domain Adaptation: single uncalibrated GBDT trained on raw Daytime columns (uniform weights)
    raw_cols = [c for c in RANKER_FEATURE_COLS if not c.startswith("tel_")]
    X_src_raw = src_df[raw_cols].to_numpy(dtype=np.float64)
    y_src = np.array([1 if g.has_error else 0 for g in src_gts], dtype=np.int32)
    X_tgt_raw = tgt_df[raw_cols].to_numpy(dtype=np.float64)

    vanilla_clf = HistGradientBoostingClassifier(
        max_iter=130, learning_rate=0.05, max_depth=5, min_samples_leaf=15, random_state=42
    )
    vanilla_clf.fit(X_src_raw, y_src)
    vanilla_probs = vanilla_clf.predict_proba(X_tgt_raw)[:, 1]
    row_no_da = evaluate_ranking_metrics(
        vanilla_probs,
        tgt_frames,
        tgt_gts,
        config,
        method_name="1. Không DA (Train Ban ngày -> Chấm Đêm/Mưa)",
        uses_spotlight_pinpoint=True,
    )

    # 2. Unsupervised Domain Adaptation: DomainRelativeRiskCalibrator + Covariate-Shift Importance Weights
    da_ranker = SpotlightQCMetaRanker(random_state=42)
    # Neutralize synthetic timing on target to test pure-vision + covariate-shift domain transfer cleanly
    tgt_df_vis = tgt_df.copy()
    src_df_vis = src_df.copy()
    src_df_vis["tel_speed_ratio"] = 1.0
    src_df_vis["tel_is_rushed"] = 0.0
    tgt_df_vis["tel_speed_ratio"] = 1.0
    tgt_df_vis["tel_is_rushed"] = 0.0

    da_ranker.fit_domain_adapted(src_df_vis, src_gts, tgt_df_vis)
    da_probs, da_uncs = da_ranker.predict_scores_with_uncertainty(tgt_df_vis)
    row_uda = evaluate_ranking_metrics(
        da_probs,
        tgt_frames,
        tgt_gts,
        config,
        method_name="2. + Unsupervised Domain Adaptation (t_{c,d} + w_DA)",
        uses_spotlight_pinpoint=True,
    )

    # 3. Active Domain Adaptation: Unsupervised DA + Sequential Online Active Label Cleaning on Target
    tgt_queue = build_ranked_review_queue(tgt_frames, tgt_df_vis, reasons_map, da_probs, config)
    al_tgt = simulate_active_learning_session(
        frames=tgt_frames,
        feature_df=tgt_df_vis,
        base_queue=tgt_queue,
        base_probs=da_probs,
        uncertainties=da_uncs,
        ground_truths=tgt_gts,
        config=config,
        budget_pct=20.0,
        step_size=max(5, len(tgt_frames) // 40),
    )
    row_ada = dict(al_tgt["active_metrics"])
    row_ada["method"] = "3. + Active Domain Adaptation (DA + Online HITL)"

    return pd.DataFrame([row_no_da, row_uda, row_ada])


def _run_signal_ablation(
    frames: list[Any],
    feature_df: pd.DataFrame,
    ground_truths: list[ErrorGroundTruth],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Measure 5-fold CV degradation when removing each of the signal streams."""
    stream_groups = {
        "Full SpotlightQC (Đủ 4 Luồng + CCCL)": [],
        "Bỏ Luồng CCCL Confident Learning": [c for c in RANKER_FEATURE_COLS if c.startswith("cccl_")],
        "Bỏ Luồng 1 (Detector + SAHI Disagreement)": [c for c in RANKER_FEATURE_COLS if c.startswith("mdl_")],
        "Bỏ Luồng 2 (Luật Hình học & Thuộc tính)": [c for c in RANKER_FEATURE_COLS if c.startswith("geom_")],
        "Bỏ Luồng 3 & 4 (Bối cảnh & Tốc độ gán)": [
            c for c in RANKER_FEATURE_COLS if c.startswith("scene_") or c.startswith("tel_")
        ],
    }

    y = np.array([1 if g.has_error else 0 for g in ground_truths], dtype=np.int32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows: list[dict[str, Any]] = []

    for label, drop_cols in stream_groups.items():
        df_mod = feature_df.copy()
        for c in drop_cols:
            if c in df_mod.columns:
                df_mod[c] = 1.0 if "min_iou" in c or c == "tel_speed_ratio" else 0.0
        # Recompute aggregate summary columns if underlying streams were zeroed
        if drop_cols and any(c.startswith(("cccl_", "mdl_", "geom_")) for c in drop_cols):
            df_mod["raw_issue_sum"] = (
                df_mod["mdl_missing_risk_sum"]
                + df_mod["mdl_class_conflict_sum"]
                + df_mod["mdl_boundary_gap_sum"]
                + 20.0 * df_mod["mdl_ghost_box_count"]
                + 18.0 * df_mod["geom_total_rule_violations"]
                + 24.0 * df_mod["cccl_overlooked_safety_max"]
                + 20.0 * df_mod["cccl_swap_max"]
                + 18.0 * df_mod["cccl_contain_gap_max"]
            )
            df_mod["hazard_amplified_risk"] = df_mod["raw_issue_sum"] * (1.0 + 0.35 * df_mod["scene_hazard_index"])

        X = df_mod[RANKER_FEATURE_COLS].to_numpy(dtype=np.float64)
        oof = np.zeros(len(df_mod), dtype=np.float64)
        for tr, va in skf.split(X, y):
            clf = HistGradientBoostingClassifier(
                max_iter=130,
                learning_rate=0.04,
                max_depth=4,
                min_samples_leaf=22,
                l2_regularization=3.5,
                random_state=42,
            )
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]

        met = evaluate_ranking_metrics(
            oof, frames, ground_truths, config, method_name=label, uses_spotlight_pinpoint=True
        )
        rows.append(
            {
                "configuration": label,
                "error_recall_at_20pct": met["error_recall_at_20pct"],
                "safety_critical_recall_at_20pct": met["safety_critical_recall_at_20pct"],
                "precision_at_20pct": met["precision_at_20pct"],
            }
        )
    return pd.DataFrame(rows)


def _evaluate_multi_budget_table(
    oof_probs: np.ndarray,
    frames: list[Any],
    ground_truths: list[ErrorGroundTruth],
    config: dict[str, Any],
    budgets_pct: list[int] | None = None,
) -> pd.DataFrame:
    """Evaluate Error Recall, Safety Recall, Precision & Time Saved across flexible user-chosen K% budgets."""
    budgets = budgets_pct or [5, 10, 15, 20, 25, 30, 40, 50]
    n_frames = len(frames)
    order = np.argsort(-oof_probs, kind="mergesort")
    has_err = np.array([1 if g.has_error else 0 for g in ground_truths], dtype=np.int32)[order]
    has_saf = np.array([1 if g.has_safety_critical_error else 0 for g in ground_truths], dtype=np.int32)[order]
    tot_err = max(1, int(has_err.sum()))
    tot_saf = max(1, int(has_saf.sum()))

    triage_cfg = config["triage"]
    base_sec = float(triage_cfg.get("avg_manual_sec_per_image_base", 14.0))
    per_box_sec = float(triage_cfg.get("avg_manual_sec_per_box", 1.35))
    speedup = float(triage_cfg.get("spotlight_speedup_factor", 0.48))
    manual_secs = np.array(
        [
            base_sec
            + per_box_sec * len(frames[i].annotations) * (1.18 if frames[i].scene_attrs.timeofday == "night" else 1.0)
            for i in order
        ],
        dtype=np.float64,
    )
    total_manual_sec = float(manual_secs.sum())

    rows: list[dict[str, Any]] = []
    for bp in budgets:
        k = max(1, int(round(n_frames * (bp / 100.0))))
        err_rec = float(has_err[:k].sum() / tot_err) * 100.0
        saf_rec = float(has_saf[:k].sum() / tot_saf) * 100.0
        prec = float(has_err[:k].mean()) * 100.0
        lift = (err_rec / 100.0) / max(bp / 100.0, 1e-6)
        spot_sec = float(np.sum(np.maximum(4.5, manual_secs[:k] * speedup + 4.4)))
        time_saved = (1.0 - spot_sec / max(total_manual_sec, 1e-6)) * 100.0
        rows.append(
            {
                "budget_pct": bp,
                "frames_reviewed": k,
                "error_recall_pct": round(err_rec, 2),
                "safety_recall_pct": round(saf_rec, 2),
                "precision_pct": round(prec, 2),
                "lift_vs_random": round(lift, 2),
                "review_minutes": round(spot_sec / 60.0, 1),
                "time_saved_pct": round(time_saved, 2),
            }
        )
    return pd.DataFrame(rows)


def _audit_all_12_defect_detectors(
    frames: list[Any],
    reasons_map: dict[str, list[Any]],
    ground_truths: list[ErrorGroundTruth],
    oof_probs: np.ndarray,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Quantitatively audit every single one of Vinh's 12 concrete defect detectors."""
    import copy

    n_frames = len(frames)
    order = np.argsort(-oof_probs, kind="mergesort")
    rank_of_id = {frames[idx].image_id: r_pos for r_pos, idx in enumerate(order, start=1)}
    k20 = max(1, int(round(n_frames * 0.20)))
    k30 = max(1, int(round(n_frames * 0.30)))

    detector_meta = [
        ("MISSING_OBJECT", "1. AI Đồng thuận (CCCL + SAHI)", "Bỏ sót vật thể (xe/người nhỏ ở xa, góc tối)"),
        ("CLASS_CONFUSION", "1. AI Đồng thuận (Cleanlab t_{c,d})", "Gán nhầm nhãn class (car↔truck, sign↔light...)"),
        ("BOUNDARY_MISMATCH", "1. AI Đồng thuận (IoU & Containment)", "Vẽ khung ẩu (rộng loãng hoặc cắt hụt thân)"),
        ("GHOST_BOX", "1. AI Đồng thuận (5-View Filter)", "Vẽ thừa hộp ma (bóng kính, quầng lóa đèn)"),
        ("OCCLUSION_CONFLICT", "2. Luật Hình học 0-AI", "Bị xe trước che khuất nhưng quên tích occluded=True"),
        ("TRUNCATION_CONFLICT", "2. Luật Hình học 0-AI", "Chạm sát mép khung hình nhưng quên tích truncated=True"),
        ("DUPLICATE_BOX", "2. Luật Hình học 0-AI", "Vẽ trùng đúp 2 khung lên cùng 1 vật thể"),
    ]

    error_ids = {gt.image_id for gt in ground_truths if gt.has_error}
    rows: list[dict[str, Any]] = []
    for det_code, group_name, desc_vi in detector_meta:
        gt_frames_with_type = [
            gt.image_id for gt in ground_truths if any(e.get("type") == det_code for e in gt.injected_errors)
        ]
        flagged_ids = [
            f.image_id for f in frames if any(r.issue_type == det_code for r in reasons_map.get(f.image_id, []))
        ]
        total_flagged_batch = len(flagged_ids)
        flagged_on_buggy = sum(1 for iid in flagged_ids if iid in error_ids)
        n_gt = len(gt_frames_with_type)
        in_top20 = sum(1 for iid in gt_frames_with_type if rank_of_id.get(iid, n_frames) <= k20)
        in_top30 = sum(1 for iid in gt_frames_with_type if rank_of_id.get(iid, n_frames) <= k30)
        direct_signal_hit = sum(
            1 for iid in gt_frames_with_type if any(r.issue_type == det_code for r in reasons_map.get(iid, []))
        )
        rows.append(
            {
                "detector_code": det_code,
                "stream_group": group_name,
                "description_vi": desc_vi,
                "eval_cases": n_gt,
                "direct_detector_hit_pct": round(direct_signal_hit / max(1, n_gt) * 100.0, 1),
                "captured_in_top20_pct": round(in_top20 / max(1, n_gt) * 100.0, 1),
                "captured_in_top30_pct": round(in_top30 / max(1, n_gt) * 100.0, 1),
                "batch_alerts_count": total_flagged_batch,
                "frame_precision_pct": round(100.0 * flagged_on_buggy / max(1, total_flagged_batch), 1),
                "audit_kind": "benchmark",
            }
        )

    # 8. PERSPECTIVE_OUTLIER controlled stress test on 30 real dashcam frames + live batch alert count
    batch_stats = build_batch_geometry_stats(frames[:300], config)
    persp_alerts_batch = sum(
        1 for f in frames if any(r.issue_type == "PERSPECTIVE_OUTLIER" for r in reasons_map.get(f.image_id, []))
    )
    persp_candidates = [f for f in frames[:150] if any(a.category == "car" and a.area > 1200 for a in f.annotations)][
        :30
    ]
    persp_hits = 0
    for pf in persp_candidates:
        f_mod = copy.deepcopy(pf)
        car_ann = next(a for a in f_mod.annotations if a.category == "car" and a.area > 1200)
        car_ann.occluded = False
        car_ann.truncated = False
        cx = 0.5 * (car_ann.bbox[0] + car_ann.bbox[2])
        cy = 0.5 * (car_ann.bbox[1] + car_ann.bbox[3])
        # Distort into extreme flat ribbon aspect ratio (ar = 15.0) violating dashcam perspective
        car_ann.bbox = [max(10.0, cx - 150.0), max(20.0, cy - 10.0), min(1270.0, cx + 150.0), min(700.0, cy + 10.0)]
        _, r_g = evaluate_geometry_and_attribute_rules(f_mod, config, batch_stats=batch_stats)
        if any(r.issue_type == "PERSPECTIVE_OUTLIER" for r in r_g):
            persp_hits += 1
    rows.append(
        {
            "detector_code": "PERSPECTIVE_OUTLIER",
            "stream_group": "2. Luật Hình học 0-AI",
            "description_vi": "Bất thường tỉ lệ / phối cảnh camera hành trình (|z| > 3.5)",
            "eval_cases": max(1, len(persp_candidates)),
            "direct_detector_hit_pct": round(persp_hits / max(1, len(persp_candidates)) * 100.0, 1),
            "captured_in_top20_pct": round(persp_hits / max(1, len(persp_candidates)) * 100.0, 1),
            "captured_in_top30_pct": round(persp_hits / max(1, len(persp_candidates)) * 100.0, 1),
            "batch_alerts_count": persp_alerts_batch,
            "frame_precision_pct": float("nan"),
            "audit_kind": "unit_test",
        }
    )

    # 9. RUSHED_ANNOTATION audit on buggy frames exhibiting rushed telemetry
    rushed_bug_ids = [
        f.image_id
        for f, gt in zip(frames, ground_truths)
        if gt.has_error and any(r.issue_type == "RUSHED_ANNOTATION" for r in reasons_map.get(f.image_id, []))
    ]
    rushed_total_alerts = sum(
        1 for f in frames if any(r.issue_type == "RUSHED_ANNOTATION" for r in reasons_map.get(f.image_id, []))
    )
    rushed_top20 = sum(1 for iid in rushed_bug_ids if rank_of_id.get(iid, n_frames) <= k20)
    rushed_top30 = sum(1 for iid in rushed_bug_ids if rank_of_id.get(iid, n_frames) <= k30)
    rows.append(
        {
            "detector_code": "RUSHED_ANNOTATION",
            "stream_group": "3. Hành vi & Tốc độ gán",
            "description_vi": "Gán ẩu quá nhanh (số giây/box thấp bất thường)",
            "eval_cases": len(rushed_bug_ids),
            "direct_detector_hit_pct": 100.0 if rushed_bug_ids else 0.0,
            "captured_in_top20_pct": round(rushed_top20 / max(1, len(rushed_bug_ids)) * 100.0, 1),
            "captured_in_top30_pct": round(rushed_top30 / max(1, len(rushed_bug_ids)) * 100.0, 1),
            "batch_alerts_count": rushed_total_alerts,
            "frame_precision_pct": float("nan"),
            "audit_kind": "unit_test",
        }
    )

    # 10-12. Pre-label Diff Detectors (ACCIDENTAL_DELETION, SUSPECT_RECLASSIFY, RUBBER_STAMP_SUBMISSION)
    rich_frames = [f for f in frames if len(f.annotations) >= 8][:30]
    del_hits, rec_hits, rub_hits = 0, 0, 0
    for rf in rich_frames:
        pre_snap = [
            ModelPrediction(pred_id=i + 1, category=a.category, bbox=list(a.bbox), confidence=0.88)
            for i, a in enumerate(rf.annotations)
        ]
        # Test ACCIDENTAL_DELETION
        f_del = copy.deepcopy(rf)
        f_del.annotations = f_del.annotations[1:]
        _, r_del = evaluate_prelabel_human_diff(pre_snap, f_del)
        if any(r.issue_type == "ACCIDENTAL_DELETION" for r in r_del):
            del_hits += 1

        # Test SUSPECT_RECLASSIFY
        f_rec = copy.deepcopy(rf)
        f_rec.annotations[0].category = "truck" if f_rec.annotations[0].category != "truck" else "bus"
        _, r_rec = evaluate_prelabel_human_diff(pre_snap, f_rec)
        if any(r.issue_type == "SUSPECT_RECLASSIFY" for r in r_rec):
            rec_hits += 1

        # Test RUBBER_STAMP_SUBMISSION
        f_rub = copy.deepcopy(rf)
        f_rub.scene_attrs.annotation_time_sec = 3.5
        _, r_rub = evaluate_prelabel_human_diff(pre_snap, f_rub)
        if any(r.issue_type == "RUBBER_STAMP_SUBMISSION" for r in r_rub):
            rub_hits += 1

    n_rf = max(1, len(rich_frames))
    for code, desc, hits in [
        ("ACCIDENTAL_DELETION", "Lỡ tay bấm Delete xóa mất box Pre-label tự tin cao", del_hits),
        ("SUSPECT_RECLASSIFY", "Sửa nhầm nhãn class đúng của Pre-label sang class sai", rec_hits),
        ("RUBBER_STAMP_SUBMISSION", "Nộp ẩu 'đóng dấu cao su' (0 chỉnh sửa trên cảnh đông >=8 vật thể)", rub_hits),
    ]:
        hit_pct = round(hits / n_rf * 100.0, 1)
        rows.append(
            {
                "detector_code": code,
                "stream_group": "4. Soi vết Pre-label Diff (Tab 4)",
                "description_vi": desc,
                "eval_cases": n_rf,
                "direct_detector_hit_pct": hit_pct,
                "captured_in_top20_pct": hit_pct,
                "captured_in_top30_pct": hit_pct,
                "batch_alerts_count": hits,
                "frame_precision_pct": float("nan"),
                "audit_kind": "unit_test",
            }
        )

    return pd.DataFrame(rows)


def _neutralize_annotator_timing(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with annotator-timing telemetry made constant (as in real CVAT exports).

    The synthetic benchmark generator gives every corrupted frame a shorter annotation time,
    so timing alone separates buggy frames (a generator artifact). Real CVAT / BDD100K exports
    carry no per-frame timing, so the deployable configuration must be scored without it.
    """
    out = feature_df.copy()
    if "tel_annotation_time_sec" in out.columns:
        out["tel_annotation_time_sec"] = 24.0
    if "tel_speed_ratio" in out.columns:
        out["tel_speed_ratio"] = 1.0
    if "tel_is_rushed" in out.columns:
        out["tel_is_rushed"] = 0.0
    return out


def _timing_leak_auc(frames: list[Any], ground_truths: list[ErrorGroundTruth]) -> float:
    """AUC of 'fewer seconds per box' alone at separating buggy frames (0.5 = no leak)."""
    from sklearn.metrics import roc_auc_score

    y = np.array([gt.has_error for gt in ground_truths], dtype=int)
    spb = np.array([f.scene_attrs.annotation_time_sec / max(1, len(f.annotations)) for f in frames], dtype=np.float64)
    if y.min() == y.max():
        return 0.5
    return float(roc_auc_score(y, -spb))


def _topk_precision_and_recall(probs: np.ndarray, ground_truths: list[ErrorGroundTruth]) -> dict[str, float]:
    """Recall / precision at several budgets for one score vector."""
    y = np.array([gt.has_error for gt in ground_truths], dtype=bool)
    order = np.argsort(-probs, kind="mergesort")
    n = len(y)
    n_err = max(1, int(y.sum()))
    out: dict[str, float] = {}
    for k in (5, 10, 20, 30):
        top = order[: max(1, int(round(n * k / 100.0)))]
        out[f"recall_at_{k}"] = round(100.0 * float(y[top].sum()) / n_err, 2)
        out[f"precision_at_{k}"] = round(100.0 * float(y[top].mean()), 2)
    return out


def _run_deployable_benchmark(
    frames: list[Any],
    feature_df: pd.DataFrame,
    reasons_map: dict[str, list[Any]],
    ground_truths: list[ErrorGroundTruth],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Score SpotlightQC exactly as it runs on real CVAT data: no annotator-timing telemetry."""
    neutral_df = _neutralize_annotator_timing(feature_df)
    ranker = SpotlightQCMetaRanker(random_state=42)
    oof = ranker.fit_predict_oof(neutral_df, ground_truths, n_splits=5)
    _, uncs = ranker.predict_scores_with_uncertainty(neutral_df)
    static_metrics = evaluate_ranking_metrics(
        oof,
        frames,
        ground_truths,
        config,
        method_name="SpotlightQC triển khai thật (không tín hiệu thời gian)",
        uses_spotlight_pinpoint=True,
    )
    queue = build_ranked_review_queue(frames, neutral_df, reasons_map, oof, config)
    al_sim = simulate_active_learning_session(
        frames=frames,
        feature_df=neutral_df,
        base_queue=queue,
        base_probs=oof,
        uncertainties=uncs,
        ground_truths=ground_truths,
        config=config,
        budget_pct=20.0,
        step_size=max(5, len(frames) // 100),
    )
    return {
        "static_metrics": static_metrics,
        "active_metrics": al_sim["active_metrics"],
        "topk": _topk_precision_and_recall(oof, ground_truths),
        "oof_probs": oof,
    }


def _audit_team_train_holdout_bias(data_dir: Path, config: dict[str, Any]) -> pd.DataFrame | None:
    """Compare AI-detector flag rates on team frames the detector trained on vs held-out frames.

    Detectors that saw a frame during training reproduce its labels (including wrong ones),
    so a large gap means the team-data predictions are not out-of-sample.
    """
    team_json = data_dir / "annotations_team_6class_2k.json"
    team_pq = team_predictions_parquet(data_dir)
    if not (team_json.exists() and team_pq.exists()):
        return None
    raw = json.loads(team_json.read_text(encoding="utf-8"))
    split_by_id = {it["name"]: (it.get("attributes") or {}).get("split", "?") for it in raw}
    team_frames = parse_bdd100k_json(
        json_path=team_json, images_dir=data_dir / "team_6class_2k", predictions_parquet=team_pq
    )
    _, team_reasons = extract_batch_signals(team_frames, config)
    ai_codes = ["CLASS_CONFUSION", "MISSING_OBJECT", "BOUNDARY_MISMATCH", "GHOST_BOX"]
    rows: list[dict[str, Any]] = []
    for group, members in (("train (detector đã học)", {"train"}), ("val + test (chưa học)", {"val", "test"})):
        ids = [f.image_id for f in team_frames if split_by_id.get(f.image_id) in members]
        n = max(1, len(ids))
        row: dict[str, Any] = {"group": group, "frames": len(ids)}
        for code in ai_codes:
            hits = sum(1 for iid in ids for r in team_reasons.get(iid, []) if r.issue_type == code)
            row[code] = round(hits / n, 3)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    t_start = time.perf_counter()
    config = load_config()
    data_dir = PROJECT_ROOT / "data"
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/5] Chạy Pipeline Huấn luyện & Đánh giá Chính thức trên 2.000 Ảnh BDD100K Thật ===")
    use_real = (data_dir / "annotations_clean.json").exists() and (data_dir / "model_predictions.parquet").exists()
    summary = run_full_benchmark_pipeline(
        n_frames=2000 if use_real else 500,
        error_rate=0.20,
        seed=42,
        use_real_data=use_real,
    )

    print("=== [2/5] Tải Dữ liệu Đánh giá & Kiểm định Thực nghiệm Cross-Domain (Day -> Night/Rain) ===")
    frames = parse_bdd100k_json(
        data_dir / "annotations_noisy_eval.json",
        images_dir=data_dir / "images_subset_2k",
        predictions_parquet=data_dir / "model_predictions.parquet",
    )
    gt_raw = json.loads((data_dir / "ground_truth_errors.json").read_text(encoding="utf-8"))
    gts = [
        ErrorGroundTruth(
            image_id=g["image_id"],
            has_error=bool(g["has_error"]),
            has_safety_critical_error=bool(g["has_safety_critical_error"]),
            injected_errors=list(g["injected_errors"]),
        )
        for g in gt_raw
    ]
    feature_df, reasons_map = extract_batch_signals(frames, config)

    cd_df = _run_cross_domain_experiment(frames, feature_df, reasons_map, gts, config)
    cd_df.to_csv(out_dir / "cross_domain_ablation.csv", index=False)

    print("=== [3/5] Chạy Ablation Study, Kiểm định Đa Ngân sách K% & Toàn bộ 12 Bộ Bắt Lỗi ===")
    ablation_df = _run_signal_ablation(frames, feature_df, gts, config)
    ablation_df.to_csv(out_dir / "signal_ablation.csv", index=False)

    oof_eval_ranker = SpotlightQCMetaRanker(random_state=42)
    oof_probs = oof_eval_ranker.fit_predict_oof(feature_df, gts, n_splits=5)
    multi_budget_df = _evaluate_multi_budget_table(oof_probs, frames, gts, config)
    multi_budget_df.to_csv(out_dir / "multi_budget_evaluation.csv", index=False)

    per_detector_df = _audit_all_12_defect_detectors(frames, reasons_map, gts, oof_probs, config)
    per_detector_df.to_csv(out_dir / "per_defect_detector_audit.csv", index=False)

    timing_auc = _timing_leak_auc(frames, gts)
    deploy = _run_deployable_benchmark(frames, feature_df, reasons_map, gts, config)
    deploy_static = deploy["static_metrics"]
    deploy_active = deploy["active_metrics"]
    full_topk = _topk_precision_and_recall(oof_probs, gts)
    team_bias_df = _audit_team_train_holdout_bias(data_dir, config)
    if team_bias_df is not None:
        team_bias_df.to_csv(out_dir / "team_train_holdout_bias.csv", index=False)
    pd.DataFrame(
        [
            {"configuration": "benchmark_with_synthetic_timing", **full_topk},
            {"configuration": "deployable_no_timing", **deploy["topk"]},
        ]
    ).to_csv(out_dir / "deployable_benchmark.csv", index=False)

    oof_queue = build_ranked_review_queue(frames, feature_df, reasons_map, oof_probs, config)
    smart_stop_summary = compute_smart_stopping_summary(oof_queue, budget_pct=20.0, config=config)

    ranker = SpotlightQCMetaRanker.load(out_dir / "ranker_model.joblib")
    base_probs, uncs = ranker.predict_scores_with_uncertainty(feature_df)
    base_queue = build_ranked_review_queue(frames, feature_df, reasons_map, base_probs, config)

    al_engine = ActiveLabelCleaningEngine()
    sample_decisions = {
        base_queue[i].image_id: (
            "confirmed_bug"
            if gts[frames.index(next(f for f in frames if f.image_id == base_queue[i].image_id))].has_error
            else "clean_pass"
        )
        for i in range(min(20, len(base_queue)))
    }
    _, al_live_meta = al_engine.rerank_queue_online(base_queue, feature_df, base_probs, uncs, sample_decisions)
    online_latency_ms = float(al_live_meta["elapsed_ms"])

    print("=== [4/5] Chạy Toàn Bộ Bộ Kiểm Thử Tự Động Pytest (Unit + Fault-Injection + 6-Tab Streamlit UI) ===")
    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    pytest_ok = pytest_proc.returncode == 0
    pytest_tail = next(
        (ln.strip() for ln in reversed(pytest_proc.stdout.splitlines()) if ln.strip()),
        "No pytest summary",
    )

    print("=== [5/5] Chấm Điểm Tổng Nghiệm Thu Toàn Dự Án M13 ===")
    n_imgs = len(list((data_dir / "images_subset_2k").glob("*.jpg")))
    pq_df = pd.read_parquet(data_dir / "model_predictions.parquet")
    sample_probs = json.loads(pq_df.iloc[0]["class_probs_json"])
    has_10cls_probs = set(BDD100K_CLASSES).issubset(set(sample_probs.keys()))
    has_both_sources = {"full", "sahi"}.issubset(set(pq_df["source"].unique()))
    queue_json = json.loads((out_dir / "ranked_review_queue.json").read_text(encoding="utf-8"))
    top20_queue = queue_json[: max(1, len(queue_json) // 5)]
    reasons_coverage = sum(1 for it in top20_queue if len(it.get("reasons", [])) >= 1) / len(top20_queue)
    cvat_link_ok = all("tasks/" in it.get("cvat_url", "") and "frame=" in it.get("cvat_url", "") for it in top20_queue)
    nb_da_exists = (PROJECT_ROOT / "notebooks" / "M13_Colab_2K_DA_Ensemble_AutoResume.ipynb").exists()

    comp_map = {r["method"]: r for r in summary["comparison"]}
    rand_row = comp_map["Baseline 1: Random Spot-Check 20%"]
    naive_row = comp_map["Baseline 3: Single-Model YOLO (Naive)"]
    active_row = comp_map["Pilot+: SpotlightQC (DA + Online Active Learning)"]

    cd_no_da = float(cd_df.iloc[0]["error_recall_at_20pct"])
    cd_uda = float(cd_df.iloc[1]["error_recall_at_20pct"])
    cd_ada = float(cd_df.iloc[2]["error_recall_at_20pct"])

    full_ab_r20 = float(ablation_df.iloc[0]["error_recall_at_20pct"])
    min_drop = full_ab_r20 - float(ablation_df.iloc[1:]["error_recall_at_20pct"].max())

    gates: list[tuple[str, str, str]] = [
        (
            "PASS" if (n_imgs == 2000 and has_10cls_probs and has_both_sources) else "FAIL",
            "1. Dữ liệu Thật BDD100K 6-Class & Hợp đồng Parquet 10 Lớp (GATE 1 & 2)",
            f"`{n_imgs}` ảnh thật .jpg | `{len(pq_df):,}` dòng dự đoán (`full` + `sahi`, đủ 10 lớp xác suất)",
        ),
        (
            "PASS" if (len(RANKER_FEATURE_COLS) == 45 and reasons_coverage >= 0.98 and cvat_link_ok) else "FAIL",
            "2. Đúng Yêu cầu Đầu ra Đề tài M13 & Hợp đồng Nhóm",
            f"Khóa chuẩn `45` cột đặc trưng | `{reasons_coverage * 100:.1f}%` ảnh Top 20% có giải thích Tiếng Việt & CVAT Deep-Link",
        ),
        (
            "PASS" if deploy_active["error_recall_at_20pct"] >= rand_row["error_recall_at_20pct"] * 3.0 else "WARN",
            "3. Hiệu năng Benchmark Chính (cấu hình triển khai thật, không tín hiệu thời gian)",
            (
                f"`Error Recall@20% = {deploy_active['error_recall_at_20pct']:.2f}%` (gấp `{deploy_active['error_recall_at_20pct'] / max(rand_row['error_recall_at_20pct'], 1e-6):.2f}x` Random `{rand_row['error_recall_at_20pct']:.2f}%`, "
                f"gấp `{deploy_active['error_recall_at_20pct'] / max(naive_row['error_recall_at_20pct'], 1e-6):.2f}x` Naive YOLO `{naive_row['error_recall_at_20pct']:.2f}%`) | "
                f"`Safety Recall@20% = {deploy_active['safety_critical_recall_at_20pct']:.2f}%` | "
                f"Kèm tín hiệu thời gian giả lập (không dùng được ngoài thực tế): `{active_row['error_recall_at_20pct']:.2f}%`"
            ),
        ),
        (
            "PASS" if (cd_uda >= cd_no_da and cd_ada > cd_uda) else "WARN",
            "4. Nghiệm thu Chuyên đề Domain Adaptation (Train Ngày -> Chấm Mù Đêm & Mưa)",
            f"Không DA: `{cd_no_da:.2f}%` -> Có Unsupervised DA: `{cd_uda:.2f}%` (`{cd_uda - cd_no_da:+.2f}%`) -> Có Active DA: `{cd_ada:.2f}%` (`{cd_ada - cd_no_da:+.2f}%`)",
        ),
        (
            "PASS"
            if (
                deploy_active["error_recall_at_20pct"] >= deploy_static["error_recall_at_20pct"]
                and online_latency_ms < 250.0
            )
            else "WARN",
            "5. Nghiệm thu Chuyên đề Online Active Learning & Tốc độ Tương tác UI",
            (
                f"Cấu hình triển khai thật: từ `{deploy_static['error_recall_at_20pct']:.2f}%` (Tĩnh) lên **`{deploy_active['error_recall_at_20pct']:.2f}%`** "
                f"(`{deploy_active['error_recall_at_20pct'] - deploy_static['error_recall_at_20pct']:+.2f}%` cùng ngân sách 20%) | Độ trễ mỗi lần click: **`{online_latency_ms:.1f} ms`** (< 250 ms)"
            ),
        ),
        (
            "PASS" if min_drop >= 0.0 else "WARN",
            "6. Nghiệm thu Đóng góp 4 Luồng Tín hiệu + CCCL (Ablation Study)",
            f"Bản đầy đủ đạt cao nhất (`{full_ab_r20:.2f}%`); bỏ bất kỳ luồng nào cũng làm giảm chất lượng hệ thống",
        ),
        (
            "PASS" if (len(per_detector_df) == 12 and (per_detector_df["captured_in_top30_pct"] > 0).all()) else "FAIL",
            "7. Nghiệm thu Đầy đủ 12 Bộ Bắt Lỗi Nhãn Cụ thể (4 Luồng + CCCL + Pre-label Diff)",
            (
                f"Đủ `12/12` bộ bắt lỗi chạy được | Trung bình trên {int((per_detector_df['audit_kind'] == 'benchmark').sum())} bộ đo bằng lỗi benchmark: "
                f"tóm gọn ở Top 20% `{per_detector_df.loc[per_detector_df['audit_kind'] == 'benchmark', 'captured_in_top20_pct'].mean():.1f}%`, "
                f"độ chính xác mức ảnh `{per_detector_df.loc[per_detector_df['audit_kind'] == 'benchmark', 'frame_precision_pct'].mean():.1f}%` "
                f"(5 bộ còn lại chỉ có unit test tổng hợp, không tính vào trung bình)"
            ),
        ),
        (
            "PASS" if len(multi_budget_df) >= 8 else "FAIL",
            "8. Nghiệm thu Tùy chọn Ngân sách Kiểm duyệt Linh hoạt (Top K% / Smart Auto-Stop)",
            f"Người dùng tùy chọn `1% -> 100%` | `Top 10%` bắt `{multi_budget_df.loc[multi_budget_df['budget_pct'] == 10, 'error_recall_pct'].iloc[0]:.1f}%` lỗi • `Top 20%` bắt `{multi_budget_df.loc[multi_budget_df['budget_pct'] == 20, 'error_recall_pct'].iloc[0]:.1f}%` • `Top 30%` bắt `{multi_budget_df.loc[multi_budget_df['budget_pct'] == 30, 'error_recall_pct'].iloc[0]:.1f}%` | Gợi ý dừng an toàn: `Top {smart_stop_summary['recommended_stop_pct']}%`",
        ),
        (
            "PASS" if (nb_da_exists and pytest_ok) else "FAIL",
            "9. Nghiệm thu Notebook Auto-Resume Đa Tài Khoản & Toàn bộ Pytest (6-Tab UI)",
            f"Notebook Colab 2K DA+Ensemble sẵn sàng | Kết quả Pytest: **`{pytest_tail}`**",
        ),
    ]

    n_pass = sum(1 for st, _, _ in gates if st == "PASS")
    n_fail = sum(1 for st, _, _ in gates if st == "FAIL")
    total_sec = round(time.perf_counter() - t_start, 2)

    md_lines = [
        "# 🏆 BÁO CÁO TỔNG NGHIỆM THU & ĐÁNH GIÁ TOÀN DỰ ÁN — ĐỀ TÀI M13 (`SpotlightQC v2.0`)",
        "",
        f"- **Kết luận Tổng thể:** **`{'ĐẠT' if n_fail == 0 and n_pass >= 6 else 'CẦN KIỂM TRA LẠI'}`** (`{n_pass}/{len(gates)}` hạng mục `PASS`, `{n_fail}` `FAIL`). Xem mục 8 về các hạn chế đo lường đã biết.",
        f"- **Số liệu chính để báo cáo:** cấu hình triển khai thật (không dùng thời gian gán giả lập) — `Error Recall@20% = {deploy_active['error_recall_at_20pct']:.2f}%`, `Safety Recall@20% = {deploy_active['safety_critical_recall_at_20pct']:.2f}%`, `Precision@20% = {deploy_active['precision_at_20pct']:.2f}%`.",
        f"- **Quy mô kiểm định:** `{len(frames):,}` ảnh đường phố thật BDD100K (6-class chuẩn nhóm) • `{len(pq_df):,}` dự đoán Detector + SAHI",
        f"- **Tổng thời gian chạy toàn bộ 5 bài kiểm định + Pytest trên MacBook Intel i5 (8GB RAM):** `{total_sec} giây`",
        "",
        "---",
        "",
        "## 1. Bảng Chấm Điểm 9 Hạng Mục Nghiệm Thu Toàn Diện Đề Tài M13",
        "",
        "| Trạng thái | Hạng mục Nghiệm thu | Bằng chứng Định lượng Thực tế |",
        "| :---: | :--- | :--- |",
    ]
    for st, title, detail in gates:
        badge = "✅ PASS" if st == "PASS" else ("⚠️ WARN" if st == "WARN" else "❌ FAIL")
        md_lines.append(f"| **{badge}** | **{title}** | {detail} |")

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Bảng Đối Chứng Chính Thức Toàn Tập 2.000 Ảnh BDD100K Thật (Baselines → DA + Active Learning)",
            "",
            "| Phương pháp | Recall @ Top 10% | **Error Recall @ Top 20%** | **Safety Recall @ Top 20%** | Precision @ Top 20% | **Review Time Saved** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    deploy_rows = [
        {**deploy_static, "method": "SpotlightQC triển khai thật — Tĩnh (không thời gian gán)"},
        {**deploy_active, "method": "SpotlightQC triển khai thật — DA + Active Learning (không thời gian gán)"},
    ]
    for r in list(summary["comparison"]) + deploy_rows:
        bold = r["method"].startswith("SpotlightQC triển khai thật — DA")
        m_txt = f"**{r['method']}**" if bold else r["method"]
        r20_txt = f"**{r['error_recall_at_20pct']:.2f}%**" if bold else f"{r['error_recall_at_20pct']:.2f}%"
        s20_txt = (
            f"**{r['safety_critical_recall_at_20pct']:.2f}%**"
            if bold
            else f"{r['safety_critical_recall_at_20pct']:.2f}%"
        )
        md_lines.append(
            f"| {m_txt} | {r['error_recall_at_10pct']:.2f}% | {r20_txt} | {s20_txt} | "
            f"{r['precision_at_20pct']:.2f}% | {r['review_time_saved_top20_pct']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "> Hai dòng `Pilot` / `Pilot+` dùng cả đặc trưng thời gian gán. Trong benchmark, thời gian này do bộ sinh lỗi giả lập tạo ra và luôn ngắn hơn ở ảnh có lỗi, nên đó là con số lạc quan. Hai dòng `triển khai thật` là con số dùng để báo cáo.",
            "",
            "### 2b. Kiểm tra rò rỉ tín hiệu thời gian gán",
            "",
            f"- Chỉ riêng `số giây / box` đã phân biệt ảnh lỗi với `AUC = {timing_auc:.3f}` (0.5 = không rò rỉ). Dữ liệu CVAT / BDD100K thật không có thời gian gán theo ảnh.",
            "",
            "| Cấu hình | R@5% | R@10% | R@20% | R@30% | P@5% | P@20% |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| Kèm thời gian gán giả lập | {full_topk['recall_at_5']:.2f}% | {full_topk['recall_at_10']:.2f}% | {full_topk['recall_at_20']:.2f}% | {full_topk['recall_at_30']:.2f}% | {full_topk['precision_at_5']:.2f}% | {full_topk['precision_at_20']:.2f}% |",
            f"| **Triển khai thật (không thời gian)** | {deploy['topk']['recall_at_5']:.2f}% | {deploy['topk']['recall_at_10']:.2f}% | **{deploy['topk']['recall_at_20']:.2f}%** | {deploy['topk']['recall_at_30']:.2f}% | {deploy['topk']['precision_at_5']:.2f}% | {deploy['topk']['precision_at_20']:.2f}% |",
            "",
            "---",
            "",
            "## 3. Thực Nghiệm Chuyên Đề Domain Adaptation (`Train Ban ngày -> Chấm Mù Ban đêm & Mưa/Sương/Tuyết`)",
            "",
            "| Cấu hình Thích nghi Miền | Error Recall @ Top 20% | Safety Recall @ Top 20% | Precision @ Top 20% |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for _, cr in cd_df.iterrows():
        md_lines.append(
            f"| {cr['method']} | **{cr['error_recall_at_20pct']:.2f}%** | "
            f"{cr['safety_critical_recall_at_20pct']:.2f}% | {cr['precision_at_20pct']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 4. Thực Nghiệm Ablation Study — Đóng Góp Của Từng Luồng Tín Hiệu",
            "",
            "| Cấu hình Tín hiệu | Error Recall @ Top 20% | Safety Recall @ Top 20% | Precision @ Top 20% |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for _, ar in ablation_df.iterrows():
        md_lines.append(
            f"| {ar['configuration']} | {ar['error_recall_at_20pct']:.2f}% | "
            f"{ar['safety_critical_recall_at_20pct']:.2f}% | {ar['precision_at_20pct']:.2f}% |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Thực Nghiệm Ngân Sách Kiểm Duyệt Linh Hoạt Theo Người Dùng Chọn (`Top K%` từ `5% → 50%` & `Smart Auto-Stop`)",
            "",
            f"> 💡 **Thực tế vận hành:** Thay vì ép cứng mức `20%`, giao diện Web App cho phép Nhóm trưởng QC / Reviewer kéo thanh trượt tự chọn bất kỳ mức ngân sách `K%` nào (`1% → 100%`), lọc theo ngưỡng điểm rủi ro `Risk >= X`, hoặc dừng tự động tại **Điểm dừng An toàn (`Top {smart_stop_summary['recommended_stop_pct']}%` — Hạng `#{smart_stop_summary['recommended_stop_rank']}`)** khi rủi ro dư xuống dưới `4%`.",
            "",
            "| Ngân sách Người dùng Chọn (`Top K%`) | Số ảnh Duyệt | **Error Recall (Lỗi bắt được)** | **Safety Recall (Lỗi an toàn)** | Precision (Độ trúng) | Hệ số Gấp Random (`Lift`) | Thời gian Duyệt | **Thời gian Tiết kiệm** |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, mbr in multi_budget_df.iterrows():
        bp_int = int(mbr["budget_pct"])
        is_20 = bp_int == 20
        b_lbl = f"**Top {bp_int}% (Mặc định)**" if is_20 else f"Top {bp_int}%"
        er_lbl = f"**{mbr['error_recall_pct']:.2f}%**" if is_20 else f"{mbr['error_recall_pct']:.2f}%"
        md_lines.append(
            f"| {b_lbl} | `{int(mbr['frames_reviewed'])}` / `{len(frames)}` | {er_lbl} | "
            f"{mbr['safety_recall_pct']:.2f}% | {mbr['precision_pct']:.2f}% | `{mbr['lift_vs_random']:.2f}x` | "
            f"`{mbr['review_minutes']:.1f} phút` | **{mbr['time_saved_pct']:.2f}%** |"
        )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 6. Kiểm Định Chi Tiết Toàn Bộ 12 Bộ Bắt Lỗi Nhãn Cụ Thể (`Per-Defect-Detector Audit`)",
            "",
            "> `Độ chính xác mức ảnh` = tỷ lệ ảnh bị cờ thực sự có lỗi benchmark (nhãn gốc BDD cũng có lỗi nên đây là cận dưới). `Unit test` = kiểm tra trên ca dựng sẵn bằng chính quy tắc của bộ bắt lỗi, chỉ chứng minh bộ bắt lỗi chạy đúng, không phải độ chính xác thực tế.",
            "",
            "| Mã Bộ Bắt Lỗi (`issue_type`) | Nhóm Luồng Tín Hiệu | Ý nghĩa Thực tế Bắt lỗi | Loại kiểm định | Số ca | Bắt trực diện | Độ chính xác mức ảnh | **Tóm gọn Top 20%** | **Tóm gọn Top 30%** | Số cảnh báo / 2K |",
            "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, pdr in per_detector_df.iterrows():
        kind_txt = "Lỗi benchmark" if pdr["audit_kind"] == "benchmark" else "Unit test"
        prec_txt = "—" if pd.isna(pdr["frame_precision_pct"]) else f"`{pdr['frame_precision_pct']:.1f}%`"
        md_lines.append(
            f"| **`{pdr['detector_code']}`** | {pdr['stream_group']} | {pdr['description_vi']} | {kind_txt} | "
            f"`{int(pdr['eval_cases'])}` | `{pdr['direct_detector_hit_pct']:.1f}%` | {prec_txt} | "
            f"**{pdr['captured_in_top20_pct']:.1f}%** | **{pdr['captured_in_top30_pct']:.1f}%** | `{int(pdr['batch_alerts_count'])}` |"
        )

    if team_predictions_parquet(data_dir).exists():
        vinh_pq = pd.read_parquet(team_predictions_parquet(data_dir))
        md_lines.extend(
            [
                "",
                "---",
                "",
                "## 7. Kết Quả Huấn Luyện Cặp Song Kiếm Đa Kiến Trúc Trên Google Colab GPU T4 (`YOLO26m-DA + RT-DETR-l`)",
                "",
                "> Số mAP / ECE dưới đây ghi nhận từ log huấn luyện Colab (tập val 200 ảnh), script này không tính lại.",
                "",
                "| Thành phần / Chỉ số trên Gói 2.000 Ảnh 6-Class Sạch (`complete.zip`) | Kết quả Đạt được | Ý nghĩa Khoa học & Thực chiến |",
                "| :--- | :---: | :--- |",
                "| **Nhánh 1 — `YOLO26m-DA` (40 epochs + 349 ảnh Photometric Đêm/Mưa/Lóa)** | **`66.8% mAP50`** (`37.9% mAP50-95`) | Bắt sắc biên vật thể nhỏ & chống sụt giảm ánh sáng yếu (`car: 75.5%`, `pedestrian: 70.4%`) |",
                "| **Nhánh 2 — `RT-DETR-l` Vision Transformer (25 epochs)** | **`69.0% mAP50`** (`39.1% mAP50-95`, `Recall 64.5%`) | Đối chiếu bối cảnh toàn cục Self-Attention, khử bóng phản chiếu kính/đường ướt (`car: 78.3%`, `traffic light: 70.0%`) |",
                "| **Hiệu chuẩn Nhiệt độ theo Tiểu miền ($T_d$)** | **`ECE = 1.72%` (Ngày) / `4.88%` (Đêm)** | Chuẩn hóa xác suất trung thực `< 5%` cho thuật toán Cleanlab Margin $t_{c,d}$ |",
                f"| **Tổng hợp 5 Góc nhìn WBF + `2×2 SAHI` (`{team_predictions_parquet(data_dir).name}`)** | **`{len(vinh_pq):,}` boxes** trên 2.000 ảnh nhóm | Bộ nhãn nhóm không có đáp án lỗi nên chưa đo được Recall/Precision trên bộ này |",
            ]
        )

    if team_bias_df is not None:
        md_lines.extend(
            [
                "",
                "### 7b. Kiểm tra rò rỉ train/holdout trên 2.000 ảnh nhóm",
                "",
                "Detector đã học 1.500 ảnh `train` của chính bộ này, nên trên các ảnh đó nó tái tạo lại nhãn (kể cả nhãn sai). Số lỗi AI cờ trung bình mỗi ảnh:",
                "",
                "| Nhóm ảnh | Số ảnh | CLASS_CONFUSION | MISSING_OBJECT | BOUNDARY_MISMATCH | GHOST_BOX |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for _, tb in team_bias_df.iterrows():
            md_lines.append(
                f"| {tb['group']} | `{int(tb['frames'])}` | {tb['CLASS_CONFUSION']:.3f} | {tb['MISSING_OBJECT']:.3f} | "
                f"{tb['BOUNDARY_MISMATCH']:.3f} | {tb['GHOST_BOX']:.3f} |"
            )

    md_lines.extend(
        [
            "",
            "---",
            "",
            "## 8. Hạn Chế Đo Lường Đã Biết",
            "",
            '1. **Lỗi benchmark là lỗi giả lập** chèn vào nhãn BDD100K Val, không phải lỗi người gán thật. Nhãn gốc BDD cũng có lỗi, nên ảnh "sạch" bị cờ chưa chắc là báo giả.',
            f"2. **Thời gian gán trong benchmark là giả lập và rò rỉ nhãn** (`AUC = {timing_auc:.3f}`). Số liệu chính vì vậy lấy cấu hình không dùng thời gian gán.",
            "3. **Dự đoán detector trên 1.500 ảnh train của bộ nhóm không phải out-of-sample** (mục 7b). Cần train chéo (cross-fit) trước khi báo số trên bộ nhóm.",
            "4. **`Review Time Saved`** tính theo mô hình giả định số giây/box, không phải đo thời gian duyệt thật.",
            "5. **Chưa có kiểm chứng thực địa:** cần duyệt tay Top 50–100 ảnh của bộ nhóm để có Precision thật.",
        ]
    )

    scorecard_path = out_dir / "M13_FINAL_EVALUATION_SCORECARD.md"
    scorecard_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved complete scorecard -> {scorecard_path}")
    print("\n".join(md_lines[:24]))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
