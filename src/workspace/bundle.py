"""One loaded dataset: frames, signals, ranked queue, reviewer edits and live single-frame rescoring."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT
from src.ranker.active_learning import ActiveLabelCleaningEngine
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import (
    assign_priority_tier,
    build_cvat_deep_link,
    build_ranked_review_queue,
    compute_smart_stopping_summary,
)
from src.schemas import (
    BBoxAnnotation,
    ErrorGroundTruth,
    FrameRecord,
    ModelPrediction,
    RankedFrameResult,
    SuspectRegion,
)
from src.signals.extractor import (
    build_batch_signal_context,
    dedupe_suspect_regions,
    extract_single_frame_signals,
)
from src.signals.geometry_rules import compute_iou
from src.signals.prelabel_diff import evaluate_prelabel_human_diff
from src.workspace.smart_fix import suggest_fix

logger = logging.getLogger(__name__)


def _signal_cache_fingerprint(config: dict[str, Any]) -> str:
    """Hash of signal config + signal source code, so the disk cache is rebuilt when detectors change."""
    h = hashlib.sha1(json.dumps(config.get("signals", {}), sort_keys=True, default=str).encode("utf-8"))
    for src_file in sorted((PROJECT_ROOT / "src" / "signals").glob("*.py")):
        h.update(src_file.read_bytes())
    return h.hexdigest()


class DatasetBundle:
    """Holds all live state, indexes, active learning feedback, and edits for one real dataset."""

    def __init__(
        self,
        dataset_id: str,
        label: str,
        description: str,
        frames: list[FrameRecord],
        config: dict[str, Any],
        ranker: SpotlightQCMetaRanker,
        ground_truths: list[ErrorGroundTruth] | None = None,
        prelabel_by_id: dict[str, list[ModelPrediction]] | None = None,
        overlay_path: Path | None = None,
    ) -> None:
        self.dataset_id = dataset_id
        self.label = label
        self.description = description
        self.config = config
        self.ranker = ranker
        self.frames = frames
        self.frame_by_id: dict[str, FrameRecord] = {f.image_id: f for f in frames}
        self.frame_idx_by_id: dict[str, int] = {f.image_id: i for i, f in enumerate(frames)}
        self.original_annotations_by_id: dict[str, list[BBoxAnnotation]] = {
            f.image_id: copy.deepcopy(f.annotations) for f in frames
        }
        self.ground_truths = ground_truths
        self.gt_by_id: dict[str, ErrorGroundTruth] = {g.image_id: g for g in ground_truths} if ground_truths else {}
        self.prelabel_by_id: dict[str, list[ModelPrediction]] = prelabel_by_id or {}
        self.overlay_path = overlay_path or (PROJECT_ROOT / "outputs" / f"webapp_edits_{dataset_id}.json")
        # Live-detector statistics for uploaded batches (None for built-in datasets).
        self.live_stats: dict[str, Any] | None = None

        self.edited_frames: set[str] = set()
        self.verified_frames: set[str] = set()
        self.decisions: dict[str, str] = {}
        self.dismissed_patterns: set[str] = set()
        self.al_engine = ActiveLabelCleaningEngine()
        self.last_al_meta: dict[str, Any] = {
            "n_feedback": 0,
            "n_confirmed_bugs": 0,
            "n_clean_dismissed": 0,
            "newly_promoted_to_budget": 0,
            "elapsed_ms": 0.0,
            "pattern_posteriors": {},
        }

        # Disk cache of the baseline signals, so restarting the server does not recompute them
        signal_fingerprint = _signal_cache_fingerprint(self.config)
        # Guideline profiles get their own cache file so switching back and forth stays fast
        cache_suffix = f"_{signal_fingerprint[:10]}" if self.config.get("guideline_profile") else ""
        cache_path = PROJECT_ROOT / "outputs" / f"webapp_signal_cache_{dataset_id}{cache_suffix}.joblib"
        loaded_cache = False
        if len(self.frames) >= 200 and cache_path.exists():
            try:
                import joblib

                cached = joblib.load(cache_path)
                if (
                    len(cached.get("feature_df", [])) == len(self.frames)
                    and cached.get("fingerprint") == signal_fingerprint
                ):
                    self.signal_ctx = cached["signal_ctx"]
                    self.feature_df = cached["feature_df"]
                    self.reasons_by_id = cached["reasons_by_id"]
                    loaded_cache = True
            except Exception:
                loaded_cache = False

        if not loaded_cache:
            self.signal_ctx = build_batch_signal_context(self.frames, self.config)
            rows: list[dict[str, Any]] = []
            self.reasons_by_id = {}
            for f in self.frames:
                row, reasons = self._evaluate_frame_all_12(f)
                rows.append(row)
                self.reasons_by_id[f.image_id] = reasons
            self.feature_df = pd.DataFrame(rows)
            if len(self.frames) >= 200:
                try:
                    import joblib

                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(
                        {
                            "signal_ctx": self.signal_ctx,
                            "feature_df": self.feature_df,
                            "reasons_by_id": self.reasons_by_id,
                            "fingerprint": signal_fingerprint,
                        },
                        cache_path,
                    )
                except Exception as exc:  # cache is an optimisation; scoring already succeeded
                    logger.warning("Could not write signal cache %s: %s", cache_path, exc)

        # Apply persisted edits from disk and re-evaluate only modified frames
        self._load_persisted_overlay()
        for iid in self.edited_frames | self.verified_frames:
            edited = self.frame_by_id.get(iid)
            idx = self.frame_idx_by_id.get(iid)
            if edited is not None and idx is not None:
                row, reasons = self._evaluate_frame_all_12(edited)
                self.reasons_by_id[iid] = reasons
                for k, v in row.items():
                    if k in self.feature_df.columns:
                        self.feature_df.at[idx, k] = v
        if self.ground_truths and len(self.ground_truths) == len(self.frames) and not self.ranker.is_fitted:
            self.ranker.fit(self.feature_df, self.ground_truths)

        self.base_probs, self.uncertainties = self.ranker.predict_scores_with_uncertainty(self.feature_df)
        for iid in self.edited_frames:
            idx = self.frame_idx_by_id.get(iid)
            if idx is not None and len(self.reasons_by_id.get(iid, [])) == 0:
                self.base_probs[idx] = min(float(self.base_probs[idx]), 0.032)

        self.base_queue = build_ranked_review_queue(
            self.frames, self.feature_df, self.reasons_by_id, self.base_probs, self.config
        )
        self.queue: list[RankedFrameResult] = list(self.base_queue)
        self.queue_by_id: dict[str, RankedFrameResult] = {q.image_id: q for q in self.queue}

    def _evaluate_frame_all_12(self, frame: FrameRecord) -> tuple[dict[str, Any], list[SuspectRegion]]:
        row, reasons = extract_single_frame_signals(frame, self.config, signal_ctx=self.signal_ctx)

        # Merge Pre-label Diff detectors (#11 ACCIDENTAL_DELETION, #12 RUBBER_STAMP_SUBMISSION)
        pre_boxes = self.prelabel_by_id.get(frame.image_id)
        if pre_boxes:
            _, diff_reasons = evaluate_prelabel_human_diff(pre_boxes, frame, high_conf_delete_thresh=0.80)
            for dr in diff_reasons:
                # Normalize SUSPECT_RECLASSIFY into CLASS_CONFUSION if not already caught
                norm_type = "CLASS_CONFUSION" if dr.issue_type == "SUSPECT_RECLASSIFY" else dr.issue_type
                cand = SuspectRegion(
                    issue_type=norm_type,
                    severity=dr.severity,
                    risk_contribution=dr.risk_contribution,
                    bbox_hint=dr.bbox_hint,
                    annotation_id=dr.annotation_id,
                    target_class=dr.target_class,
                    pattern_key=dr.pattern_key,
                    message_vi=dr.message_vi,
                    message_en=dr.message_en,
                )
                # Avoid double-flagging same box as MISSING_OBJECT + ACCIDENTAL_DELETION
                dup = False
                for ex in reasons:
                    if (
                        cand.annotation_id is not None
                        and ex.annotation_id == cand.annotation_id
                        and ex.issue_type == cand.issue_type
                    ):
                        dup = True
                        break
                    if (
                        cand.issue_type == "ACCIDENTAL_DELETION"
                        and ex.issue_type == "MISSING_OBJECT"
                        and cand.bbox_hint
                        and ex.bbox_hint
                        and compute_iou(cand.bbox_hint, ex.bbox_hint) >= 0.40
                    ):
                        dup = True
                        break
                if not dup:
                    reasons.append(cand)

        if frame.image_id in self.verified_frames:
            reasons = [
                r
                for r in reasons
                if r.issue_type not in {"RUSHED_ANNOTATION", "RUBBER_STAMP_SUBMISSION", "HIGH_COMPLEXITY_SCENE"}
            ]
            row["tel_is_rushed"] = 0.0
            row["tel_speed_ratio"] = max(1.0, float(row.get("tel_speed_ratio", 1.0)))

        reasons = dedupe_suspect_regions(reasons)
        row["total_suspect_regions"] = float(len(reasons))
        return row, reasons

    def _load_persisted_overlay(self) -> None:
        if not self.overlay_path.exists():
            return
        try:
            data = json.loads(self.overlay_path.read_text(encoding="utf-8"))
        except Exception:
            return
        edits = data.get("frames", {})
        for iid, payload in edits.items():
            f = self.frame_by_id.get(iid)
            if f is None:
                continue
            raw_anns = payload.get("annotations")
            if isinstance(raw_anns, list):
                f.annotations = [
                    BBoxAnnotation(
                        ann_id=int(a["ann_id"]),
                        category=str(a["category"]),
                        bbox=[float(v) for v in a["bbox"][:4]],
                        occluded=bool(a.get("occluded", False)),
                        truncated=bool(a.get("truncated", False)),
                    )
                    for a in raw_anns
                ]
                self.edited_frames.add(iid)
            if payload.get("verified"):
                self.verified_frames.add(iid)
        for iid, verd in (data.get("decisions") or {}).items():
            if iid in self.frame_by_id and verd in {"confirmed_bug", "clean_pass", "false_alarm"}:
                self.decisions[iid] = str(verd)
        for pk in data.get("dismissed_patterns") or []:
            self.dismissed_patterns.add(str(pk))

    def persist_overlay(self) -> None:
        self.overlay_path.parent.mkdir(parents=True, exist_ok=True)
        frames_out: dict[str, Any] = {}
        for iid in sorted(self.edited_frames | self.verified_frames):
            f = self.frame_by_id.get(iid)
            if f is None:
                continue
            frames_out[iid] = {
                "verified": iid in self.verified_frames,
                "annotations": [
                    {
                        "ann_id": a.ann_id,
                        "category": a.category,
                        "bbox": [round(float(v), 2) for v in a.bbox],
                        "occluded": bool(a.occluded),
                        "truncated": bool(a.truncated),
                    }
                    for a in f.annotations
                ],
            }
        payload = {
            "dataset_id": self.dataset_id,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frames": frames_out,
            "decisions": self.decisions,
            "dismissed_patterns": sorted(self.dismissed_patterns),
        }
        self.overlay_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def rescore_single_frame(
        self,
        image_id: str,
        new_annotations: list[BBoxAnnotation] | None = None,
        mark_verified: bool = False,
        budget_pct: float = 20.0,
    ) -> dict[str, Any]:
        """Replace the annotations of one frame, re-run the 12 detectors and the meta-ranker, and re-rank."""
        t0 = time.perf_counter()
        frame = self.frame_by_id[image_id]
        idx = self.frame_idx_by_id[image_id]
        prev_q = self.queue_by_id[image_id]
        old_score = float(prev_q.risk_score)
        old_rank = int(prev_q.rank)

        if new_annotations is not None:
            frame.annotations = new_annotations
            self.edited_frames.add(image_id)
        if mark_verified:
            self.verified_frames.add(image_id)

        row, reasons = self._evaluate_frame_all_12(frame)
        self.reasons_by_id[image_id] = reasons
        for k, v in row.items():
            if k in self.feature_df.columns:
                self.feature_df.at[idx, k] = v

        single_df = self.feature_df.iloc[[idx]]
        p_arr, u_arr = self.ranker.predict_scores_with_uncertainty(single_df)
        p_new = float(p_arr[0])
        u_new = float(u_arr[0])

        # If human fixed all suspect issues on this frame, ensure score reflects clean state
        if (image_id in self.edited_frames or image_id in self.verified_frames) and len(reasons) == 0:
            p_new = min(p_new, 0.032)
            self.decisions[image_id] = "clean_pass"

        self.base_probs[idx] = p_new
        self.uncertainties[idx] = u_new

        # Update base_queue item for this frame
        triage_cfg = self.config["triage"]
        cvat_cfg = self.config["cvat"]
        base_sec = float(triage_cfg.get("avg_manual_sec_per_image_base", 14.0))
        per_box_sec = float(triage_cfg.get("avg_manual_sec_per_box", 1.35))
        speedup = float(triage_cfg.get("spotlight_speedup_factor", 0.48))
        manual_sec = base_sec + per_box_sec * len(frame.annotations) * (
            1.18 if frame.scene_attrs.timeofday == "night" else 1.0
        )
        spotlight_sec = max(4.5, manual_sec * speedup + 2.2 * max(1, min(len(reasons), 4)))
        risk_score = round(p_new * 100.0, 2)
        f_dict = {k: float(v) for k, v in row.items() if k != "image_id" and isinstance(v, (int, float, np.number))}
        updated_base_item = RankedFrameResult(
            rank=0,
            image_id=image_id,
            cvat_frame=frame.cvat_frame,
            risk_score=risk_score,
            raw_prob=round(p_new, 4),
            priority_tier=assign_priority_tier(risk_score),
            estimated_manual_sec=manual_sec,
            estimated_spotlight_sec=spotlight_sec,
            cvat_url=build_cvat_deep_link(
                str(cvat_cfg["base_url"]),
                int(cvat_cfg["default_task_id"]),
                int(cvat_cfg["default_job_id"]),
                frame.cvat_frame,
            ),
            reasons=reasons[:6],
            feature_dict=f_dict,
        )
        self.base_queue = [updated_base_item if it.image_id == image_id else it for it in self.base_queue]
        self.base_queue.sort(key=lambda r: r.risk_score, reverse=True)
        for r_i, it in enumerate(self.base_queue, start=1):
            it.rank = r_i

        self._refresh_active_queue(budget_pct=budget_pct)
        self.persist_overlay()
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        new_q = self.queue_by_id[image_id]
        return {
            "image_id": image_id,
            "old_risk_score": old_score,
            "new_risk_score": new_q.risk_score,
            "old_rank": old_rank,
            "new_rank": new_q.rank,
            "remaining_issues": len(new_q.reasons),
            "rescore_ms": elapsed_ms,
            "active_learning": self.last_al_meta,
        }

    def apply_smart_fix(
        self, image_id: str, reason_index: int | None = None, budget_pct: float = 20.0
    ) -> dict[str, Any]:
        """Apply the suggested fix for one flagged region on a frame, or for all of them."""
        frame = self.frame_by_id[image_id]
        q_item = self.queue_by_id[image_id]
        target_reasons = (
            [q_item.reasons[reason_index]]
            if (reason_index is not None and 0 <= reason_index < len(q_item.reasons))
            else list(q_item.reasons)
        )
        anns = copy.deepcopy(frame.annotations)
        next_id = max((a.ann_id for a in anns), default=90000) + 1
        mark_ver = False

        for r in target_reasons:
            fix = suggest_fix(frame, r)
            act = fix["action"]
            if act == "relabel" and r.annotation_id is not None:
                for a in anns:
                    if a.ann_id == r.annotation_id:
                        a.category = r.target_class
            elif act == "add_box" and fix["suggested_bbox"] is not None:
                sb = [float(v) for v in fix["suggested_bbox"][:4]]
                if not any(a.category == r.target_class and compute_iou(a.bbox, sb) >= 0.55 for a in anns):
                    anns.append(
                        BBoxAnnotation(
                            ann_id=next_id,
                            category=r.target_class,
                            bbox=sb,
                            occluded=False,
                            truncated=False,
                        )
                    )
                    next_id += 1
            elif act == "delete_box" and r.annotation_id is not None:
                anns = [a for a in anns if a.ann_id != r.annotation_id]
            elif act == "set_occluded" and r.annotation_id is not None:
                for a in anns:
                    if a.ann_id == r.annotation_id:
                        a.occluded = True
            elif act == "set_truncated" and r.annotation_id is not None:
                for a in anns:
                    if a.ann_id == r.annotation_id:
                        a.truncated = True
            elif act == "snap_bbox" and r.annotation_id is not None and fix["suggested_bbox"]:
                for a in anns:
                    if a.ann_id == r.annotation_id:
                        a.bbox = [float(v) for v in fix["suggested_bbox"][:4]]
            elif act == "verify_frame":
                mark_ver = True

        if reason_index is None:
            mark_ver = True

        return self.rescore_single_frame(
            image_id=image_id,
            new_annotations=anns,
            mark_verified=mark_ver,
            budget_pct=budget_pct,
        )

    def reset_frame_to_original(self, image_id: str, budget_pct: float = 20.0) -> dict[str, Any]:
        orig = copy.deepcopy(self.original_annotations_by_id[image_id])
        self.edited_frames.discard(image_id)
        self.verified_frames.discard(image_id)
        self.decisions.pop(image_id, None)
        res = self.rescore_single_frame(
            image_id=image_id, new_annotations=orig, mark_verified=False, budget_pct=budget_pct
        )
        self.edited_frames.discard(image_id)
        self.persist_overlay()
        return res

    def record_feedback(
        self,
        image_id: str,
        verdict: str,
        dismiss_pattern_key: str | None = None,
        budget_pct: float = 20.0,
    ) -> dict[str, Any]:
        if verdict == "clear":
            self.decisions.pop(image_id, None)
        elif verdict in {"confirmed_bug", "clean_pass", "false_alarm"}:
            self.decisions[image_id] = verdict
        if dismiss_pattern_key:
            self.dismissed_patterns.add(dismiss_pattern_key)
        self._refresh_active_queue(budget_pct=budget_pct)
        self.persist_overlay()
        return self.last_al_meta

    def _refresh_active_queue(self, budget_pct: float = 20.0) -> None:
        if not self.decisions and not self.dismissed_patterns:
            self.queue = list(self.base_queue)
            self.queue_by_id = {q.image_id: q for q in self.queue}
            self.last_al_meta = {
                "n_feedback": 0,
                "n_confirmed_bugs": 0,
                "n_clean_dismissed": 0,
                "newly_promoted_to_budget": 0,
                "budget_pct": budget_pct,
                "elapsed_ms": 0.0,
                "pattern_posteriors": {},
            }
            return
        self.queue, self.last_al_meta = self.al_engine.rerank_queue_online(
            base_queue=self.base_queue,
            feature_df=self.feature_df,
            base_probs=self.base_probs,
            uncertainties=self.uncertainties,
            decisions=self.decisions,
            dismissed_patterns=self.dismissed_patterns,
            budget_pct=budget_pct,
        )
        self.queue_by_id = {q.image_id: q for q in self.queue}

    def resolve_slice_items(
        self,
        slice_mode: str = "top_pct",
        budget_pct: float = 20.0,
        min_risk_score: float = 50.0,
    ) -> tuple[list[RankedFrameResult], float, dict[str, Any]]:
        stop_info = compute_smart_stopping_summary(
            self.queue, budget_pct=budget_pct, config=self.config, live_decisions=self.decisions
        )
        n = max(1, len(self.queue))
        if slice_mode == "auto_stop":
            eff_pct = float(stop_info["recommended_stop_pct"])
            k = max(1, int(stop_info["recommended_stop_rank"]))
            sliced = self.queue[:k]
        elif slice_mode == "min_risk":
            sliced = [q for q in self.queue if q.risk_score >= min_risk_score]
            eff_pct = round(len(sliced) / n * 100.0, 1)
        elif slice_mode == "critical_only":
            sliced = [q for q in self.queue if q.priority_tier == "CRITICAL"]
            eff_pct = round(len(sliced) / n * 100.0, 1)
        elif slice_mode == "all":
            sliced = list(self.queue)
            eff_pct = 100.0
        else:
            eff_pct = float(np.clip(budget_pct, 1.0, 100.0))
            k = max(1, int(round(n * eff_pct / 100.0)))
            sliced = self.queue[:k]

        if slice_mode != "top_pct":
            stop_info = compute_smart_stopping_summary(
                self.queue,
                budget_pct=max(1.0, eff_pct),
                config=self.config,
                live_decisions=self.decisions,
            )
        return sliced, eff_pct, stop_info
