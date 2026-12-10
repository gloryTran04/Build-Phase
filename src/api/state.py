"""In-memory workspace manager, real dataset loader, <15ms single-frame live rescorer & overlay store."""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import threading
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from src.config import BDD100K_CLASSES, PROJECT_ROOT, load_config
from src.cvat_bridge.client import export_frames_to_cvat_xml, parse_cvat_xml
from src.data.bdd100k_parser import (
    CATEGORY_ALIASES,
    compute_image_optical_stats,
    parse_bdd100k_json,
    save_frames_to_bdd100k_json,
)
from src.evaluation.metrics import evaluate_ranking_metrics
from src.ranker.active_learning import ActiveLabelCleaningEngine
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.ranker.triage_queue import (
    _assign_priority_tier,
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
    SceneAttributes,
    SuspectRegion,
)
from src.signals.cccl_confident_learning import _consolidate_predictions
from src.signals.domain_adaptation import OPERATIONAL_DOMAINS, assign_frame_domain
from src.signals.extractor import (
    _dedupe_suspect_regions,
    build_batch_signal_context,
    extract_single_frame_signals,
)
from src.signals.geometry_rules import compute_iou
from src.signals.prelabel_diff import evaluate_prelabel_human_diff

ALL_12_DETECTOR_SPECS: list[dict[str, str]] = [
    {
        "code": "CLASS_CONFUSION",
        "label": "Class Confusion",
        "family": "CCCL + Multi-View Consensus",
        "fix_summary": "1-Click Relabel to consensus category",
    },
    {
        "code": "MISSING_OBJECT",
        "label": "Missing Object",
        "family": "Ensemble + SAHI Disagreement",
        "fix_summary": "1-Click Insert missing consensus box",
    },
    {
        "code": "GHOST_BOX",
        "label": "Ghost / Hallucinated Box",
        "family": "CCCL False-Positive Check",
        "fix_summary": "1-Click Delete unverified ghost box",
    },
    {
        "code": "BOUNDARY_MISMATCH",
        "label": "Tight / Loose Boundary",
        "family": "IoU & Containment Gap",
        "fix_summary": "8-Handle Drag Resize or Snap Contour",
    },
    {
        "code": "DUPLICATE_BOX",
        "label": "Duplicate Overlapping Box",
        "family": "Intra-Frame NMS Rule",
        "fix_summary": "1-Click Remove duplicate overlapping box",
    },
    {
        "code": "OCCLUSION_CONFLICT",
        "label": "Unflagged Occlusion",
        "family": "Depth Overlap Geometry",
        "fix_summary": "1-Click Toggle occluded = true",
    },
    {
        "code": "TRUNCATION_CONFLICT",
        "label": "Unflagged Border Truncation",
        "family": "Frame Border Rule",
        "fix_summary": "1-Click Toggle truncated = true",
    },
    {
        "code": "TINY_OR_INVALID_BOX",
        "label": "Degenerate / Tiny Box",
        "family": "Micro-Box Geometry Filter",
        "fix_summary": "1-Click Prune degenerate <4px box",
    },
    {
        "code": "PERSPECTIVE_OUTLIER",
        "label": "Perspective / Aspect Outlier",
        "family": "Scene Z-Score Geometry",
        "fix_summary": "Resize aspect-ratio outlier or Snap Box",
    },
    {
        "code": "RUSHED_ANNOTATION",
        "label": "Rushed Annotation Speed",
        "family": "Annotator Stopwatch Telemetry",
        "fix_summary": "Visual full-frame sign-off verification",
    },
    {
        "code": "ACCIDENTAL_DELETION",
        "label": "Accidental Pre-Label Deletion",
        "family": "Pre-Label vs Human Diff",
        "fix_summary": "1-Click Restore deleted pre-label box",
    },
    {
        "code": "RUBBER_STAMP_SUBMISSION",
        "label": "Rubber-Stamp Zero-Edit Submit",
        "family": "Pre-Label Zero-Edit Telemetry",
        "fix_summary": "Full-frame review & verification sign-off",
    },
]

DETECTOR_CODES_SET: set[str] = {d["code"] for d in ALL_12_DETECTOR_SPECS}

TEAM_6CLASS_NAMES: list[str] = [
    "car",
    "traffic sign",
    "traffic light",
    "pedestrian",
    "truck",
    "bus",
]


def _load_ground_truths(gt_path: Path) -> list[ErrorGroundTruth]:
    raw_list: list[dict[str, Any]] = json.loads(gt_path.read_text(encoding="utf-8"))
    return [
        ErrorGroundTruth(
            image_id=str(item["image_id"]),
            has_error=bool(item["has_error"]),
            has_safety_critical_error=bool(item.get("has_safety_critical_error", False)),
            injected_errors=list(item.get("injected_errors", [])),
        )
        for item in raw_list
    ]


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
        self.gt_by_id: dict[str, ErrorGroundTruth] = (
            {g.image_id: g for g in ground_truths} if ground_truths else {}
        )
        self.prelabel_by_id: dict[str, list[ModelPrediction]] = prelabel_by_id or {}
        self.overlay_path = overlay_path or (
            PROJECT_ROOT / "outputs" / f"webapp_edits_{dataset_id}.json"
        )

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

        # Fast disk cache for 2,000-frame baseline signals so subsequent startups take <1.5s
        cache_path = PROJECT_ROOT / "outputs" / f"webapp_signal_cache_{dataset_id}.joblib"
        loaded_cache = False
        if len(self.frames) >= 200 and cache_path.exists():
            try:
                import joblib

                cached = joblib.load(cache_path)
                if len(cached.get("feature_df", [])) == len(self.frames):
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
                        },
                        cache_path,
                    )
                except Exception:
                    pass

        # Apply persisted edits from disk and re-evaluate only modified frames
        self._load_persisted_overlay()
        for iid in self.edited_frames | self.verified_frames:
            f = self.frame_by_id.get(iid)
            idx = self.frame_idx_by_id.get(iid)
            if f is not None and idx is not None:
                row, reasons = self._evaluate_frame_all_12(f)
                self.reasons_by_id[iid] = reasons
                for k, v in row.items():
                    if k in self.feature_df.columns:
                        self.feature_df.at[idx, k] = v
        if self.ground_truths and len(self.ground_truths) == len(self.frames) and not self.ranker.is_fitted:
            self.ranker.fit(self.feature_df, self.ground_truths)

        self.base_probs, self.uncertainties = self.ranker.predict_scores_with_uncertainty(
            self.feature_df
        )
        for iid in self.edited_frames:
            idx = self.frame_idx_by_id.get(iid)
            if idx is not None and len(self.reasons_by_id.get(iid, [])) == 0:
                self.base_probs[idx] = min(float(self.base_probs[idx]), 0.032)

        self.base_queue = build_ranked_review_queue(
            self.frames, self.feature_df, self.reasons_by_id, self.base_probs, self.config
        )
        self.queue: list[RankedFrameResult] = list(self.base_queue)
        self.queue_by_id: dict[str, RankedFrameResult] = {q.image_id: q for q in self.queue}

    def _evaluate_frame_all_12(
        self, frame: FrameRecord
    ) -> tuple[dict[str, Any], list[SuspectRegion]]:
        row, reasons = extract_single_frame_signals(frame, self.config, signal_ctx=self.signal_ctx)

        # Merge Pre-label Diff detectors (#11 ACCIDENTAL_DELETION, #12 RUBBER_STAMP_SUBMISSION)
        pre_boxes = self.prelabel_by_id.get(frame.image_id)
        if pre_boxes:
            _, diff_reasons = evaluate_prelabel_human_diff(
                pre_boxes, frame, high_conf_delete_thresh=0.80
            )
            for dr in diff_reasons:
                # Normalize SUSPECT_RECLASSIFY into CLASS_CONFUSION if not already caught
                norm_type = (
                    "CLASS_CONFUSION" if dr.issue_type == "SUSPECT_RECLASSIFY" else dr.issue_type
                )
                cand = SuspectRegion(
                    issue_type=norm_type,
                    severity=dr.severity,
                    risk_contribution=dr.risk_contribution,
                    bbox_hint=dr.bbox_hint,
                    annotation_id=dr.annotation_id,
                    target_class=dr.target_class,
                    pattern_key=dr.pattern_key,
                    message_vi=dr.message_vi,
                )
                # Avoid double-flagging same box as MISSING_OBJECT + ACCIDENTAL_DELETION
                dup = False
                for ex in reasons:
                    if cand.annotation_id is not None and ex.annotation_id == cand.annotation_id and ex.issue_type == cand.issue_type:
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
                if r.issue_type
                not in {"RUSHED_ANNOTATION", "RUBBER_STAMP_SUBMISSION", "HIGH_COMPLEXITY_SCENE"}
            ]
            row["tel_is_rushed"] = 0.0
            row["tel_speed_ratio"] = max(1.0, float(row.get("tel_speed_ratio", 1.0)))

        reasons = _dedupe_suspect_regions(reasons)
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
        self.overlay_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def suggest_fix_for_reason(
        self, frame: FrameRecord, reason: SuspectRegion
    ) -> dict[str, Any]:
        """Compute deterministic 1-Click Smart Fix descriptor & target bbox for a SuspectRegion."""
        itype = reason.issue_type
        if itype in {"CLASS_CONFUSION", "SUSPECT_RECLASSIFY"} and reason.annotation_id is not None:
            return {
                "action": "relabel",
                "label": f"Relabel -> {reason.target_class}",
                "target_class": reason.target_class,
                "annotation_id": reason.annotation_id,
                "suggested_bbox": reason.bbox_hint,
            }
        if itype in {"MISSING_OBJECT", "ACCIDENTAL_DELETION"} and reason.bbox_hint is not None:
            verb = "Restore" if itype == "ACCIDENTAL_DELETION" else "Add Missing"
            return {
                "action": "add_box",
                "label": f"+ {verb} '{reason.target_class}'",
                "target_class": reason.target_class,
                "annotation_id": None,
                "suggested_bbox": [round(float(v), 2) for v in reason.bbox_hint[:4]],
            }
        if itype in {"GHOST_BOX", "DUPLICATE_BOX", "TINY_OR_INVALID_BOX"} and reason.annotation_id is not None:
            return {
                "action": "delete_box",
                "label": f"Delete Box #{reason.annotation_id}",
                "target_class": reason.target_class,
                "annotation_id": reason.annotation_id,
                "suggested_bbox": None,
            }
        if itype == "OCCLUSION_CONFLICT" and reason.annotation_id is not None:
            return {
                "action": "set_occluded",
                "label": "Set occluded = true",
                "target_class": reason.target_class,
                "annotation_id": reason.annotation_id,
                "suggested_bbox": reason.bbox_hint,
            }
        if itype == "TRUNCATION_CONFLICT" and reason.annotation_id is not None:
            return {
                "action": "set_truncated",
                "label": "Set truncated = true",
                "target_class": reason.target_class,
                "annotation_id": reason.annotation_id,
                "suggested_bbox": reason.bbox_hint,
            }
        if itype in {"BOUNDARY_MISMATCH", "PERSPECTIVE_OUTLIER"} and reason.annotation_id is not None:
            ann = next((a for a in frame.annotations if a.ann_id == reason.annotation_id), None)
            snap_bbox = list(reason.bbox_hint) if reason.bbox_hint else None
            if ann is not None:
                best_p = None
                best_iou = 0.22
                c_preds = _consolidate_predictions(frame.predictions) if frame.predictions else []
                for p in c_preds:
                    iou = compute_iou(ann.bbox, p.bbox)
                    bonus = 0.12 if p.category == ann.category else 0.0
                    if iou + bonus > best_iou:
                        best_iou = iou + bonus
                        best_p = p
                if best_p is not None and compute_iou(ann.bbox, best_p.bbox) < 0.96:
                    snap_bbox = [round(float(v), 2) for v in best_p.bbox[:4]]
                elif snap_bbox is not None:
                    # Fallback geometric adjustment for extreme aspect-ratio outlier
                    x1, y1, x2, y2 = ann.bbox
                    w = max(8.0, x2 - x1)
                    h = max(8.0, y2 - y1)
                    if w / h > 2.8:
                        pad = 0.25 * w - 0.5 * h
                        y1 = max(0.0, y1 - max(6.0, pad))
                        y2 = min(float(frame.height), y2 + max(6.0, pad))
                    snap_bbox = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            return {
                "action": "snap_bbox",
                "label": f"Snap Box #{reason.annotation_id} Contour",
                "target_class": reason.target_class,
                "annotation_id": reason.annotation_id,
                "suggested_bbox": snap_bbox,
            }
        return {
            "action": "verify_frame",
            "label": "Mark Frame Verified",
            "target_class": reason.target_class,
            "annotation_id": None,
            "suggested_bbox": None,
        }

    def rescore_single_frame(
        self,
        image_id: str,
        new_annotations: list[BBoxAnnotation] | None = None,
        mark_verified: bool = False,
        budget_pct: float = 20.0,
    ) -> dict[str, Any]:
        """Update annotations on one frame, re-run all 12 detectors + Meta-Ranker in <15ms, and re-rank."""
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
        f_dict = {
            k: float(v)
            for k, v in row.items()
            if k != "image_id" and isinstance(v, (int, float, np.number))
        }
        updated_base_item = RankedFrameResult(
            rank=0,
            image_id=image_id,
            cvat_frame=frame.cvat_frame,
            risk_score=risk_score,
            raw_prob=round(p_new, 4),
            priority_tier=_assign_priority_tier(risk_score),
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
        self.base_queue = [
            updated_base_item if it.image_id == image_id else it for it in self.base_queue
        ]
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
        """Execute 1-Click Smart Fix for one SuspectRegion or all SuspectRegions on a frame."""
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
            fix = self.suggest_fix_for_reason(frame, r)
            act = fix["action"]
            if act == "relabel" and r.annotation_id is not None:
                for a in anns:
                    if a.ann_id == r.annotation_id:
                        a.category = r.target_class
            elif act == "add_box" and fix["suggested_bbox"] is not None:
                sb = [float(v) for v in fix["suggested_bbox"][:4]]
                if not any(
                    a.category == r.target_class and compute_iou(a.bbox, sb) >= 0.55 for a in anns
                ):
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

    def compute_detector_audit(self, active_budget_pct: float = 20.0) -> list[dict[str, Any]]:
        n = max(1, len(self.queue))
        k20 = max(1, int(round(n * 0.20)))
        k30 = max(1, int(round(n * 0.30)))
        k_act = max(1, int(round(n * np.clip(active_budget_pct, 1.0, 100.0) / 100.0)))

        top20_ids = {q.image_id for q in self.queue[:k20]}
        top30_ids = {q.image_id for q in self.queue[:k30]}
        act_ids = {q.image_id for q in self.queue[:k_act]}

        rows: list[dict[str, Any]] = []
        for spec in ALL_12_DETECTOR_SPECS:
            code = spec["code"]
            flagged_ids = [
                q.image_id
                for q in self.queue
                if any(r.issue_type == code for r in self.reasons_by_id.get(q.image_id, []))
            ]
            total_f = len(flagged_ids)
            in_20 = sum(1 for iid in flagged_ids if iid in top20_ids)
            in_30 = sum(1 for iid in flagged_ids if iid in top30_ids)
            in_act = sum(1 for iid in flagged_ids if iid in act_ids)
            rows.append(
                {
                    **spec,
                    "flagged_frames": total_f,
                    "captured_at_20_pct": round(in_20 / total_f * 100.0, 1) if total_f else 100.0,
                    "captured_at_30_pct": round(in_30 / total_f * 100.0, 1) if total_f else 100.0,
                    "captured_at_active_pct": round(in_act / total_f * 100.0, 1) if total_f else 100.0,
                }
            )
        return rows

    def compute_multi_budget_curve(self) -> list[dict[str, Any]]:
        budgets = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
        n = max(1, len(self.queue))
        has_gt = bool(self.ground_truths and len(self.ground_truths) == len(self.frames))
        curve: list[dict[str, Any]] = []

        total_prob = max(sum(q.raw_prob for q in self.queue), 1e-6)
        total_man_min = max(sum(q.estimated_manual_sec for q in self.queue) / 60.0, 1e-6)
        total_gt_err = (
            max(1, sum(1 for g in self.ground_truths if g.has_error)) if has_gt else 1
        )
        total_gt_saf = (
            max(1, sum(1 for g in self.ground_truths if g.has_safety_critical_error))
            if has_gt
            else 1
        )

        for b in budgets:
            k = max(1, int(round(n * b / 100.0)))
            sub = self.queue[:k]
            spot_min = sum(q.estimated_spotlight_sec for q in sub) / 60.0
            saved = max(0.0, (1.0 - spot_min / total_man_min) * 100.0)
            if has_gt:
                hits = sum(
                    1
                    for q in sub
                    if self.gt_by_id.get(q.image_id) and self.gt_by_id[q.image_id].has_error
                )
                saf_hits = sum(
                    1
                    for q in sub
                    if self.gt_by_id.get(q.image_id)
                    and self.gt_by_id[q.image_id].has_safety_critical_error
                )
                rec = round(hits / total_gt_err * 100.0, 1)
                srec = round(saf_hits / total_gt_saf * 100.0, 1)
                prec = round(hits / max(1, len(sub)) * 100.0, 1)
                lift = round((hits / total_gt_err) / max(0.01, len(sub) / n), 2)
            else:
                cap = sum(q.raw_prob for q in sub)
                rec = round(min(100.0, cap / total_prob * 100.0), 1)
                srec = rec
                prec = round(float(np.mean([q.raw_prob for q in sub])) * 100.0, 1)
                lift = round(rec / max(float(b), 1.0), 2)

            curve.append(
                {
                    "budget_pct": b,
                    "frames": k,
                    "recall_pct": rec,
                    "safety_recall_pct": srec,
                    "precision_pct": prec,
                    "lift": lift,
                    "time_saved_pct": round(saved, 1),
                    "is_ground_truth": has_gt,
                }
            )
        return curve

    def compute_domain_breakdown(self) -> list[dict[str, Any]]:
        buckets: dict[str, list[RankedFrameResult]] = {d: [] for d in OPERATIONAL_DOMAINS}
        for q in self.queue:
            f = self.frame_by_id[q.image_id]
            dom = assign_frame_domain(f.scene_attrs)
            buckets[dom].append(q)
        out: list[dict[str, Any]] = []
        for dom in OPERATIONAL_DOMAINS:
            items = buckets[dom]
            cnt = len(items)
            out.append(
                {
                    "domain": dom,
                    "frames": cnt,
                    "critical_frames": sum(1 for x in items if x.priority_tier == "CRITICAL"),
                    "mean_risk_score": round(float(np.mean([x.risk_score for x in items])), 1)
                    if cnt
                    else 0.0,
                }
            )
        return out


class SpotlightQCWorkspaceManager:
    """Thread-safe singleton managing real BDD100K datasets, uploads, and live CVAT sessions."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.config = load_config()
        self.ranker = self._load_or_init_ranker()
        self.datasets: dict[str, DatasetBundle] = {}
        self.dataset_specs: dict[str, dict[str, Any]] = {}
        self.active_dataset_id: str = ""
        self._register_builtin_datasets()

    def _load_or_init_ranker(self) -> SpotlightQCMetaRanker:
        model_path = PROJECT_ROOT / "outputs" / "ranker_model.joblib"
        if model_path.exists():
            try:
                return SpotlightQCMetaRanker.load(model_path)
            except Exception:
                pass
        return SpotlightQCMetaRanker()

    def _register_builtin_datasets(self) -> None:
        data_dir = PROJECT_ROOT / "data"

        # 1. Vinh's 2,000-frame 6-class 5-member CVAT team dataset + 92,825-box YOLO26m-DA & RT-DETR-l ensemble
        team_json = data_dir / "annotations_team_6class_2k.json"
        vinh_pq = data_dir / "vinh_da_ensemble_predictions.parquet"
        if team_json.exists() and vinh_pq.exists():
            self.dataset_specs["vinh_team_6class_2k"] = {
                "label": "BDD100K 6-Class Team CVAT (2,000 HD) + YOLO26m-DA & RT-DETR-l",
                "description": "2.000 ảnh 1280x720 gán thật bởi 5 thành viên (Bằng, Vinh, Châu, Thái, Giang) + 92.825 dự đoán 5-View Ensemble.",
                "json_path": team_json,
                "images_dir": data_dir / "team_6class_2k",
                "parquet_path": vinh_pq,
                "gt_path": None,
                "clean_ref_json": None,
            }

        # 2. 2,000-frame Val Benchmark Audit dataset with Ground-Truth Errors
        eval_json = (
            data_dir / "annotations_noisy_eval.json"
            if (data_dir / "annotations_noisy_eval.json").exists()
            else data_dir / "annotations_clean.json"
        )
        bang_pq = (
            data_dir / "bang_single_yolo26m_predictions.parquet"
            if (data_dir / "bang_single_yolo26m_predictions.parquet").exists()
            else data_dir / "model_predictions.parquet"
        )
        gt_json = data_dir / "ground_truth_errors.json"
        if eval_json.exists() and bang_pq.exists():
            self.dataset_specs["eval_2k_benchmark"] = {
                "label": "BDD100K Val 2k Benchmark Audit (Ground-Truth Recall@K)",
                "description": "2.000 ảnh BDD100K Val chuẩn đối chứng định lượng Recall@K, Lift & 12 Bộ Bắt Lỗi.",
                "json_path": eval_json,
                "images_dir": data_dir / "images_subset_2k",
                "parquet_path": bang_pq,
                "gt_path": gt_json if gt_json.exists() else None,
                "clean_ref_json": (data_dir / "annotations_clean.json")
                if (data_dir / "annotations_clean.json").exists()
                else None,
            }

        if "vinh_team_6class_2k" in self.dataset_specs:
            self.switch_dataset("vinh_team_6class_2k")
        elif self.dataset_specs:
            self.switch_dataset(next(iter(self.dataset_specs.keys())))

    def _build_bundle_from_spec(self, dataset_id: str, spec: dict[str, Any]) -> DatasetBundle:
        frames = parse_bdd100k_json(
            json_path=spec["json_path"],
            images_dir=spec["images_dir"],
            predictions_parquet=spec["parquet_path"],
        )
        gts = _load_ground_truths(spec["gt_path"]) if spec.get("gt_path") else None

        # Ensure ranker is fitted if ground truth exists or fit once from eval benchmark
        if not self.ranker.is_fitted and "eval_2k_benchmark" in self.dataset_specs:
            if dataset_id != "eval_2k_benchmark":
                ev_spec = self.dataset_specs["eval_2k_benchmark"]
                if ev_spec.get("gt_path"):
                    ev_frames = parse_bdd100k_json(
                        ev_spec["json_path"], ev_spec["images_dir"], ev_spec["parquet_path"]
                    )
                    ev_gts = _load_ground_truths(ev_spec["gt_path"])
                    from src.signals.extractor import extract_batch_signals

                    ev_df, _ = extract_batch_signals(ev_frames, self.config)
                    self.ranker.fit(ev_df, ev_gts)
                    self.ranker.save(PROJECT_ROOT / "outputs" / "ranker_model.joblib")

        # Build Pre-label reference snapshot for Pre-label vs Submitted Diff (#11 & #12)
        prelabel_by_id: dict[str, list[ModelPrediction]] = {}
        clean_ref = spec.get("clean_ref_json")
        if clean_ref and Path(clean_ref).exists() and Path(clean_ref) != Path(spec["json_path"]):
            clean_frames = parse_bdd100k_json(clean_ref)
            for cf in clean_frames:
                prelabel_by_id[cf.image_id] = [
                    ModelPrediction(
                        pred_id=a.ann_id,
                        category=a.category,
                        bbox=list(a.bbox),
                        confidence=0.90,
                        source="full",
                    )
                    for a in cf.annotations
                ]
        else:
            for f in frames:
                c_preds = _consolidate_predictions(f.predictions) if f.predictions else []
                strong = [
                    ModelPrediction(
                        pred_id=p_i,
                        category=p.category,
                        bbox=list(p.bbox),
                        confidence=p.confidence,
                        source="full",
                    )
                    for p_i, p in enumerate(c_preds, start=1)
                    if p.confidence >= 0.80 and float(p.votes) >= 4.0
                ]
                if strong:
                    prelabel_by_id[f.image_id] = strong

        return DatasetBundle(
            dataset_id=dataset_id,
            label=spec["label"],
            description=spec["description"],
            frames=frames,
            config=self.config,
            ranker=self.ranker,
            ground_truths=gts,
            prelabel_by_id=prelabel_by_id,
        )

    def switch_dataset(self, dataset_id: str) -> DatasetBundle:
        with self._lock:
            if dataset_id not in self.datasets:
                if dataset_id not in self.dataset_specs:
                    raise KeyError(f"Unknown dataset_id: {dataset_id}")
                self.datasets[dataset_id] = self._build_bundle_from_spec(
                    dataset_id, self.dataset_specs[dataset_id]
                )
            self.active_dataset_id = dataset_id
            return self.datasets[dataset_id]

    def active(self) -> DatasetBundle:
        with self._lock:
            return self.datasets[self.active_dataset_id]

    def list_datasets(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for did, spec in self.dataset_specs.items():
            loaded = self.datasets.get(did)
            out.append(
                {
                    "dataset_id": did,
                    "label": spec["label"],
                    "description": spec["description"],
                    "is_active": did == self.active_dataset_id,
                    "is_loaded": loaded is not None,
                    "total_frames": len(loaded.frames) if loaded else 2000,
                    "edited_count": len(loaded.edited_frames) if loaded else 0,
                }
            )
        for did, bundle in self.datasets.items():
            if did not in self.dataset_specs:
                out.append(
                    {
                        "dataset_id": did,
                        "label": bundle.label,
                        "description": bundle.description,
                        "is_active": did == self.active_dataset_id,
                        "is_loaded": True,
                        "total_frames": len(bundle.frames),
                        "edited_count": len(bundle.edited_frames),
                    }
                )
        return out

    def ingest_uploaded_batch(self, filename: str, raw_bytes: bytes) -> DatasetBundle:
        """Parse & score a user-uploaded real CVAT 1.1 XML, BDD100K JSON, or ZIP bundle."""
        with self._lock:
            safe_stem = Path(filename).stem.replace(" ", "_")[:32]
            did = f"upload_{safe_stem}_{int(time.time()) % 10000}"
            up_dir = PROJECT_ROOT / "data" / "uploaded_batches" / did
            up_dir.mkdir(parents=True, exist_ok=True)

            # Reuse predictions & local HD images from existing datasets whenever image_ids match
            known_img_paths: dict[str, str] = {}
            known_preds: dict[str, list[ModelPrediction]] = {}
            for b in self.datasets.values():
                for f in b.frames:
                    if f.image_path and Path(f.image_path).exists():
                        known_img_paths.setdefault(f.image_id, f.image_path)
                    if f.predictions:
                        known_preds.setdefault(f.image_id, f.predictions)

            # Also scan local image folders if needed
            for folder in [
                PROJECT_ROOT / "data" / "images_subset_2k",
                PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "train",
                PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "val",
                PROJECT_ROOT / "data" / "team_6class_2k" / "images" / "test",
            ]:
                if folder.exists():
                    for p in folder.glob("*.jpg"):
                        known_img_paths.setdefault(p.name, str(p))

            lower = filename.lower()
            frames: list[FrameRecord] = []

            if lower.endswith(".xml"):
                xml_file = up_dir / filename
                xml_file.write_bytes(raw_bytes)
                frames = parse_cvat_xml(xml_file)
            elif lower.endswith(".json"):
                json_file = up_dir / filename
                json_file.write_bytes(raw_bytes)
                frames = parse_bdd100k_json(json_file)
            elif lower.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                    zf.extractall(up_dir)
                for img_p in up_dir.rglob("*"):
                    if img_p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        known_img_paths[img_p.name] = str(img_p)
                xmls = list(up_dir.rglob("*.xml"))
                jsons = [j for j in up_dir.rglob("*.json") if "manifest" not in j.name]
                if xmls:
                    frames = parse_cvat_xml(xmls[0])
                elif jsons:
                    frames = parse_bdd100k_json(jsons[0])
                else:
                    # Parse YOLO .txt + images inside zip
                    txts = sorted(up_dir.rglob("*.txt"))
                    idx = 0
                    for txt_p in txts:
                        if txt_p.name in {"classes.txt", "train.txt", "val.txt"}:
                            continue
                        stem = txt_p.stem
                        img_match = next(
                            (
                                Path(p)
                                for k, p in known_img_paths.items()
                                if Path(k).stem == stem
                            ),
                            None,
                        )
                        img_name = img_match.name if img_match else f"{stem}.jpg"
                        w, h = 1280, 720
                        anns: list[BBoxAnnotation] = []
                        for l_i, line in enumerate(
                            txt_p.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1
                        ):
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            cid = int(float(parts[0]))
                            cx, cy, bw, bh = [float(x) for x in parts[1:5]]
                            cat = (
                                TEAM_6CLASS_NAMES[cid]
                                if 0 <= cid < len(TEAM_6CLASS_NAMES)
                                else (BDD100K_CLASSES[cid] if 0 <= cid < len(BDD100K_CLASSES) else "car")
                            )
                            x1 = max(0.0, (cx - bw / 2.0) * w)
                            y1 = max(0.0, (cy - bh / 2.0) * h)
                            x2 = min(float(w), (cx + bw / 2.0) * w)
                            y2 = min(float(h), (cy + bh / 2.0) * h)
                            anns.append(
                                BBoxAnnotation(ann_id=l_i, category=cat, bbox=[x1, y1, x2, y2])
                            )
                        frames.append(
                            FrameRecord(
                                image_id=img_name,
                                cvat_frame=idx,
                                width=w,
                                height=h,
                                image_path=str(img_match) if img_match else None,
                                annotations=anns,
                            )
                        )
                        idx += 1
            else:
                raise ValueError("Unsupported file format. Upload .xml (CVAT 1.1), .json (BDD100K), or .zip.")

            if not frames:
                raise ValueError("No valid annotated frames found in uploaded file.")

            # Attach matched local images & model predictions
            for pq_path in [
                PROJECT_ROOT / "data" / "vinh_da_ensemble_predictions.parquet",
                PROJECT_ROOT / "data" / "bang_single_yolo26m_predictions.parquet",
            ]:
                if pq_path.exists():
                    needed = {f.image_id for f in frames if f.image_id not in known_preds}
                    if needed:
                        df_pq = pd.read_parquet(pq_path)
                        sub_pq = df_pq[df_pq["image_id"].isin(needed)]
                        for iid, grp in sub_pq.groupby("image_id", sort=False):
                            plist: list[ModelPrediction] = []
                            for r in grp.itertuples(index=False):
                                probs = (
                                    json.loads(r.class_probs_json)
                                    if isinstance(r.class_probs_json, str)
                                    else {}
                                )
                                plist.append(
                                    ModelPrediction(
                                        pred_id=int(r.pred_id),
                                        category=str(r.category),
                                        bbox=[float(r.x1), float(r.y1), float(r.x2), float(r.y2)],
                                        confidence=float(r.confidence),
                                        class_probs=probs,
                                        source=str(getattr(r, "source", "full")),
                                    )
                                )
                            known_preds[str(iid)] = plist

            for f in frames:
                if not f.image_path and f.image_id in known_img_paths:
                    f.image_path = known_img_paths[f.image_id]
                if f.image_path and Path(f.image_path).exists():
                    b, g, bl = compute_image_optical_stats(f.image_path)
                    f.scene_attrs.brightness = b
                    f.scene_attrs.glare_ratio = g
                    f.scene_attrs.blur_score = bl
                    if b < 68.0:
                        f.scene_attrs.timeofday = "night"
                if not f.predictions and f.image_id in known_preds:
                    f.predictions = known_preds[f.image_id]

            bundle = DatasetBundle(
                dataset_id=did,
                label=f"Uploaded: {filename} ({len(frames)} frames)",
                description=f"User-uploaded real batch ({filename}).",
                frames=frames,
                config=self.config,
                ranker=self.ranker,
            )
            self.datasets[did] = bundle
            self.active_dataset_id = did
            return bundle

    def register_cvat_pulled_bundle(
        self, task_id: int, job_id: int, base_url: str, frames: list[FrameRecord]
    ) -> DatasetBundle:
        with self._lock:
            did = f"cvat_task{task_id}_job{job_id}"
            cfg_copy = copy.deepcopy(self.config)
            cfg_copy["cvat"]["base_url"] = base_url.strip().rstrip("/")
            cfg_copy["cvat"]["default_task_id"] = int(task_id)
            cfg_copy["cvat"]["default_job_id"] = int(job_id)

            # Attach ensemble predictions if any frame names match our 2,000 BDD100K images
            for pq_path in [
                PROJECT_ROOT / "data" / "vinh_da_ensemble_predictions.parquet",
                PROJECT_ROOT / "data" / "bang_single_yolo26m_predictions.parquet",
            ]:
                if pq_path.exists():
                    needed = {f.image_id for f in frames if not f.predictions}
                    if needed:
                        df_pq = pd.read_parquet(pq_path)
                        sub_pq = df_pq[df_pq["image_id"].isin(needed)]
                        for iid, grp in sub_pq.groupby("image_id", sort=False):
                            plist = [
                                ModelPrediction(
                                    pred_id=int(r.pred_id),
                                    category=str(r.category),
                                    bbox=[float(r.x1), float(r.y1), float(r.x2), float(r.y2)],
                                    confidence=float(r.confidence),
                                    class_probs=json.loads(r.class_probs_json)
                                    if isinstance(r.class_probs_json, str)
                                    else {},
                                    source=str(getattr(r, "source", "full")),
                                )
                                for r in grp.itertuples(index=False)
                            ]
                            for f in frames:
                                if f.image_id == str(iid):
                                    f.predictions = plist

            bundle = DatasetBundle(
                dataset_id=did,
                label=f"CVAT Live Task #{task_id} / Job #{job_id} ({len(frames)} frames)",
                description=f"Live synced from {base_url}",
                frames=frames,
                config=cfg_copy,
                ranker=self.ranker,
            )
            self.datasets[did] = bundle
            self.active_dataset_id = did
            return bundle


_WORKSPACE_SINGLETON: SpotlightQCWorkspaceManager | None = None
_SINGLETON_LOCK = threading.Lock()


def get_workspace_manager() -> SpotlightQCWorkspaceManager:
    global _WORKSPACE_SINGLETON
    with _SINGLETON_LOCK:
        if _WORKSPACE_SINGLETON is None:
            _WORKSPACE_SINGLETON = SpotlightQCWorkspaceManager()
        return _WORKSPACE_SINGLETON
