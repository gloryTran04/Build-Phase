"""Human-in-the-Loop Online Active Learning (Active Label Cleaning) for SpotlightQC."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.evaluation.metrics import evaluate_ranking_metrics
from src.ranker.meta_ranker import VISION_FEATURE_COLS
from src.schemas import ErrorGroundTruth, FrameRecord, RankedFrameResult

ACTIVE_FEEDBACK_FEATURES: list[str] = [
    c
    for c in VISION_FEATURE_COLS
    if c
    in {
        "mdl_missing_count",
        "mdl_sahi_missing_count",
        "mdl_missing_max_excess",
        "mdl_class_conflict_count",
        "mdl_class_max_margin",
        "mdl_boundary_bad_count",
        "mdl_boundary_min_iou",
        "mdl_ghost_box_count",
        "cccl_overlooked_max",
        "cccl_overlooked_cnt",
        "cccl_swap_max",
        "cccl_contain_gap_max",
        "cccl_boundary_min_iou",
        "cccl_ghost_max",
        "cccl_unflagged_occ_cont",
        "geom_occ_conflict_count",
        "geom_trunc_conflict_count",
        "geom_duplicate_count",
        "geom_perspective_outlier_count",
        "geom_max_unflagged_occ_ratio",
        "geom_max_dup_iou",
        "scene_box_count",
        "scene_is_night",
        "scene_is_adverse_weather",
        "scene_hazard_index",
        "total_suspect_regions",
        "raw_issue_sum",
    }
]


def _assign_tier(score_100: float) -> str:
    if score_100 >= 72.0:
        return "CRITICAL"
    if score_100 >= 48.0:
        return "HIGH"
    if score_100 >= 25.0:
        return "MEDIUM"
    return "LOW"


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class ActiveLabelCleaningEngine:
    """Online Human-in-the-Loop Active Label Cleaning controller (< 0.15s per feedback update).

    Combines three complementary mechanisms as reviewers confirm bugs or dismiss clean frames:
      1. Beta-Binomial Pattern Posterior Reliability: learns dataset-specific precision of each
         `pattern_key` (e.g. `MISSING_OBJECT:traffic sign:night` vs `OCCLUSION_CONFLICT:car`).
      2. Prior-Anchored Residual Calibration: updates feature-space log-odds residuals around the
         base Meta-Ranker via L2-regularized Ridge regression in log-odds space so even 3-5 clicks
         generalize smoothly across unreviewed frames without overfitting.
      3. Dynamic Exploration-Exploitation Acquisition: balances defect probability P(error|x) with
         ensemble epistemic uncertainty U(x) and pattern diversity during early review rounds.
    """

    def __init__(
        self,
        alpha_prior: float = 2.2,
        beta_prior: float = 2.2,
        ridge_alpha: float = 45.0,
        exploration_init: float = 0.08,
        exploration_decay: float = 35.0,
    ) -> None:
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.ridge_alpha = ridge_alpha
        self.exploration_init = exploration_init
        self.exploration_decay = exploration_decay

    def compute_pattern_posteriors(
        self,
        queue: list[RankedFrameResult],
        decisions: dict[str, str],
        base_prob_by_id: dict[str, float] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Compute Surprise-Calibrated Beta-Binomial posterior reliability for each pattern_key."""
        tp_counts: Counter[str] = Counter()
        fp_counts: Counter[str] = Counter()
        surprise_sums: dict[str, float] = defaultdict(float)

        for item in queue:
            verdict = decisions.get(item.image_id)
            if verdict not in {"confirmed_bug", "clean_pass", "false_alarm"}:
                continue
            is_pos = verdict == "confirmed_bug"
            y_val = 1.0 if is_pos else 0.0
            p0 = float(base_prob_by_id.get(item.image_id, item.raw_prob)) if base_prob_by_id else float(item.raw_prob)
            # Blend expectation toward 0.55 prior so clear confirmations on new batches still gain boost
            exp_p = 0.65 * p0 + 0.35 * 0.50
            seen_pks = {r.pattern_key for r in item.reasons if r.pattern_key}
            for pk in seen_pks:
                if is_pos:
                    tp_counts[pk] += 1
                else:
                    fp_counts[pk] += 1
                surprise_sums[pk] += y_val - exp_p

        stats: dict[str, dict[str, float]] = {}
        for pk in sorted(set(tp_counts) | set(fp_counts)):
            tp = float(tp_counts[pk])
            fp = float(fp_counts[pk])
            n_obs = tp + fp
            post_mean = (self.alpha_prior + tp) / (self.alpha_prior + self.beta_prior + n_obs)
            mean_surprise = surprise_sums[pk] / (n_obs + 2.8)
            rel_mult = float(np.clip(np.exp(1.65 * mean_surprise), 0.28, 1.80))
            stats[pk] = {
                "tp": tp,
                "fp": fp,
                "posterior_precision": round(post_mean, 4),
                "mean_surprise": round(mean_surprise, 4),
                "reliability_multiplier": round(rel_mult, 4),
            }
        return stats

    def score_with_feedback(
        self,
        feature_df: pd.DataFrame,
        base_queue_by_id: dict[str, RankedFrameResult],
        base_probs: np.ndarray,
        uncertainties: np.ndarray,
        decisions: dict[str, str],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, float]]]:
        """Compute Martingale-calibrated posterior probabilities and boundary-focused acquisition scores."""
        n = len(feature_df)
        image_ids = feature_df["image_id"].tolist()
        base_prob_by_id = dict(zip(image_ids, base_probs.tolist()))
        base_queue_list = [base_queue_by_id[iid] for iid in image_ids if iid in base_queue_by_id]
        pattern_stats = self.compute_pattern_posteriors(base_queue_list, decisions, base_prob_by_id=base_prob_by_id)

        # Boundary-focused uncertainty bonus (only breaks ties near the Top-20% decision margin)
        boundary_gate = 4.0 * base_probs * (1.0 - base_probs)

        if not decisions:
            acq0 = base_probs + (self.exploration_init * 0.25) * uncertainties * boundary_gate
            return base_probs.copy(), np.clip(acq0, 0.005, 0.999), pattern_stats

        # 1. Surprise-calibrated pattern log-odds shift
        pattern_logit_shift = np.zeros(n, dtype=np.float64)
        for idx, iid in enumerate(image_ids):
            q_item = base_queue_by_id.get(iid)
            if q_item is None or not q_item.reasons:
                continue
            mults = [
                pattern_stats[r.pattern_key]["reliability_multiplier"]
                for r in q_item.reasons
                if r.pattern_key in pattern_stats
            ]
            if mults:
                pattern_logit_shift[idx] = 0.95 * np.log(max(float(np.mean(mults)), 0.25))

        # 2. Zero-centered Martingale Residual Ridge on visual features (zero drift when surprise == 0)
        use_cols = [c for c in ACTIVE_FEEDBACK_FEATURES if c in feature_df.columns]
        X_raw = feature_df[use_cols].to_numpy(dtype=np.float64)
        X_sq = np.sign(X_raw) * np.log1p(np.abs(X_raw))
        med = np.median(X_sq, axis=0)
        iqr = np.maximum(np.percentile(X_sq, 75, axis=0) - np.percentile(X_sq, 25, axis=0), 0.20)
        X_norm = np.clip((X_sq - med) / iqr, -4.0, 5.0)

        base_logits = _logit(base_probs)
        obs_indices: list[int] = []
        obs_residuals: list[float] = []
        for idx, iid in enumerate(image_ids):
            verdict = decisions.get(iid)
            if verdict == "confirmed_bug":
                obs_indices.append(idx)
                obs_residuals.append(2.1 * (1.0 - float(base_probs[idx])))
            elif verdict in {"clean_pass", "false_alarm"}:
                obs_indices.append(idx)
                obs_residuals.append(2.1 * (0.0 - float(base_probs[idx])))

        feat_logit_shift = np.zeros(n, dtype=np.float64)
        if len(obs_indices) >= 4:
            reg = Ridge(alpha=self.ridge_alpha, fit_intercept=False, random_state=42)
            reg.fit(X_norm[obs_indices], np.array(obs_residuals, dtype=np.float64))
            feat_logit_shift = np.clip(reg.predict(X_norm), -1.40, 1.40)

        post_probs = _sigmoid(base_logits + 0.70 * pattern_logit_shift + 0.55 * feat_logit_shift)
        post_probs = np.clip(post_probs, 0.005, 0.998)

        # 3. Boundary-aware Acquisition Score
        t_steps = float(len(obs_indices))
        lam = self.exploration_init * float(np.exp(-t_steps / max(self.exploration_decay, 1.0)))
        post_boundary = 4.0 * post_probs * (1.0 - post_probs)
        acquisition = post_probs + lam * uncertainties * post_boundary
        return post_probs, np.clip(acquisition, 0.005, 0.999), pattern_stats

    def rerank_queue_online(
        self,
        base_queue: list[RankedFrameResult],
        feature_df: pd.DataFrame,
        base_probs: np.ndarray,
        uncertainties: np.ndarray,
        decisions: dict[str, str],
        dismissed_patterns: set[str] | None = None,
        budget_pct: float = 20.0,
    ) -> tuple[list[RankedFrameResult], dict[str, Any]]:
        """Re-score and re-order the review queue in < 20ms based on live reviewer decisions."""
        t0 = time.perf_counter()
        dismissed = dismissed_patterns or set()
        base_by_id = {item.image_id: item for item in base_queue}
        eff_frac = float(np.clip(float(budget_pct) / 100.0, 0.01, 1.0))
        k_budget = max(1, int(round(len(base_queue) * eff_frac)))
        old_budget_ids = {item.image_id for item in base_queue[:k_budget]}
        k20_legacy = max(1, int(len(base_queue) * 0.20))
        old_top20_ids = {item.image_id for item in base_queue[:k20_legacy]}

        post_probs, acq_scores, pattern_stats = self.score_with_feedback(
            feature_df=feature_df,
            base_queue_by_id=base_by_id,
            base_probs=base_probs,
            uncertainties=uncertainties,
            decisions=decisions,
        )

        prob_map = dict(zip(feature_df["image_id"].tolist(), post_probs.tolist()))
        acq_map = dict(zip(feature_df["image_id"].tolist(), acq_scores.tolist()))
        unc_map = dict(zip(feature_df["image_id"].tolist(), uncertainties.tolist()))

        updated_items: list[RankedFrameResult] = []
        for item in base_queue:
            iid = item.image_id
            p_val = float(prob_map.get(iid, item.raw_prob))
            acq_val = float(acq_map.get(iid, p_val))
            u_val = float(unc_map.get(iid, 0.15))
            new_reasons = list(item.reasons)

            # Apply explicit 1-click pattern dismissals if any
            if dismissed and new_reasons:
                removed_c = sum(r.risk_contribution for r in new_reasons if r.pattern_key in dismissed)
                new_reasons = [r for r in new_reasons if r.pattern_key not in dismissed]
                if removed_c > 0:
                    p_val = max(0.02, p_val - min(p_val - 0.02, (removed_c / 100.0) * 1.15))
                    acq_val = max(0.02, acq_val - min(acq_val - 0.02, (removed_c / 100.0) * 1.15))

            verdict = decisions.get(iid)
            if verdict == "confirmed_bug":
                display_score = round(max(95.0, p_val * 100.0), 2)
            elif verdict in {"clean_pass", "false_alarm"}:
                display_score = round(min(8.0, p_val * 20.0), 2)
            else:
                display_score = round(acq_val * 100.0, 2)

            new_fdict = dict(item.feature_dict)
            new_fdict["epistemic_uncertainty"] = round(u_val, 4)
            new_fdict["posterior_prob"] = round(p_val, 4)

            cloned = replace(
                item,
                raw_prob=round(p_val, 4),
                risk_score=display_score,
                priority_tier=_assign_tier(display_score),
                reasons=new_reasons,
                feature_dict=new_fdict,
            )
            updated_items.append(cloned)

        updated_items.sort(key=lambda r: r.risk_score, reverse=True)
        for rank_i, it in enumerate(updated_items, start=1):
            it.rank = rank_i

        k20 = max(1, int(len(updated_items) * 0.20))
        new_top20_ids = {it.image_id for it in updated_items[:k20]}
        newly_promoted = len((new_top20_ids - old_top20_ids) - set(decisions.keys()))
        new_budget_ids = {it.image_id for it in updated_items[:k_budget]}
        newly_promoted_budget = len((new_budget_ids - old_budget_ids) - set(decisions.keys()))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        meta = {
            "n_feedback": len(decisions),
            "n_confirmed_bugs": sum(1 for v in decisions.values() if v == "confirmed_bug"),
            "n_clean_dismissed": sum(1 for v in decisions.values() if v in {"clean_pass", "false_alarm"}),
            "newly_promoted_to_top20": newly_promoted,
            "newly_promoted_to_budget": newly_promoted_budget,
            "budget_pct": round(float(budget_pct), 1),
            "pattern_posteriors": pattern_stats,
            "elapsed_ms": elapsed_ms,
        }
        return updated_items, meta


def simulate_active_learning_session(
    frames: list[FrameRecord],
    feature_df: pd.DataFrame,
    base_queue: list[RankedFrameResult],
    base_probs: np.ndarray,
    uncertainties: np.ndarray,
    ground_truths: list[ErrorGroundTruth],
    config: dict[str, Any],
    budget_pct: float = 20.0,
    step_size: int = 20,
) -> dict[str, Any]:
    """Run leak-free Sequential Active Label Cleaning under the exact same review budget as Static Top-20%.

    At each micro-round of `step_size` frames, the simulated human reviewer inspects the top
    `step_size` unreviewed frames proposed by `ActiveLabelCleaningEngine`, reveals ONLY those
    frames' true binary verdicts (`confirmed_bug` vs `clean_pass`), and updates the engine for
    selecting the remaining budget slots. Every inspected frame counts strictly against the budget.
    """
    n_total = len(frames)
    k_budget = max(1, int(round(n_total * (budget_pct / 100.0))))
    gt_map = {g.image_id: g for g in ground_truths}
    base_by_id = {item.image_id: item for item in base_queue}
    image_ids = feature_df["image_id"].tolist()

    engine = ActiveLabelCleaningEngine()
    decisions: dict[str, str] = {}
    inspected_order: list[str] = []
    curve_rows: list[dict[str, Any]] = []

    total_errors = max(1, sum(1 for g in ground_truths if g.has_error))
    static_order = [item.image_id for item in base_queue]

    while len(inspected_order) < k_budget:
        _, acq_scores, _ = engine.score_with_feedback(
            feature_df=feature_df,
            base_queue_by_id=base_by_id,
            base_probs=base_probs,
            uncertainties=uncertainties,
            decisions=decisions,
        )
        # Pick top `take_n` uninspected frames
        take_n = min(step_size, k_budget - len(inspected_order))
        uninspected = [
            (acq_scores[idx], image_ids[idx])
            for idx in range(n_total)
            if image_ids[idx] not in decisions
        ]
        uninspected.sort(key=lambda pair: pair[0], reverse=True)

        for _, chosen_id in uninspected[:take_n]:
            inspected_order.append(chosen_id)
            is_err = gt_map[chosen_id].has_error
            decisions[chosen_id] = "confirmed_bug" if is_err else "clean_pass"

        k_cur = len(inspected_order)
        al_caught = sum(1 for iid in inspected_order if gt_map[iid].has_error)
        st_caught = sum(1 for iid in static_order[:k_cur] if gt_map[iid].has_error)
        curve_rows.append(
            {
                "frames_reviewed": k_cur,
                "budget_pct": round(100.0 * k_cur / n_total, 2),
                "static_recall_pct": round(100.0 * st_caught / total_errors, 2),
                "active_learning_recall_pct": round(100.0 * al_caught / total_errors, 2),
                "recall_gain_pct": round(100.0 * (al_caught - st_caught) / total_errors, 2),
            }
        )

    # Convert exact sequential inspection order into synthetic monotonic scores so
    # `evaluate_ranking_metrics` computes official apples-to-apples M13 metrics at Top 10%/20%/30%
    _, final_acq, final_patterns = engine.score_with_feedback(
        feature_df=feature_df,
        base_queue_by_id=base_by_id,
        base_probs=base_probs,
        uncertainties=uncertainties,
        decisions=decisions,
    )
    rank_pos = {iid: pos for pos, iid in enumerate(inspected_order)}
    al_eval_scores = np.zeros(n_total, dtype=np.float64)
    for idx, iid in enumerate(image_ids):
        if iid in rank_pos:
            # Strictly preserve exact sequential order paid during the 20% budget
            al_eval_scores[idx] = 1.0 - 0.5 * (rank_pos[iid] / max(1, k_budget))
        else:
            # Remaining 80% unreviewed frames ordered by learned posterior after budget
            al_eval_scores[idx] = 0.49 * float(final_acq[idx])

    al_metrics = evaluate_ranking_metrics(
        al_eval_scores,
        frames,
        ground_truths,
        config,
        method_name="Pilot+: SpotlightQC (DA + Online Active Learning)",
        uses_spotlight_pinpoint=True,
    )
    static_metrics = evaluate_ranking_metrics(
        base_probs,
        frames,
        ground_truths,
        config,
        method_name="Pilot: SpotlightQC (Static DA + GBDT)",
        uses_spotlight_pinpoint=True,
    )

    return {
        "static_metrics": static_metrics,
        "active_metrics": al_metrics,
        "curve_df": pd.DataFrame(curve_rows),
        "learned_patterns": final_patterns,
        "al_eval_scores": al_eval_scores,
    }
