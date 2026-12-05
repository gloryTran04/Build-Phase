"""GBDT Meta-Ranker (LightGBM histogram architecture) and Baseline Rankers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from src.schemas import ErrorGroundTruth, FrameRecord
from src.signals.geometry_rules import compute_iou

RANKER_FEATURE_COLS: list[str] = [
    "mdl_missing_count",
    "mdl_sahi_missing_count",
    "mdl_missing_risk_sum",
    "mdl_missing_max_excess",
    "mdl_class_conflict_count",
    "mdl_class_conflict_sum",
    "mdl_class_max_margin",
    "mdl_boundary_bad_count",
    "mdl_boundary_gap_sum",
    "mdl_boundary_min_iou",
    "mdl_ghost_box_count",
    "mdl_max_safety_issue",
    "geom_occ_conflict_count",
    "geom_trunc_conflict_count",
    "geom_duplicate_count",
    "geom_perspective_outlier_count",
    "geom_max_unflagged_occ_ratio",
    "geom_max_dup_iou",
    "geom_total_rule_violations",
    "scene_box_count",
    "scene_small_box_ratio",
    "scene_vru_count",
    "scene_ego_close_vru_count",
    "scene_is_night",
    "scene_is_adverse_weather",
    "scene_brightness",
    "scene_glare_ratio",
    "scene_blur_score",
    "scene_hazard_index",
    "tel_speed_ratio",
    "tel_is_rushed",
    "total_suspect_regions",
    "raw_issue_sum",
    "hazard_amplified_risk",
]


def score_analytical_prior(feature_df: pd.DataFrame) -> np.ndarray:
    """Zero-shot calibrated analytical risk score in [0, 1] used as prior & tie-breaker."""
    raw = (
        feature_df["hazard_amplified_risk"].to_numpy(dtype=np.float64)
        + 14.0 * feature_df["tel_is_rushed"].to_numpy(dtype=np.float64)
        + 3.5 * feature_df["scene_hazard_index"].to_numpy(dtype=np.float64)
    )
    # Smooth logistic squash calibrated around typical defect sum ~ 22.0
    probs = 1.0 / (1.0 + np.exp(-(raw - 16.0) / 9.5))
    return np.clip(probs, 0.01, 0.995)


class SpotlightQCMetaRanker:
    """Histogram GBDT (LightGBM architecture) Meta-Ranker with safety-aware sample weighting."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_cols = list(RANKER_FEATURE_COLS)
        self.model = self._build_estimator()
        self.is_fitted = False

    def _build_estimator(self) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.055,
            max_depth=4,
            min_samples_leaf=14,
            l2_regularization=1.5,
            random_state=self.random_state,
        )

    def _make_targets_and_weights(
        self,
        ground_truths: list[ErrorGroundTruth],
    ) -> tuple[np.ndarray, np.ndarray]:
        y = np.array([1 if gt.has_error else 0 for gt in ground_truths], dtype=np.int32)
        weights = np.array(
            [
                1.45
                if gt.has_safety_critical_error
                else (1.15 if len(gt.injected_errors) >= 2 else 1.0)
                for gt in ground_truths
            ],
            dtype=np.float64,
        )
        return y, weights

    def fit(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
    ) -> "SpotlightQCMetaRanker":
        X = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
        y, sample_weight = self._make_targets_and_weights(ground_truths)
        self.model = self._build_estimator()
        self.model.fit(X, y, sample_weight=sample_weight)
        self.is_fitted = True
        return self

    def predict_scores(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Predict final calibrated risk probabilities in [0, 1]."""
        prior = score_analytical_prior(feature_df)
        if not self.is_fitted:
            return prior
        X = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
        gbdt_prob = self.model.predict_proba(X)[:, 1]
        # Blend 78% learned GBDT probability + 22% monotonic analytical prior for crisp ranking ties
        return np.clip(0.78 * gbdt_prob + 0.22 * prior, 0.005, 0.998)

    def fit_predict_oof(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
        n_splits: int = 5,
    ) -> np.ndarray:
        """Compute leak-free Out-of-Fold risk probabilities via Stratified K-Fold CV."""
        X = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
        y, sample_weight = self._make_targets_and_weights(ground_truths)
        prior = score_analytical_prior(feature_df)

        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        effective_splits = min(n_splits, max(2, min(n_pos, n_neg)))
        if min(n_pos, n_neg) < 2:
            self.is_fitted = False
            return prior

        oof_gbdt = np.zeros(len(feature_df), dtype=np.float64)
        skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=self.random_state)

        for train_idx, val_idx in skf.split(X, y):
            fold_model = self._build_estimator()
            fold_model.fit(X[train_idx], y[train_idx], sample_weight=sample_weight[train_idx])
            oof_gbdt[val_idx] = fold_model.predict_proba(X[val_idx])[:, 1]

        # Fit final model on full dataset for downstream inference / saving
        self.fit(feature_df, ground_truths)
        return np.clip(0.78 * oof_gbdt + 0.22 * prior, 0.005, 0.998)

    def compute_feature_importances(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
    ) -> pd.DataFrame:
        """Compute permutation feature importance for transparent reporting."""
        if not self.is_fitted:
            self.fit(feature_df, ground_truths)
        X = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
        y, _ = self._make_targets_and_weights(ground_truths)
        perm = permutation_importance(
            self.model, X, y, n_repeats=6, random_state=self.random_state
        )
        imp_df = pd.DataFrame(
            {
                "feature": self.feature_cols,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        ).sort_values("importance_mean", ascending=False)
        return imp_df.reset_index(drop=True)

    def save(self, model_path: Path | str) -> None:
        out = Path(model_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"feature_cols": self.feature_cols, "model": self.model}, out)

    @classmethod
    def load(cls, model_path: Path | str) -> "SpotlightQCMetaRanker":
        payload: dict[str, Any] = joblib.load(Path(model_path))
        inst = cls()
        inst.feature_cols = payload["feature_cols"]
        inst.model = payload["model"]
        inst.is_fitted = True
        return inst


# ---------------------------------------------------------------------------
# Baseline Rankers for Honest Apples-to-Apples M13 Benchmarking
# ---------------------------------------------------------------------------

def score_random_baseline(n_frames: int, seed: int = 42) -> np.ndarray:
    """Baseline 1: Random 20% spot-check ordering."""
    rng = np.random.default_rng(seed)
    return rng.random(n_frames)


def score_box_count_baseline(feature_df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Baseline 2: Simple heuristic prioritizing frames with the most bounding boxes."""
    rng = np.random.default_rng(seed)
    counts = feature_df["scene_box_count"].to_numpy(dtype=np.float64)
    # Tiny deterministic jitter only to break exact integer ties cleanly
    return counts + rng.uniform(0.0, 0.01, size=len(counts))


def score_single_model_naive_baseline(frames: list[FrameRecord]) -> np.ndarray:
    """Baseline 3: Naive Single-Model comparison (uncalibrated full-frame YOLO conf >= 0.45).

    Suffers from classic real-world pitfalls:
      - No SAHI sliced small-object detection -> misses dropped small lights/signs/pedestrians.
      - No night/rain/glare threshold calibration -> fooled by wet road / headlight false positives.
      - No geometric occlusion/truncation/duplicate rules -> blind to attribute & duplicate errors.
    """
    scores = np.zeros(len(frames), dtype=np.float64)
    for idx, frame in enumerate(frames):
        full_preds = [p for p in frame.predictions if p.source == "full" and p.confidence >= 0.45]
        anns = frame.annotations

        unmatched_preds = 0
        mismatch_score = 0.0
        for p in full_preds:
            best_iou = 0.0
            best_ann = None
            for a in anns:
                iou = compute_iou(p.bbox, a.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_ann = a
            if best_iou < 0.35:
                unmatched_preds += 1
                mismatch_score += p.confidence
            elif best_ann is not None:
                if best_ann.category != p.category:
                    mismatch_score += 0.65
                elif best_iou < 0.68:
                    mismatch_score += 0.70 - best_iou

        unmatched_anns = 0
        for a in anns:
            best_iou = max((compute_iou(a.bbox, p.bbox) for p in full_preds), default=0.0)
            if best_iou < 0.35:
                unmatched_anns += 1

        scores[idx] = mismatch_score + 0.55 * abs(len(full_preds) - len(anns)) + 0.35 * (
            unmatched_preds + unmatched_anns
        )
    return scores
