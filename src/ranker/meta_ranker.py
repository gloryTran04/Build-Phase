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
    "cccl_overlooked_max",
    "cccl_overlooked_sum",
    "cccl_overlooked_safety_max",
    "cccl_overlooked_cnt",
    "cccl_swap_max",
    "cccl_swap_sum",
    "cccl_contain_gap_max",
    "cccl_contain_gap_cnt",
    "cccl_boundary_min_iou",
    "cccl_ghost_max",
    "cccl_unflagged_occ_cont",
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

VISION_FEATURE_COLS: list[str] = [
    c
    for c in RANKER_FEATURE_COLS
    if not c.startswith("tel_")
    and not c.startswith("mdl_")
    and c not in {"raw_issue_sum", "hazard_amplified_risk", "total_suspect_regions"}
]


def _col_arr(df: pd.DataFrame, col: str) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy(dtype=np.float64)
    return np.zeros(len(df), dtype=np.float64)


def score_analytical_prior(feature_df: pd.DataFrame) -> np.ndarray:
    """Zero-shot calibrated analytical risk score in [0, 1] used as prior & tie-breaker."""
    cccl_signal = (
        28.0 * _col_arr(feature_df, "cccl_overlooked_safety_max")
        + 24.0 * _col_arr(feature_df, "cccl_swap_max")
        + 22.0 * _col_arr(feature_df, "cccl_contain_gap_max")
        + 14.0 * _col_arr(feature_df, "cccl_unflagged_occ_cont")
    )
    raw = (
        feature_df["hazard_amplified_risk"].to_numpy(dtype=np.float64)
        + 0.45 * cccl_signal
        + 14.0 * feature_df["tel_is_rushed"].to_numpy(dtype=np.float64)
        + 3.5 * feature_df["scene_hazard_index"].to_numpy(dtype=np.float64)
    )
    # Smooth logistic squash calibrated around typical defect sum ~ 22.0
    probs = 1.0 / (1.0 + np.exp(-(raw - 16.0) / 10.5))
    return np.clip(probs, 0.01, 0.995)


class SpotlightQCMetaRanker:
    """Dual-Mode LightGBM Meta-Ranker (full telemetry + pure-vision CVAT mode) with SHAP."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_cols = list(RANKER_FEATURE_COLS)
        self.vision_feature_cols = list(VISION_FEATURE_COLS)
        self.backend = "hist_gbdt"
        self.model = self._build_estimator()
        self.vision_model = self._build_estimator()
        self.is_fitted = False

    def _has_telemetry_signal(self, feature_df: pd.DataFrame) -> bool:
        """Return True iff feature_df carries genuine non-constant annotator timing telemetry."""
        if "tel_speed_ratio" not in feature_df.columns or len(feature_df) == 0:
            return False
        if len(feature_df) == 1:
            rushed = float(feature_df["tel_is_rushed"].iloc[0]) if "tel_is_rushed" in feature_df.columns else 0.0
            ratio = float(feature_df["tel_speed_ratio"].iloc[0])
            return rushed > 0.5 and abs(ratio - 1.0) > 1e-3
        return float(feature_df["tel_speed_ratio"].std(ddof=0)) > 1e-3

    def _build_estimator(self) -> Any:
        try:
            from lightgbm import LGBMClassifier

            self.backend = "lightgbm"
            return LGBMClassifier(
                n_estimators=160,
                learning_rate=0.045,
                max_depth=4,
                num_leaves=15,
                min_child_samples=16,
                reg_alpha=0.5,
                reg_lambda=2.0,
                subsample=0.85,
                colsample_bytree=0.80,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=1,
            )
        except Exception:
            self.backend = "hist_gbdt"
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
                2.40
                if gt.has_safety_critical_error
                else (1.20 if len(gt.injected_errors) >= 2 else 1.0)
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
        y, sample_weight = self._make_targets_and_weights(ground_truths)
        X_full = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
        self.model = self._build_estimator()
        self.model.fit(X_full, y, sample_weight=sample_weight)

        X_vis = feature_df[self.vision_feature_cols].to_numpy(dtype=np.float64)
        self.vision_model = self._build_estimator()
        self.vision_model.fit(X_vis, y, sample_weight=sample_weight)

        self.is_fitted = True
        return self

    def predict_scores(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Predict final calibrated risk probabilities in [0, 1], auto-routing pure-vision CVAT batches."""
        prior = score_analytical_prior(feature_df)
        if not self.is_fitted:
            return prior
        use_tel = self._has_telemetry_signal(feature_df) or (getattr(self, "vision_model", None) is None)
        if use_tel:
            X = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
            gbdt_prob = self.model.predict_proba(X)[:, 1]
            return np.clip(0.88 * gbdt_prob + 0.12 * prior, 0.005, 0.998)
        X_vis = feature_df[self.vision_feature_cols].to_numpy(dtype=np.float64)
        vision_prob = self.vision_model.predict_proba(X_vis)[:, 1]
        return np.clip(0.92 * vision_prob + 0.08 * prior, 0.005, 0.998)

    def fit_predict_oof(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
        n_splits: int = 5,
    ) -> np.ndarray:
        """Compute leak-free Out-of-Fold risk probabilities via Stratified K-Fold CV."""
        use_tel = self._has_telemetry_signal(feature_df)
        active_cols = self.feature_cols if use_tel else self.vision_feature_cols
        X = feature_df[active_cols].to_numpy(dtype=np.float64)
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

        # Fit both full-feature and pure-vision models on full dataset for downstream inference
        self.fit(feature_df, ground_truths)
        blend = 0.88 if use_tel else 0.92
        return np.clip(blend * oof_gbdt + (1.0 - blend) * prior, 0.005, 0.998)

    def compute_feature_importances(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
    ) -> pd.DataFrame:
        """Compute SHAP global feature importance (with permutation fallback)."""
        if not self.is_fitted:
            self.fit(feature_df, ground_truths)
        use_tel = self._has_telemetry_signal(feature_df) or (getattr(self, "vision_model", None) is None)
        active_cols = self.feature_cols if use_tel else self.vision_feature_cols
        active_model = self.model if use_tel else self.vision_model
        X = feature_df[active_cols].to_numpy(dtype=np.float64)
        y, _ = self._make_targets_and_weights(ground_truths)

        shap_vals_abs: np.ndarray | None = None
        if self.backend == "lightgbm" and len(X) >= 10:
            try:
                import shap

                explainer = shap.TreeExplainer(active_model)
                sv = explainer.shap_values(X)
                if isinstance(sv, list):
                    sv_pos = np.asarray(sv[1] if len(sv) > 1 else sv[0], dtype=np.float64)
                else:
                    sv_arr = np.asarray(sv, dtype=np.float64)
                    sv_pos = sv_arr[:, :, 1] if sv_arr.ndim == 3 else sv_arr
                shap_vals_abs = np.mean(np.abs(sv_pos), axis=0)
            except Exception:
                shap_vals_abs = None

        perm = permutation_importance(
            active_model, X, y, n_repeats=6, random_state=self.random_state
        )
        imp_mean = shap_vals_abs if shap_vals_abs is not None else perm.importances_mean
        imp_df = pd.DataFrame(
            {
                "feature": active_cols,
                "importance_mean": imp_mean,
                "importance_std": perm.importances_std,
                "perm_importance_mean": perm.importances_mean,
                "shap_mean_abs": shap_vals_abs if shap_vals_abs is not None else 0.0,
            }
        ).sort_values("importance_mean", ascending=False)
        return imp_df.reset_index(drop=True)

    def save(self, model_path: Path | str) -> None:
        out = Path(model_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "feature_cols": self.feature_cols,
                "model": self.model,
                "vision_feature_cols": self.vision_feature_cols,
                "vision_model": self.vision_model,
            },
            out,
        )

    @classmethod
    def load(cls, model_path: Path | str) -> "SpotlightQCMetaRanker":
        payload: dict[str, Any] = joblib.load(Path(model_path))
        inst = cls()
        inst.feature_cols = payload["feature_cols"]
        inst.model = payload["model"]
        inst.vision_feature_cols = payload.get(
            "vision_feature_cols",
            [c for c in inst.feature_cols if not c.startswith("tel_")],
        )
        inst.vision_model = payload.get("vision_model")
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
