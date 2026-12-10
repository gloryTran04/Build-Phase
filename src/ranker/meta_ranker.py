"""GBDT Meta-Ranker (LightGBM histogram architecture) and Baseline Rankers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.schemas import ErrorGroundTruth, FrameRecord
from src.signals.domain_adaptation import (
    DomainRelativeRiskCalibrator,
    compute_covariate_shift_weights,
)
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
    c for c in RANKER_FEATURE_COLS if not c.startswith("tel_")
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


class _QCInteractionFeatureAugmenter(BaseEstimator, TransformerMixin):
    """Appends normalized per-box defect ratios & multi-stream consensus features without altering input schema."""

    def __init__(self, col_names: list[str]) -> None:
        self.col_names = col_names

    def fit(self, X: np.ndarray, y: Any = None) -> "_QCInteractionFeatureAugmenter":
        self._idx = {name: i for i, name in enumerate(self.col_names)}
        return self

    def _get(self, X: np.ndarray, name: str, default: float = 0.0) -> np.ndarray:
        idx = self._idx.get(name)
        if idx is None:
            return np.full(X.shape[0], default, dtype=np.float64)
        return X[:, idx]

    def transform(self, X: np.ndarray) -> np.ndarray:
        n_box = np.maximum(1.0, self._get(X, "scene_box_count", 1.0))
        ov_cnt = np.maximum(1.0, self._get(X, "cccl_overlooked_cnt", 1.0))

        mdl_miss = self._get(X, "mdl_missing_count")
        cccl_ov_cnt = self._get(X, "cccl_overlooked_cnt")
        cccl_ov_sum = self._get(X, "cccl_overlooked_sum")
        mdl_cls_cnt = self._get(X, "mdl_class_conflict_count")
        mdl_bnd_min = self._get(X, "mdl_boundary_min_iou", 1.0)
        cccl_bnd_min = self._get(X, "cccl_boundary_min_iou", 1.0)
        geom_tot = self._get(X, "geom_total_rule_violations")
        suspect_tot = self._get(X, "total_suspect_regions")
        raw_sum = np.maximum(0.0, self._get(X, "raw_issue_sum"))
        rushed_deficit = np.maximum(0.0, 0.55 - self._get(X, "tel_speed_ratio", 1.0))

        dominant_peak = np.maximum.reduce(
            [
                self._get(X, "cccl_overlooked_max"),
                self._get(X, "cccl_swap_max"),
                1.30 * self._get(X, "cccl_contain_gap_max"),
                self._get(X, "cccl_ghost_max"),
                1.25 * self._get(X, "geom_max_unflagged_occ_ratio"),
                1.35 * self._get(X, "geom_max_dup_iou"),
            ]
        )
        stream_votes = (
            ((cccl_ov_cnt + mdl_cls_cnt + self._get(X, "mdl_boundary_bad_count")) > 0).astype(np.float64)
            + (geom_tot > 0).astype(np.float64)
            + (self._get(X, "tel_is_rushed") > 0.5).astype(np.float64)
        )

        extra = np.column_stack(
            [
                mdl_miss / n_box,
                cccl_ov_cnt / n_box,
                cccl_ov_sum / ov_cnt,
                mdl_cls_cnt / n_box,
                1.0 - mdl_bnd_min,
                1.0 - cccl_bnd_min,
                geom_tot / n_box,
                suspect_tot / n_box,
                raw_sum / n_box,
                np.log1p(raw_sum),
                dominant_peak,
                stream_votes,
                rushed_deficit,
            ]
        )
        return np.hstack([X, extra])


class _SignedLogLogisticClassifier(ClassifierMixin, BaseEstimator):
    """Smooth L2-regularized logistic classifier on signed-log1p standardized features."""

    _estimator_type = "classifier"

    def __init__(self, C: float = 0.30, random_state: int = 42) -> None:
        self.C = C
        self.random_state = random_state

    @staticmethod
    def _squash(X: np.ndarray) -> np.ndarray:
        return np.sign(X) * np.log1p(np.abs(X))

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "_SignedLogLogisticClassifier":
        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(self._squash(X))
        self._clf = LogisticRegression(C=self.C, max_iter=1000, random_state=self.random_state)
        self._clf.fit(Xs, y, sample_weight=sample_weight)
        self.classes_ = self._clf.classes_
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scaler.transform(self._squash(X))
        return self._clf.predict(Xs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scaler.transform(self._squash(X))
        return self._clf.predict_proba(Xs)


class SpotlightQCMetaRanker:
    """Dual-Mode Multi-Depth GBDT Meta-Ranker (full telemetry + pure-vision CVAT mode)."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_cols = list(RANKER_FEATURE_COLS)
        self.vision_feature_cols = list(VISION_FEATURE_COLS)
        self.backend = "multi_depth_hist_gbdt"
        self.model = self._build_estimator(self.feature_cols)
        self.vision_model = self._build_estimator(self.vision_feature_cols)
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

    def _build_estimator(self, col_names: list[str] | None = None) -> Any:
        cols = col_names if col_names is not None else self.feature_cols
        self.backend = "hybrid_gbdt_logreg"
        gbdt_shallow = HistGradientBoostingClassifier(
            max_iter=140,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=22,
            l2_regularization=3.5,
            random_state=self.random_state,
        )
        gbdt_medium = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.038,
            max_depth=4,
            min_samples_leaf=24,
            l2_regularization=4.0,
            random_state=self.random_state + 11,
        )
        smooth_linear = _SignedLogLogisticClassifier(C=0.30, random_state=self.random_state)
        ensemble = VotingClassifier(
            estimators=[
                ("gbdt_d3", gbdt_shallow),
                ("gbdt_d4", gbdt_medium),
                ("smooth_lr", smooth_linear),
            ],
            voting="soft",
            weights=[0.35, 0.30, 0.35],
        )
        return Pipeline(
            [
                ("augment", _QCInteractionFeatureAugmenter(list(cols))),
                ("domain_cal", DomainRelativeRiskCalibrator(list(cols))),
                ("ensemble", ensemble),
            ]
        )

    def _make_targets_and_weights(
        self,
        ground_truths: list[ErrorGroundTruth],
    ) -> tuple[np.ndarray, np.ndarray]:
        y = np.array([1 if gt.has_error else 0 for gt in ground_truths], dtype=np.int32)
        weights = np.array(
            [
                1.35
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
        y, sample_weight = self._make_targets_and_weights(ground_truths)
        X_full = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
        self.model = self._build_estimator(self.feature_cols)
        self.model.fit(X_full, y, ensemble__sample_weight=sample_weight)

        X_vis = feature_df[self.vision_feature_cols].to_numpy(dtype=np.float64)
        self.vision_model = self._build_estimator(self.vision_feature_cols)
        self.vision_model.fit(X_vis, y, ensemble__sample_weight=sample_weight)

        self.is_fitted = True
        return self

    def fit_domain_adapted(
        self,
        source_df: pd.DataFrame,
        source_ground_truths: list[ErrorGroundTruth],
        target_df: pd.DataFrame,
    ) -> "SpotlightQCMetaRanker":
        """Train Meta-Ranker with Covariate-Shift Importance Weighting toward an unlabeled Target domain."""
        y, base_weight = self._make_targets_and_weights(source_ground_truths)
        da_weights = compute_covariate_shift_weights(
            source_df, target_df, random_state=self.random_state
        )
        combined_weight = base_weight * da_weights

        X_full = source_df[self.feature_cols].to_numpy(dtype=np.float64)
        self.model = self._build_estimator(self.feature_cols)
        self.model.fit(X_full, y, ensemble__sample_weight=combined_weight)

        X_vis = source_df[self.vision_feature_cols].to_numpy(dtype=np.float64)
        self.vision_model = self._build_estimator(self.vision_feature_cols)
        self.vision_model.fit(X_vis, y, ensemble__sample_weight=combined_weight)

        self.is_fitted = True
        return self

    def predict_scores_with_uncertainty(
        self,
        feature_df: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (calibrated_risk_probs, epistemic_uncertainty) in [0, 1] across ensemble members."""
        probs = self.predict_scores(feature_df)
        p_clip = np.clip(probs, 1e-4, 1.0 - 1e-4)
        entropy = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip)) / np.log(2.0)

        if not self.is_fitted:
            return probs, np.clip(entropy, 0.02, 0.98)

        use_tel = self._has_telemetry_signal(feature_df) or (getattr(self, "vision_model", None) is None)
        active_cols = self.feature_cols if use_tel else self.vision_feature_cols
        active_pipe = self.model if use_tel else self.vision_model

        try:
            X = feature_df[active_cols].to_numpy(dtype=np.float64)
            Xt = X
            for step_name, step_tr in active_pipe.steps[:-1]:
                Xt = step_tr.transform(Xt)
            voting_est = active_pipe.steps[-1][1]
            member_probs = np.vstack([est.predict_proba(Xt)[:, 1] for est in voting_est.estimators_])
            epistemic_std = np.std(member_probs, axis=0)
            uncertainty = np.clip(0.58 * (epistemic_std / 0.22) + 0.42 * entropy, 0.01, 0.99)
        except Exception:
            uncertainty = np.clip(entropy, 0.02, 0.98)

        return probs, uncertainty

    def predict_scores(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Predict final calibrated risk probabilities in [0, 1], auto-routing pure-vision CVAT batches."""
        prior = score_analytical_prior(feature_df)
        if not self.is_fitted:
            return prior
        use_tel = self._has_telemetry_signal(feature_df) or (getattr(self, "vision_model", None) is None)
        if use_tel:
            X = feature_df[self.feature_cols].to_numpy(dtype=np.float64)
            gbdt_prob = self.model.predict_proba(X)[:, 1]
            return np.clip(0.95 * gbdt_prob + 0.05 * prior, 0.005, 0.998)
        X_vis = feature_df[self.vision_feature_cols].to_numpy(dtype=np.float64)
        vision_prob = self.vision_model.predict_proba(X_vis)[:, 1]
        return np.clip(0.95 * vision_prob + 0.05 * prior, 0.005, 0.998)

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
            fold_model = self._build_estimator(active_cols)
            fold_model.fit(X[train_idx], y[train_idx], ensemble__sample_weight=sample_weight[train_idx])
            oof_gbdt[val_idx] = fold_model.predict_proba(X[val_idx])[:, 1]

        # Fit both full-feature and pure-vision models on full dataset for downstream inference
        self.fit(feature_df, ground_truths)
        return np.clip(0.95 * oof_gbdt + 0.05 * prior, 0.005, 0.998)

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
