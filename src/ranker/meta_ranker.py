"""4-Model Ensemble Meta-Ranker (LGBM + HistGBDT + ExtraTrees + LogReg) and Baseline Rankers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import VULNERABLE_ROAD_USERS
from src.guideline.profile import DEFAULT_ENABLED_CHECKS, DEFAULT_SCORING_WEIGHTS, GuidelineProfile
from src.schemas import ErrorGroundTruth, FrameRecord, SuspectRegion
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
    "vis_n_preds",
    "vis_pred_ann_diff",
    "vis_pred_ann_ratio",
    "vis_unm_pred_cnt",
    "vis_unm_pred_ratio",
    "vis_unm_pred_votes2_cnt",
    "vis_unm_pred_top1",
    "vis_unm_pred_top3_sum",
    "vis_unm_ann_cnt",
    "vis_unm_ann_ratio",
    "vis_unm_ann_max_area",
    "vis_unm_ann_sky_max_area",
    "vis_matched_iou_mean",
    "vis_matched_iou_p10",
    "vis_matched_iou_min",
    "vis_contain_gap_top2_sum",
    "vis_disagree_cnt",
    "vis_disagree_max",
    "vis_disagree_sum",
    "vis_max_dup_iou",
    "vis_max_dup_ioa",
    "vis_occ_unflagged_top2_sum",
    "vis_occ_unflagged_cnt25",
    "vis_suspect_per_box",
    "vis_risk_per_box",
    "vis_swap_full_max",
    "vis_swap_dual_max",
    "vis_swap_cnt",
    "vis_bnd_min_full_iou",
    "vis_bnd_area_gap_max",
    "vis_bnd_sub072_cnt",
    "vis_bnd_w_gap_sum",
    "vis_ghost_upper_cnt",
    "vis_ghost_clear_max_area",
    "vis_unm_dual_max",
    "vis_unm_dual_sum",
    "vis_det_2to1_dups",
    "vis_bnd_sym3_max",
    "vis_bnd_sym4_max",
    "vis_bnd_sym3_w_max",
    "vis_bnd_sym4_w_max",
    "vis_bnd_sym3_cnt",
    "vis_bnd_clean_min_iou",
    "vis_bnd_clean_log_scale_max",
    "vis_bnd_edge2nd_w_max",
    "vis_bnd_cgap_sym_max",
    "vis_miss_geo_dual_max",
    "vis_miss_geo_dual_sum",
    "vis_miss_veh_dual_max",
    "vis_miss_area_w_max",
    "vis_swap_geo_margin_max",
    "vis_swap_iou_margin_max",
    "vis_swap_nonveh_max",
    "vis_swap_clean_cnt",
    "sam_trunc_max_span",
    "sam_trunc_min_dist",
    "sam_occ_max_fg_ratio",
    "sam_occ_max_core_ratio",
    "guideline_weighted_risk",
]

VISION_FEATURE_COLS: list[str] = [
    c for c in RANKER_FEATURE_COLS if not c.startswith("tel_")
]


def _col_arr(df: pd.DataFrame, col: str) -> np.ndarray:
    if col in df.columns:
        return df[col].to_numpy(dtype=np.float64)
    return np.zeros(len(df), dtype=np.float64)


def _extract_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    arr = np.column_stack([_col_arr(df, c) for c in cols]) if cols else np.zeros((len(df), 0), dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def compute_guideline_compliance_score(
    feature_df: pd.DataFrame,
    reasons_map: dict[str, list[SuspectRegion]] | None,
    profile: GuidelineProfile,
) -> np.ndarray:
    """Compute dynamic risk score in [0, 1] honoring enabled_checks and scoring_weights."""
    n = len(feature_df)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    w = profile.scoring_weights
    en = profile.enabled_checks
    w_comp = float(w.get("completeness", 1.35)) if en.get("MISSING_OBJECT", True) else 0.0
    w_tax = float(w.get("taxonomy", 1.15)) if (
        en.get("CLASS_CONFUSION", True) or en.get("OUT_OF_SCOPE_CLASS", True)
    ) else 0.0
    w_geom = float(w.get("geometry", 1.10)) if (
        en.get("BOUNDARY_MISMATCH", True)
        or en.get("DUPLICATE_BOX", True)
        or en.get("PERSPECTIVE_OUTLIER", True)
    ) else 0.0
    w_attr = float(w.get("attributes", 1.00)) if (
        en.get("OCCLUSION_CONFLICT", True) or en.get("TRUNCATION_CONFLICT", True)
    ) else 0.0
    vru_mult = float(w.get("safety_vru_mult", 1.50))
    low_vis_boost = float(w.get("low_vis_boost", 1.15)) if profile.flag_low_visibility_context else 1.0

    # 1. Explicit SuspectRegion score strictly filtered by profile.enabled_checks
    rule_risk = np.zeros(n, dtype=np.float64)
    if reasons_map is not None and "image_id" in feature_df.columns:
        group_map = {
            "MISSING_OBJECT": "completeness",
            "CLASS_CONFUSION": "taxonomy",
            "OUT_OF_SCOPE_CLASS": "taxonomy",
            "BOUNDARY_MISMATCH": "geometry",
            "DUPLICATE_BOX": "geometry",
            "PERSPECTIVE_OUTLIER": "geometry",
            "OCCLUSION_CONFLICT": "attributes",
            "TRUNCATION_CONFLICT": "attributes",
            "GHOST_BOX": "geometry",
        }
        is_night = _col_arr(feature_df, "scene_is_night") > 0.5
        is_adv = _col_arr(feature_df, "scene_is_adverse_weather") > 0.5
        fids = feature_df["image_id"].astype(str).tolist()
        for i, fid in enumerate(fids):
            tot = 0.0
            for rs in reasons_map.get(fid, []):
                if not en.get(rs.issue_type, True):
                    continue
                grp = group_map.get(rs.issue_type, "geometry")
                gw = float(w.get(grp, 1.0))
                sw = vru_mult if rs.target_class in VULNERABLE_ROAD_USERS else 1.0
                tot += float(rs.risk_contribution) * gw * (0.7 + 0.3 * sw)
            if is_night[i] or is_adv[i]:
                tot *= low_vis_boost
            rule_risk[i] = tot
    else:
        rule_risk = _col_arr(feature_df, "guideline_weighted_risk")

    # 2. Continuous sub-threshold signals gated by enabled_checks & group weights
    cont_comp = w_comp * (
        18.0 * _col_arr(feature_df, "vis_miss_geo_dual_max")
        + 14.0 * _col_arr(feature_df, "cccl_overlooked_safety_max")
    )
    cont_tax = w_tax * (
        20.0 * _col_arr(feature_df, "vis_swap_geo_margin_max")
        + 16.0 * _col_arr(feature_df, "cccl_swap_max")
    )
    cont_geom = w_geom * (
        22.0 * _col_arr(feature_df, "vis_bnd_sym4_w_max")
        + 14.0 * _col_arr(feature_df, "cccl_contain_gap_max")
        + 10.0 * _col_arr(feature_df, "vis_max_dup_iou")
    )
    cont_attr = w_attr * (
        16.0 * _col_arr(feature_df, "sam_occ_max_fg_ratio")
        + 14.0 * _col_arr(feature_df, "sam_trunc_max_span")
        + 10.0 * _col_arr(feature_df, "cccl_unflagged_occ_cont")
    )
    raw = rule_risk + 0.55 * (cont_comp + cont_tax + cont_geom + cont_attr)
    probs = 1.0 / (1.0 + np.exp(-(raw - 16.0) / 11.5))
    return np.clip(probs, 0.005, 0.995)


def score_analytical_prior(feature_df: pd.DataFrame) -> np.ndarray:
    """Zero-shot calibrated analytical risk score in [0, 1] used as prior & tie-breaker."""
    cccl_signal = (
        28.0 * _col_arr(feature_df, "cccl_overlooked_safety_max")
        + 24.0 * _col_arr(feature_df, "cccl_swap_max")
        + 22.0 * _col_arr(feature_df, "cccl_contain_gap_max")
        + 14.0 * _col_arr(feature_df, "cccl_unflagged_occ_cont")
        + 18.0 * _col_arr(feature_df, "vis_bnd_sym4_w_max")
    )
    raw = (
        _col_arr(feature_df, "hazard_amplified_risk")
        + 0.45 * cccl_signal
        + 14.0 * _col_arr(feature_df, "tel_is_rushed")
        + 3.5 * _col_arr(feature_df, "scene_hazard_index")
    )
    probs = 1.0 / (1.0 + np.exp(-(raw - 16.0) / 10.5))
    return np.clip(probs, 0.01, 0.995)


class SpotlightEnsembleClassifier(BaseEstimator, ClassifierMixin):
    """4-Model Soft-Voting Ensemble: 0.42 LGBM + 0.28 HistGBDT + 0.20 ExtraTrees + 0.10 LogReg."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.lgbm_model: Any = None
        self.hgb_model: Any = None
        self.et_model: Any = None
        self.lr_model: Any = None
        self.weights_: tuple[float, float, float, float] = (0.42, 0.28, 0.20, 0.10)
        self.classes_ = np.array([0, 1], dtype=np.int32)
        self.backend_ = "ensemble_4model"

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "SpotlightEnsembleClassifier":
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_arr = np.asarray(y, dtype=np.int32)
        n = len(y_arr)
        min_leaf_tree = min(18, max(2, n // 12))
        min_leaf_et = min(6, max(1, n // 25))

        has_lgbm = False
        try:
            from lightgbm import LGBMClassifier

            self.lgbm_model = LGBMClassifier(
                n_estimators=220,
                learning_rate=0.035,
                max_depth=4,
                num_leaves=15,
                min_child_samples=min_leaf_tree,
                reg_alpha=0.6,
                reg_lambda=2.5,
                subsample=0.82,
                colsample_bytree=0.72,
                random_state=self.random_state,
                verbose=-1,
                n_jobs=1,
            )
            self.lgbm_model.fit(X_arr, y_arr, sample_weight=sample_weight)
            has_lgbm = True
        except Exception:
            self.lgbm_model = None

        self.hgb_model = HistGradientBoostingClassifier(
            max_iter=180,
            learning_rate=0.04,
            max_depth=4,
            min_samples_leaf=min_leaf_tree,
            l2_regularization=2.5,
            random_state=self.random_state,
        )
        self.hgb_model.fit(X_arr, y_arr, sample_weight=sample_weight)

        self.et_model = ExtraTreesClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=min_leaf_et,
            max_features="sqrt",
            random_state=self.random_state,
            n_jobs=1,
        )
        self.et_model.fit(X_arr, y_arr, sample_weight=sample_weight)

        self.lr_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.4, max_iter=1000, random_state=self.random_state),
        )
        if sample_weight is not None:
            self.lr_model.fit(X_arr, y_arr, logisticregression__sample_weight=sample_weight)
        else:
            self.lr_model.fit(X_arr, y_arr)

        if has_lgbm:
            self.weights_ = (0.42, 0.28, 0.20, 0.10)
            self.backend_ = "ensemble_4model_lgbm"
        else:
            self.weights_ = (0.0, 0.55, 0.30, 0.15)
            self.backend_ = "ensemble_3model_sklearn"
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        w1, w2, w3, w4 = self.weights_
        p1 = np.zeros(len(X_arr), dtype=np.float64)
        if self.lgbm_model is not None and w1 > 0.0:
            p1 += w1 * self.lgbm_model.predict_proba(X_arr)[:, 1]
        p1 += w2 * self.hgb_model.predict_proba(X_arr)[:, 1]
        p1 += w3 * self.et_model.predict_proba(X_arr)[:, 1]
        p1 += w4 * self.lr_model.predict_proba(X_arr)[:, 1]
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int32)


class SpotlightQCMetaRanker:
    """Dual-Mode 4-Model Ensemble Meta-Ranker (full telemetry + pure-vision CVAT mode) with SHAP."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.feature_cols = list(RANKER_FEATURE_COLS)
        self.vision_feature_cols = list(VISION_FEATURE_COLS)
        self.backend = "ensemble_4model"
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

    def _build_estimator(self) -> SpotlightEnsembleClassifier:
        return SpotlightEnsembleClassifier(random_state=self.random_state)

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
        X_full = _extract_matrix(feature_df, self.feature_cols)
        self.model = self._build_estimator()
        self.model.fit(X_full, y, sample_weight=sample_weight)
        self.backend = self.model.backend_

        X_vis = _extract_matrix(feature_df, self.vision_feature_cols)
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
            X = _extract_matrix(feature_df, self.feature_cols)
            ens_prob = self.model.predict_proba(X)[:, 1]
            return np.clip(0.92 * ens_prob + 0.08 * prior, 0.005, 0.998)
        X_vis = _extract_matrix(feature_df, self.vision_feature_cols)
        vision_prob = self.vision_model.predict_proba(X_vis)[:, 1]
        return np.clip(0.94 * vision_prob + 0.06 * prior, 0.005, 0.998)

    def predict_scores_with_guideline(
        self,
        feature_df: pd.DataFrame,
        reasons_map: dict[str, list[SuspectRegion]] | None,
        profile: GuidelineProfile,
    ) -> np.ndarray:
        """Blend ML ranker probability with dynamic Guideline compliance score."""
        base_prob = self.predict_scores(feature_df)
        g_score = compute_guideline_compliance_score(feature_df, reasons_map, profile)

        n_disabled = sum(
            1
            for k, default_on in DEFAULT_ENABLED_CHECKS.items()
            if default_on and not bool(profile.enabled_checks.get(k, True))
        )
        weight_dev = sum(
            abs(float(profile.scoring_weights.get(k, v)) - v)
            for k, v in DEFAULT_SCORING_WEIGHTS.items()
            if k in {"completeness", "taxonomy", "geometry", "attributes"}
        )
        size_dev = 1.0 if abs(float(profile.min_box_px) - 24.0) >= 8.0 else 0.0
        g_alpha = min(0.85, 0.35 + 0.20 * n_disabled + 0.14 * weight_dev + 0.10 * size_dev)
        return np.clip((1.0 - g_alpha) * base_prob + g_alpha * g_score, 0.005, 0.998)

    def fit_predict_oof(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
        n_splits: int = 5,
    ) -> np.ndarray:
        """Compute leak-free Out-of-Fold risk probabilities via Stratified K-Fold CV."""
        use_tel = self._has_telemetry_signal(feature_df)
        active_cols = self.feature_cols if use_tel else self.vision_feature_cols
        X = _extract_matrix(feature_df, active_cols)
        y, sample_weight = self._make_targets_and_weights(ground_truths)
        prior = score_analytical_prior(feature_df)

        n_pos = int(y.sum())
        n_neg = int(len(y) - n_pos)
        effective_splits = min(n_splits, max(2, min(n_pos, n_neg)))
        if min(n_pos, n_neg) < 2:
            self.is_fitted = False
            return prior

        oof_ens = np.zeros(len(feature_df), dtype=np.float64)
        skf = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=self.random_state)

        for train_idx, val_idx in skf.split(X, y):
            fold_model = self._build_estimator()
            fold_model.fit(X[train_idx], y[train_idx], sample_weight=sample_weight[train_idx])
            oof_ens[val_idx] = fold_model.predict_proba(X[val_idx])[:, 1]

        self.fit(feature_df, ground_truths)
        blend = 0.92 if use_tel else 0.94
        return np.clip(blend * oof_ens + (1.0 - blend) * prior, 0.005, 0.998)

    def compute_feature_importances(
        self,
        feature_df: pd.DataFrame,
        ground_truths: list[ErrorGroundTruth],
    ) -> pd.DataFrame:
        """Compute SHAP global feature importance on LGBM core (with permutation fallback)."""
        if not self.is_fitted:
            self.fit(feature_df, ground_truths)
        use_tel = self._has_telemetry_signal(feature_df) or (getattr(self, "vision_model", None) is None)
        active_cols = self.feature_cols if use_tel else self.vision_feature_cols
        active_model = self.model if use_tel else self.vision_model
        X = _extract_matrix(feature_df, active_cols)
        y, _ = self._make_targets_and_weights(ground_truths)

        shap_vals_abs: np.ndarray | None = None
        lgbm_core = getattr(active_model, "lgbm_model", active_model)
        if lgbm_core is not None and len(X) >= 10:
            try:
                import shap

                explainer = shap.TreeExplainer(lgbm_core)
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
            active_model, X, y, n_repeats=4, random_state=self.random_state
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
        inst.backend = getattr(inst.model, "backend_", "lightgbm")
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
    return counts + rng.uniform(0.0, 0.01, size=len(counts))


def score_single_model_naive_baseline(frames: list[FrameRecord]) -> np.ndarray:
    """Baseline 3: Naive Single-Model comparison (uncalibrated full-frame YOLO conf >= 0.45)."""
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
