"""Unsupervised & Covariate-Shift Domain Adaptation for SpotlightQC Signals & Meta-Ranker."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import BDD100K_CLASSES
from src.schemas import FrameRecord, SceneAttributes
from src.signals.geometry_rules import compute_iou

OPERATIONAL_DOMAINS: tuple[str, ...] = (
    "daytime_clear",
    "dawn_dusk",
    "night_clear",
    "adverse_weather",
)

SCENE_DOMAIN_COLS: list[str] = [
    "scene_box_count",
    "scene_small_box_ratio",
    "scene_is_night",
    "scene_is_adverse_weather",
    "scene_brightness",
    "scene_glare_ratio",
    "scene_blur_score",
    "scene_hazard_index",
]


def assign_frame_domain(scene_attrs: SceneAttributes) -> str:
    """Assign a frame to one of the 4 canonical driving domains using metadata + optical fallback."""
    weather = str(scene_attrs.weather or "clear").lower().strip()
    tod = str(scene_attrs.timeofday or "daytime").lower().strip()

    if weather in {"rainy", "foggy", "snowy"}:
        return "adverse_weather"
    if tod == "night" or float(scene_attrs.brightness) < 68.0:
        return "night_clear"
    if tod == "dawn/dusk" or float(scene_attrs.brightness) < 102.0:
        return "dawn_dusk"
    return "daytime_clear"


def assign_domain_ids_from_array(
    X: np.ndarray,
    col_idx: dict[str, int],
) -> np.ndarray:
    """Infer integer domain bucket (0..3) directly from feature matrix X without requiring FrameRecords."""
    n = X.shape[0]
    dom = np.zeros(n, dtype=np.int32)
    adv_i = col_idx.get("scene_is_adverse_weather")
    nig_i = col_idx.get("scene_is_night")
    bri_i = col_idx.get("scene_brightness")

    is_adv = (X[:, adv_i] > 0.5) if adv_i is not None else np.zeros(n, dtype=bool)
    is_nig = (X[:, nig_i] > 0.5) if nig_i is not None else np.zeros(n, dtype=bool)
    bright = X[:, bri_i] if bri_i is not None else np.full(n, 140.0, dtype=np.float64)

    dom[bright < 102.0] = 1  # dawn_dusk
    dom[is_nig | (bright < 68.0)] = 2  # night_clear
    dom[is_adv] = 3  # adverse_weather
    return dom


def estimate_domain_cleanlab_thresholds(
    frames: list[FrameRecord],
    config: dict[str, Any],
    shrinkage_tau: float = 12.0,
) -> dict[str, dict[str, float]]:
    """Estimate Empirical-Bayes domain-stratified Cleanlab self-confidence thresholds t_{c, d}.

    Uses hierarchical shrinkage toward global class threshold t_c so rare (class, domain) pairs
    remain statistically stable:
        t_{c, d} = (n_{c, d} / (n_{c, d} + tau)) * mean_{c, d} + (tau / (n_{c, d} + tau)) * t_c_global
    """
    from src.signals.cccl_confident_learning import _consolidate_predictions

    base_cfg = config.get("signals", {}).get("base_class_thresholds", {})
    global_confs: dict[str, list[float]] = defaultdict(list)
    domain_confs: dict[str, dict[str, list[float]]] = {
        d: defaultdict(list) for d in OPERATIONAL_DOMAINS
    }

    for frame in frames:
        if not frame.annotations or not frame.predictions:
            continue
        dom = assign_frame_domain(frame.scene_attrs)
        preds = _consolidate_predictions(frame.predictions)
        for ann in frame.annotations:
            best_conf = 0.0
            for p in preds:
                if p.category == ann.category and compute_iou(ann.bbox, p.bbox) >= 0.55:
                    if p.confidence > best_conf:
                        best_conf = p.confidence
            if best_conf > 0.0:
                global_confs[ann.category].append(best_conf)
                domain_confs[dom][ann.category].append(best_conf)

    all_cats = set(BDD100K_CLASSES) | set(global_confs.keys()) | set(base_cfg.keys())
    global_tc: dict[str, float] = {}
    for cat in all_cats:
        vals = global_confs.get(cat, [])
        if len(vals) >= 5:
            t_val = float(np.mean(vals))
        else:
            t_val = 0.85 * float(base_cfg.get(cat, 0.58))
        global_tc[cat] = float(np.clip(t_val, 0.42, 0.78))

    stratified: dict[str, dict[str, float]] = {"__global__": global_tc}
    tau = max(1.0, float(shrinkage_tau))
    for dom in OPERATIONAL_DOMAINS:
        dom_map: dict[str, float] = {}
        for cat in all_cats:
            d_vals = domain_confs[dom].get(cat, [])
            n_d = float(len(d_vals))
            if n_d >= 3:
                w = n_d / (n_d + tau)
                shrunk = w * float(np.mean(d_vals)) + (1.0 - w) * global_tc[cat]
            else:
                shrunk = global_tc[cat]
            dom_map[cat] = float(np.clip(shrunk, 0.40, 0.82))
        stratified[dom] = dom_map
    return stratified


def resolve_cleanlab_threshold(
    class_thresholds: dict[str, Any] | None,
    frame: FrameRecord,
    category: str,
    default: float = 0.58,
) -> float:
    """Resolve t_{c, d} seamlessly from either domain-stratified or legacy flat threshold dicts."""
    if not class_thresholds:
        return default
    # Legacy flat dict[str, float] support
    first_val = next(iter(class_thresholds.values()))
    if isinstance(first_val, (int, float, np.floating)):
        return float(class_thresholds.get(category, default))

    dom = assign_frame_domain(frame.scene_attrs)
    dom_dict = class_thresholds.get(dom) or class_thresholds.get("__global__") or {}
    if category in dom_dict:
        return float(dom_dict[category])
    glob_dict = class_thresholds.get("__global__") or {}
    return float(glob_dict.get(category, default))


def compute_covariate_shift_weights(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    clip_bounds: tuple[float, float] = (0.45, 2.80),
    random_state: int = 42,
) -> np.ndarray:
    """Estimate density-ratio importance weights w_DA(x) = P(target | x_scene) / P(source | x_scene).

    Enables Unsupervised Covariate-Shift Domain Adaptation when training the Meta-Ranker on a
    Source domain (e.g. Daytime/Clear) and deploying on a Target domain (e.g. Night/Rain or new CVAT batch).
    """
    n_src = len(source_df)
    n_tgt = len(target_df)
    if n_src < 6 or n_tgt < 6:
        return np.ones(n_src, dtype=np.float64)

    avail_cols = [c for c in SCENE_DOMAIN_COLS if c in source_df.columns and c in target_df.columns]
    if not avail_cols:
        return np.ones(n_src, dtype=np.float64)

    X_src = source_df[avail_cols].to_numpy(dtype=np.float64)
    X_tgt = target_df[avail_cols].to_numpy(dtype=np.float64)
    X_comb = np.vstack([X_src, X_tgt])
    y_dom = np.concatenate([np.zeros(n_src, dtype=np.int32), np.ones(n_tgt, dtype=np.int32)])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_comb)

    disc = LogisticRegression(C=0.25, max_iter=500, random_state=random_state)
    disc.fit(X_scaled, y_dom)

    p_tgt = np.clip(disc.predict_proba(X_scaled[:n_src])[:, 1], 0.04, 0.96)
    prior_correction = float(n_src) / max(float(n_tgt), 1.0)
    raw_ratio = (p_tgt / (1.0 - p_tgt)) * prior_correction

    # Normalize to unit mean before clipping so total effective learning rate stays invariant
    norm_ratio = raw_ratio / max(float(np.mean(raw_ratio)), 1e-6)
    clipped = np.clip(norm_ratio, float(clip_bounds[0]), float(clip_bounds[1]))
    return clipped / max(float(np.mean(clipped)), 1e-6)


class DomainRelativeRiskCalibrator(BaseEstimator, TransformerMixin):
    """Appends unsupervised within-domain robust Z-normalized risk scores for Domain Invariance.

    By normalizing raw detector disagreement signals against each operational domain's own
    median and MAD (computed at test time on batches >= 12 frames, falling back to source stats
    on single-frame inference), Night/Rain batches align directly with Daytime decision boundaries.
    """

    TARGET_SIGNALS: tuple[str, ...] = (
        "raw_issue_sum",
        "cccl_overlooked_sum",
        "cccl_swap_sum",
        "mdl_missing_risk_sum",
    )

    def __init__(self, col_names: list[str], min_group_frames: int = 10) -> None:
        self.col_names = col_names
        self.min_group_frames = min_group_frames

    @staticmethod
    def _med_sigma(arr: np.ndarray) -> tuple[float, float]:
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        sigma = max(1.4826 * mad, 0.7413 * iqr, 0.15)
        return med, sigma

    def fit(self, X: np.ndarray, y: Any = None) -> "DomainRelativeRiskCalibrator":
        self._idx = {name: i for i, name in enumerate(self.col_names)}
        doms = assign_domain_ids_from_array(X, self._idx)
        self._global_stats: dict[str, tuple[float, float]] = {}
        self._domain_stats: dict[tuple[int, str], tuple[float, float]] = {}

        for sig in self.TARGET_SIGNALS:
            j = self._idx.get(sig)
            vals = np.log1p(np.maximum(0.0, X[:, j])) if j is not None else np.zeros(len(X))
            g_med, g_sig = self._med_sigma(vals)
            self._global_stats[sig] = (g_med, g_sig)
            for d_id in range(4):
                mask = doms == d_id
                if int(mask.sum()) >= self.min_group_frames:
                    self._domain_stats[(d_id, sig)] = self._med_sigma(vals[mask])
                else:
                    self._domain_stats[(d_id, sig)] = (g_med, g_sig)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        doms = assign_domain_ids_from_array(X, self._idx)
        z_cols: list[np.ndarray] = []

        for sig in self.TARGET_SIGNALS:
            j = self._idx.get(sig)
            vals = np.log1p(np.maximum(0.0, X[:, j])) if j is not None else np.zeros(n)
            z_out = np.zeros(n, dtype=np.float64)

            # Unsupervised Test-Time Batch Alignment when batch is large enough
            batch_med, batch_sig = (
                self._med_sigma(vals) if n >= self.min_group_frames * 2 else self._global_stats[sig]
            )
            for d_id in range(4):
                mask = doms == d_id
                cnt = int(mask.sum())
                if cnt == 0:
                    continue
                if cnt >= self.min_group_frames:
                    med, sig_scale = self._med_sigma(vals[mask])
                elif n >= self.min_group_frames * 2:
                    med, sig_scale = batch_med, batch_sig
                else:
                    med, sig_scale = self._domain_stats.get((d_id, sig), self._global_stats[sig])
                z_out[mask] = np.clip((vals[mask] - med) / sig_scale, -2.5, 6.0)
            z_cols.append(z_out)

        return np.hstack([X, np.column_stack(z_cols)])
