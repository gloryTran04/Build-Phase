"""Workspace manager: registers datasets, switches the active one, applies guidelines and ingests uploads."""

from __future__ import annotations

import copy
import hashlib
import logging
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    PROJECT_ROOT,
    load_config,
    team_predictions_parquet,
)
from src.ranker.meta_ranker import SpotlightQCMetaRanker
from src.schemas import (
    FrameRecord,
    ModelPrediction,
)
from src.signals.cccl_confident_learning import consolidate_predictions
from src.workspace import loaders, uploads
from src.workspace.bundle import DatasetBundle
from src.workspace.catalog import DEFAULT_DATASET_ID, builtin_dataset_specs, has_local_images
from src.workspace.loaders import load_ground_truths, predictions_from_parquet_group

logger = logging.getLogger(__name__)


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
            except Exception as exc:
                logger.warning("Ignoring unreadable ranker model %s (%s); using a fresh ranker", model_path, exc)
        return SpotlightQCMetaRanker()

    def _register_builtin_datasets(self) -> None:
        self.dataset_specs.update(builtin_dataset_specs())
        if DEFAULT_DATASET_ID in self.dataset_specs:
            self.switch_dataset(DEFAULT_DATASET_ID)
        elif self.dataset_specs:
            # Prefer a dataset whose images are on disk (LFS images may not have been pulled).
            with_images = [did for did, spec in self.dataset_specs.items() if has_local_images(spec["images_dir"])]
            self.switch_dataset((with_images or list(self.dataset_specs))[0])

    # ---- Annotation guideline profiles ----
    def guideline_state(self) -> dict[str, Any]:
        from src.guideline import (
            builtin_guideline_presets,
            guideline_from_config,
            unmapped_fields,
        )

        active = guideline_from_config(self.config)
        return {
            "active": active.to_dict(),
            "is_default": not bool(self.config.get("guideline_profile")),
            "unmapped_fields": unmapped_fields(active),
            "presets": {k: v.to_dict() for k, v in builtin_guideline_presets().items()},
        }

    def apply_guideline(self, profile_dict: dict[str, Any] | None) -> DatasetBundle:
        """Apply a guideline profile (None = back to config.yaml) and rescore the active dataset."""
        from src.guideline import GuidelineProfile, apply_guideline_to_config

        with self._lock:
            pristine = load_config()
            if profile_dict is None:
                new_cfg = pristine
            else:
                new_cfg = apply_guideline_to_config(pristine, GuidelineProfile.from_dict(profile_dict))
            if "inference" in self.config:
                new_cfg["inference"] = copy.deepcopy(self.config["inference"])
            self.config = new_cfg

            old = self.active()
            old.persist_overlay()
            frames = copy.deepcopy(old.frames)
            for f in frames:
                f.annotations = copy.deepcopy(old.original_annotations_by_id.get(f.image_id, f.annotations))
            bundle_cfg = copy.deepcopy(new_cfg)
            bundle_cfg["cvat"] = copy.deepcopy(old.config.get("cvat", new_cfg.get("cvat", {})))
            new_bundle = DatasetBundle(
                dataset_id=old.dataset_id,
                label=old.label,
                description=old.description,
                frames=frames,
                config=bundle_cfg,
                ranker=old.ranker,
                ground_truths=old.ground_truths,
                prelabel_by_id=old.prelabel_by_id,
                overlay_path=old.overlay_path,
            )
            new_bundle.live_stats = old.live_stats
            # Other built-in datasets are rebuilt lazily with the new guideline on next switch
            for did in list(self.datasets):
                if did != old.dataset_id and did in self.dataset_specs:
                    del self.datasets[did]
            self.datasets[old.dataset_id] = new_bundle
            return new_bundle

    def _build_bundle_from_spec(self, dataset_id: str, spec: dict[str, Any]) -> DatasetBundle:
        frames = loaders.parse_frames_with_snapshot(spec["json_path"], spec["images_dir"], spec["parquet_path"])
        gts = load_ground_truths(spec["gt_path"]) if spec.get("gt_path") else None

        # Ensure ranker is fitted if ground truth exists or fit once from eval benchmark
        if (
            not self.ranker.is_fitted
            and "eval_2k_benchmark" in self.dataset_specs
            and dataset_id != "eval_2k_benchmark"
        ):
            ev_spec = self.dataset_specs["eval_2k_benchmark"]
            if ev_spec.get("gt_path"):
                ev_frames = loaders.parse_frames_with_snapshot(
                    ev_spec["json_path"], ev_spec["images_dir"], ev_spec["parquet_path"]
                )
                ev_gts = load_ground_truths(ev_spec["gt_path"])
                from src.signals.extractor import extract_batch_signals

                ev_df, _ = extract_batch_signals(ev_frames, self.config)
                self.ranker.fit(ev_df, ev_gts)
                self.ranker.save(PROJECT_ROOT / "outputs" / "ranker_model.joblib")

        # Build Pre-label reference snapshot for Pre-label vs Submitted Diff (#11 & #12)
        prelabel_by_id: dict[str, list[ModelPrediction]] = {}
        clean_ref = spec.get("clean_ref_json")
        if clean_ref and Path(clean_ref).exists() and Path(clean_ref) != Path(spec["json_path"]):
            clean_frames = loaders.parse_frames_with_snapshot(clean_ref)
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
                c_preds = consolidate_predictions(f.predictions) if f.predictions else []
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
                self.datasets[dataset_id] = self._build_bundle_from_spec(dataset_id, self.dataset_specs[dataset_id])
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
                    "total_frames": len(loaded.frames) if loaded else int(spec.get("frame_count", 0)),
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

    def ingest_uploaded_batch(
        self,
        filename: str,
        raw_bytes: bytes,
        progress_cb: Any = None,
    ) -> DatasetBundle:
        """Parse a CVAT 1.1 XML / BDD100K JSON / ZIP upload, run the live detector on new
        images that have no cached predictions, then register it as a scored dataset."""
        with self._lock:
            known = [f for b in self.datasets.values() for f in b.frames]
            did, frames = uploads.parse_upload_frames(filename, raw_bytes, known)
        live_stats = uploads.live_detect_frames(frames, self.config, progress_cb)
        if progress_cb:
            progress_cb("scoring", live_stats.get("detected", 0), live_stats.get("needed", 0))
        return self._register_upload_bundle(did, filename, frames, live_stats)

    def _register_upload_bundle(
        self, did: str, filename: str, frames: list[FrameRecord], live_stats: dict[str, Any]
    ) -> DatasetBundle:
        with self._lock:
            desc = f"User-uploaded real batch ({filename})."
            if live_stats.get("detected"):
                desc += (
                    f" Live detector {live_stats.get('model')} scored {live_stats['detected']} new images"
                    f" ({live_stats.get('sec_per_image')} s/img)."
                )
            if live_stats.get("no_image"):
                desc += f" {live_stats['no_image']} frames had no image file (geometry/telemetry checks only)."
            bundle = DatasetBundle(
                dataset_id=did,
                label=f"Uploaded: {filename} ({len(frames)} frames)",
                description=desc,
                frames=frames,
                config=self.config,
                ranker=self.ranker,
            )
            bundle.live_stats = dict(live_stats)
            self.datasets[did] = bundle
            self.active_dataset_id = did
            return bundle

    # ---- Background upload jobs (live detection can take minutes on CPU) ----
    def start_upload_job(self, filename: str, raw_bytes: bytes) -> dict[str, Any]:
        job_id = hashlib.sha1(f"{filename}{time.time()}".encode()).hexdigest()[:12]
        job: dict[str, Any] = {
            "job_id": job_id,
            "filename": filename,
            "status": "parsing",
            "done": 0,
            "total": 0,
            "error": None,
            "dataset_id": None,
            "label": None,
            "total_frames": 0,
            "live_stats": None,
            "started_at": time.time(),
        }
        with self._lock:
            if not hasattr(self, "upload_jobs"):
                self.upload_jobs = {}
            self.upload_jobs[job_id] = job

        def _progress(stage: str, done: int, total: int) -> None:
            job["status"], job["done"], job["total"] = stage, int(done), int(total)

        def _run() -> None:
            try:
                bundle = self.ingest_uploaded_batch(filename, raw_bytes, progress_cb=_progress)
                job.update(
                    status="done",
                    dataset_id=bundle.dataset_id,
                    label=bundle.label,
                    total_frames=len(bundle.frames),
                    live_stats=bundle.live_stats,
                )
            except Exception as exc:  # surfaced to the UI via job polling
                job.update(status="error", error=str(exc))

        if sys.platform == "emscripten":
            _run()  # Pyodide (browser build) has no OS threads: score inline, the UI polls a finished job
        else:
            threading.Thread(target=_run, name=f"upload-{job_id}", daemon=True).start()
        return dict(job)

    def get_upload_job(self, job_id: str) -> dict[str, Any] | None:
        job = getattr(self, "upload_jobs", {}).get(job_id)
        if job is None:
            return None
        out = dict(job)
        out["elapsed_sec"] = round(time.time() - job["started_at"], 1)
        return out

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
                team_predictions_parquet(),
                PROJECT_ROOT / "data" / "bang_single_yolo26m_predictions.parquet",
            ]:
                if pq_path.exists():
                    needed = {f.image_id for f in frames if not f.predictions}
                    if needed:
                        df_pq = pd.read_parquet(pq_path)
                        sub_pq = df_pq[df_pq["image_id"].isin(needed)]
                        for iid, grp in sub_pq.groupby("image_id", sort=False):
                            plist = predictions_from_parquet_group(grp)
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
