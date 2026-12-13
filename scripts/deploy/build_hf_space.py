"""Assemble a self-contained Hugging Face Docker Space for the SpotlightQC web app.

Usage:
    (cd web && npm run build)          # build the React bundle first
    .venv/bin/python scripts/build_hf_space.py [--out deploy/hf_space] [--model-size 768]

The output folder holds everything the Space needs (code, built web UI, demo data,
ranker, signal caches, ONNX detector, Dockerfile, README with Space metadata).
Upload it with:  hf upload <user>/<space> deploy/hf_space . --repo-type space
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]

DATA_FILES = [
    "data/annotations_team_6class_2k.json",
    "data/annotations_noisy_eval.json",
    "data/annotations_clean.json",
    "data/ground_truth_errors.json",
    "data/model_predictions.parquet",
    "data/vinh_da_ensemble_predictions.parquet",
    "data/vinh_crossfit_predictions.parquet",
    "data/bang_single_yolo26m_predictions.parquet",
    "examples/sample_task_100/annotations.json",
    "examples/sample_task_100/predictions.parquet",
    "examples/sample_task_100/ground_truth.json",
]
DATA_DIRS = ["data/team_6class_2k/images", "data/images_subset_2k", "examples/sample_task_100/images"]
OUTPUT_FILES = [
    "outputs/ranker_model.joblib",
    "outputs/webapp_signal_cache_team_6class_2k.joblib",
    "outputs/webapp_signal_cache_eval_2k_benchmark.joblib",
]

REQUIREMENTS = """numpy==2.4.6
scipy==1.17.1
pandas==3.1.2
pyarrow==26.0.1
scikit-learn==1.9.1
joblib==1.6.0
Pillow==13.0.0
PyYAML==6.0.4
requests==2.34.2
fastapi==0.166.0
uvicorn==0.55.0
pydantic==2.14.4
python-multipart==0.0.34
onnxruntime==1.23.2
cvat-sdk>=2.20.0
"""

DOCKERFILE = """FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \\
    PYTHONUNBUFFERED=1 \\
    OMP_NUM_THREADS=2

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
RUN mkdir -p data/uploaded_batches outputs && chown user:user data/uploaded_batches outputs

USER user
EXPOSE 7860
# Hugging Face uses 7860; Cloud Run injects $PORT (we deploy with --port 7860 anyway)
CMD uvicorn src.api.server:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1
"""

README = """---
title: SpotlightQC M13
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# SpotlightQC (M13): label-error triage for 2D bounding boxes

Upload a CVAT XML / BDD100K JSON / YOLO ZIP (images + labels). New images are scored on CPU by
a YOLO26m ONNX detector, then 12 defect detectors and a meta-ranker order the review queue.

Demo data: BDD100K images (research, non-commercial use only).
"""

DOCKERIGNORE = """**/__pycache__
**/*.pyc
.git
"""

# Cloud Run `gcloud run deploy --source` reads .gcloudignore (else it falls back to .gitignore)
GCLOUDIGNORE = """.gcloudignore
**/__pycache__
**/*.pyc
.git
"""


def _copy(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "._*"))
        return sum(p.stat().st_size for p in dst.rglob("*") if p.is_file())
    shutil.copy2(src, dst)
    return dst.stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="deploy/hf_space")
    ap.add_argument("--model-size", type=int, choices=[768, 1024], default=768)
    ap.add_argument("--zip", action="store_true", help="also write <out>.zip for upload to Cloud Shell")
    args = ap.parse_args()

    out = (ROOT / args.out).resolve()
    if ROOT not in out.parents:
        print(f"Refusing to write outside the project: {out}")
        return 2
    web_dist = ROOT / "web" / "dist" / "index.html"
    if not web_dist.exists():
        print("web/dist is missing: run `cd web && npm run build` first.")
        return 2
    model = ROOT / "models" / f"yolo26m_6cls_bang_{args.model_size}.onnx"
    if not model.exists():
        print(f"Missing live detector {model}")
        return 2

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    total = 0
    total += _copy(ROOT / "src", out / "src")
    total += _copy(ROOT / "web" / "dist", out / "web" / "dist")
    total += _copy(model, out / "models" / model.name)
    for rel in DATA_FILES + OUTPUT_FILES:
        if (ROOT / rel).exists():
            total += _copy(ROOT / rel, out / rel)
    for rel in DATA_DIRS:
        if (ROOT / rel).exists():
            total += _copy(ROOT / rel, out / rel)

    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    inf = cfg.setdefault("inference", {})
    inf["model_path"] = f"models/{model.name}"
    inf["num_threads"] = 2
    inf["max_images_per_upload"] = 200
    (out / "configs").mkdir(parents=True, exist_ok=True)
    (out / "configs" / "config.yaml").write_text(
        yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )

    (out / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (out / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
    (out / "README.md").write_text(README, encoding="utf-8")
    (out / ".dockerignore").write_text(DOCKERIGNORE, encoding="utf-8")
    (out / ".gcloudignore").write_text(GCLOUDIGNORE, encoding="utf-8")

    n_files = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"Space folder: {out}")
    print(f"Files: {n_files}  Size: {total / 1e6:.1f} MB  Detector: {model.name}")
    if args.zip:
        import zipfile

        zip_path = out.with_suffix(".zip")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(out.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(out))
        print(f"Zip: {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
