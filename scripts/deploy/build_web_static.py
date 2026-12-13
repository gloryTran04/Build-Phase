"""Build the serverless (browser-only) edition of SpotlightQC.

The React app is built with VITE_BROWSER_BACKEND=1: instead of calling a FastAPI server it
starts a Web Worker that runs the same Python backend in Pyodide (see src/web_runtime/bridge.py).
No model runs in the browser: the demo datasets use the precomputed ensemble predictions, and
uploads reuse them for known images or bring their own predictions parquet.

Output (deploy/web_static/, gitignored):
    app/         static site for Vercel: index.html, assets/, vercel.json and data/ with
                 backend-<hash>.tar.gz (code, annotations, predictions, ranker, signal caches,
                 parsed-frame snapshots), pyc-<hash>.tar.gz (precompiled bytecode), the
                 python-multipart wheel and manifest.json. Demo images go to data/img/ ...
    images/      ... or here, when --image-base-url points them to another host (the images are
                 ~200 MB, over Vercel Hobby's 100 MB CLI upload limit).

Usage:
    .venv/bin/python scripts/build_web_static.py [--image-base-url URL] [--skip-images]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hf_space import DATA_DIRS, DATA_FILES, OUTPUT_FILES, ROOT

MULTIPART_WHEEL = "python_multipart-0.0.34-py3-none-any.whl"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

VERCEL_JSON = {
    "cleanUrls": False,
    "headers": [
        {
            "source": "/assets/(.*)",
            "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
        },
        {
            "source": "/data/(backend|pyc)-(.*)",
            "headers": [{"key": "Cache-Control", "value": "public, max-age=31536000, immutable"}],
        },
        {"source": "/data/manifest.json", "headers": [{"key": "Cache-Control", "value": "no-cache"}]},
    ],
    "rewrites": [{"source": "/((?!assets/|data/).*)", "destination": "/index.html"}],
}


def _add_to_tar(tar: tarfile.TarFile, src: Path, arcname: str) -> None:
    info = tar.gettarinfo(str(src), arcname)
    info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
    with src.open("rb") as fh:
        tar.addfile(info, fh)


SNAPSHOT_SCRIPT = """
import pickle, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from src.data.bdd100k_parser import parse_bdd100k_json
from src.workspace import get_workspace_manager
import src.workspace.loaders as st

made = []
orig = st.parse_frames_with_snapshot

def record(json_path, images_dir=None, parquet_path=None):
    frames = parse_bdd100k_json(json_path, images_dir, parquet_path)
    key = st.frames_snapshot_key(json_path, images_dir, parquet_path)
    st.FRAMES_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    with (st.FRAMES_SNAPSHOT_DIR / f"{key}.pkl").open("wb") as fh:
        pickle.dump(frames, fh, protocol=pickle.HIGHEST_PROTOCOL)
    made.append(key)
    return frames

st.parse_frames_with_snapshot = record
mgr = get_workspace_manager()
for did in list(mgr.dataset_specs):
    mgr.switch_dataset(did)
print("snapshots", len(made))
"""


def build_frame_snapshots(tar_bytes: bytes, stage: Path) -> dict[str, bytes]:
    """Parse every built-in dataset once, natively, in an image-less copy of the browser bundle.

    The pickles let the browser skip JSON parsing + ensemble consolidation at startup. They are
    keyed by a hash of the exact inputs, so a stale snapshot is never used.
    """
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
        tar.extractall(stage, filter="data")
    subprocess.run([sys.executable, "-c", SNAPSHOT_SCRIPT], cwd=stage, check=True)
    snap_dir = stage / "outputs" / "frames_snapshot"
    out = {f"outputs/frames_snapshot/{p.name}": p.read_bytes() for p in sorted(snap_dir.glob("*.pkl"))}
    shutil.rmtree(stage)
    return out


def build_backend_tar(manifest_images: dict[str, str], extra_files: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for p in sorted((ROOT / "src").rglob("*.py")):
            if "__pycache__" not in p.parts:
                _add_to_tar(tar, p, p.relative_to(ROOT).as_posix())
        for rel in DATA_FILES + OUTPUT_FILES:
            if (ROOT / rel).exists():
                _add_to_tar(tar, ROOT / rel, rel)

        cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
        cfg.setdefault("inference", {})["enabled"] = False  # no ONNX runtime in the browser build
        extra = {
            "configs/config.yaml": yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False).encode("utf-8"),
            "web_image_manifest.json": json.dumps(manifest_images, sort_keys=True).encode("utf-8"),
        }
        extra.update(extra_files or {})
        for name, data in extra.items():
            info = tarfile.TarInfo(name)
            info.size, info.mtime = len(data), 0
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def collect_images() -> dict[str, str]:
    images: dict[str, str] = {}
    for rel in DATA_DIRS:
        for p in sorted((ROOT / rel).rglob("*")):
            if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"):
                images.setdefault(p.name, p.relative_to(ROOT).as_posix())
    return images


def fetch_multipart_wheel(cache: Path) -> Path:
    whl = cache / MULTIPART_WHEEL
    if not whl.exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "download", "python-multipart==0.0.34", "--no-deps", "-q", "-d", str(cache)],
            check=True,
        )
    return whl


def build_web_app(out_app: Path, image_base_url: str) -> None:
    env = dict(os.environ, VITE_BROWSER_BACKEND="1", VITE_IMAGE_BASE_URL=image_base_url)
    subprocess.run(
        ["npm", "run", "build", "--", "--outDir", str(out_app), "--emptyOutDir"],
        cwd=ROOT / "web",
        env=env,
        check=True,
    )
    (out_app / "vercel.json").write_text(json.dumps(VERCEL_JSON, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="deploy/web_static")
    ap.add_argument(
        "--image-base-url",
        default="",
        help="host the demo images elsewhere (e.g. a Hugging Face dataset repo): they go to <out>/images/ "
        "for upload instead of into the app. Default: served by the app under /data/img",
    )
    ap.add_argument("--skip-images", action="store_true", help="do not copy the demo images at all")
    args = ap.parse_args()

    out = (ROOT / args.out).resolve()
    if ROOT not in out.parents:
        print(f"Refusing to write outside the project: {out}")
        return 2
    out_app = out / "app"
    out_data = out / "data_staging"
    image_base = args.image_base_url.rstrip("/")
    out_images = out / "images" if image_base else out_data / "img"
    if out.exists():
        shutil.rmtree(out)
    out_data.mkdir(parents=True)

    images = collect_images()
    tar_bytes = build_backend_tar(images)
    snapshots = build_frame_snapshots(tar_bytes, ROOT / "deploy" / ".cache" / "snapshot_stage")
    tar_bytes = build_backend_tar(images, snapshots)
    digest = hashlib.sha256(tar_bytes).hexdigest()[:12]
    backend_name = f"backend-{digest}.tar.gz"
    (out_data / backend_name).write_bytes(tar_bytes)
    whl = fetch_multipart_wheel(ROOT / "deploy" / ".cache")
    shutil.copy2(whl, out_data / whl.name)

    # Bytecode for every module the backend imports (Pyodide's Python), so visitors skip compiling.
    pyc_tmp = out_data / "pyc.tar.gz"
    subprocess.run(
        ["node", "scripts/precompile-pyc.mjs", str(out_data / backend_name), str(pyc_tmp), str(whl)],
        cwd=ROOT / "web",
        check=True,
    )
    pyc_bytes = pyc_tmp.read_bytes()
    pyc_name = f"pyc-{hashlib.sha256(pyc_bytes).hexdigest()[:12]}.tar.gz"
    pyc_tmp.rename(out_data / pyc_name)

    img_bytes = 0
    if not args.skip_images:
        for rel in images.values():
            dst = out_images / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
            img_bytes += dst.stat().st_size

    (out_data / "manifest.json").write_text(
        json.dumps(
            {
                "backend": backend_name,
                "backend_bytes": len(tar_bytes),
                "pyc": pyc_name,
                "pyc_bytes": len(pyc_bytes),
                "wheels": [whl.name],
                "images": len(images),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    build_web_app(out_app, image_base)
    shutil.move(str(out_data), str(out_app / "data"))  # data is always served by the app itself
    app_bytes = sum(f.stat().st_size for f in out_app.rglob("*") if f.is_file())

    print(f"App:     {out_app}")
    print(f"Backend: {backend_name}  {len(tar_bytes) / 1e6:.1f} MB  ({len(snapshots)} frame snapshots)")
    print(f"Bytecode: {pyc_name}  {len(pyc_bytes) / 1e6:.1f} MB")
    print(f"Images:  {len(images)} ({img_bytes / 1e6:.1f} MB) -> {out_images if not args.skip_images else 'skipped'}")
    print(f"App folder total: {app_bytes / 1e6:.1f} MB (Vercel Hobby CLI upload limit: 100 MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
