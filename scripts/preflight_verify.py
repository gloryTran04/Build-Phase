"""Automated Pre-Flight & Step-Gate Verification Script for M13 (SpotlightQC).

Checks whether the local environment, repository structure, tests, dataset,
and Track-4 geometry baseline satisfy the Pass/Fail acceptance gates before
the 5-person team runs parallel tracks.

Usage:
    python scripts/preflight_verify.py --repo <path_to_Build-Phase_or_MVP>
"""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from collections import Counter
from pathlib import Path


def check_python_and_packages() -> tuple[list[tuple[str, str, str]], dict[str, bool]]:
    """Verify Python runtime, CUDA GPU, core packages, and Plan-advanced packages."""
    results: list[tuple[str, str, str]] = []
    py_ok = sys.version_info >= (3, 10)
    results.append(
        (
            "PASS" if py_ok else "FAIL",
            "Python >= 3.10",
            f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        )
    )

    core_pkgs = [
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "sklearn",
        "joblib",
        "PIL",
        "yaml",
        "plotly",
        "streamlit",
        "requests",
        "pytest",
        "ultralytics",
    ]
    adv_pkgs = ["lightgbm", "shap", "cleanlab", "cvat_sdk", "sahi"]

    pkg_status: dict[str, bool] = {}
    missing_core: list[str] = []
    for pkg in core_pkgs:
        try:
            importlib.import_module(pkg)
            pkg_status[pkg] = True
        except Exception:
            pkg_status[pkg] = False
            missing_core.append(pkg)

    results.append(
        (
            "PASS" if not missing_core else "FAIL",
            "Core MVP Python packages",
            "All installed" if not missing_core else f"Missing: {', '.join(missing_core)}",
        )
    )

    missing_adv: list[str] = []
    for pkg in adv_pkgs:
        try:
            importlib.import_module(pkg)
            pkg_status[pkg] = True
        except Exception:
            pkg_status[pkg] = False
            missing_adv.append(pkg)

    results.append(
        (
            "PASS" if not missing_adv else "WARN",
            "Advanced Plan packages (lightgbm/shap/cleanlab/cvat_sdk/sahi)",
            "All installed"
            if not missing_adv
            else f"Missing: {', '.join(missing_adv)} (fallback/Kaggle needed)",
        )
    )

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        dev_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU only"
        results.append(
            (
                "PASS" if cuda_ok else "WARN",
                "PyTorch CUDA GPU",
                f"{torch.__version__} | {dev_name}",
            )
        )
    except Exception as exc:
        results.append(("WARN", "PyTorch CUDA GPU", f"Not available ({exc})"))

    return results, pkg_status


def check_repo_and_gates(repo_dir: Path) -> list[tuple[str, str, str]]:
    """Inspect repo cleanliness, schema/config contracts, data readiness, and pytest."""
    results: list[tuple[str, str, str]] = []

    is_build_phase = (repo_dir / "src" / "signals" / "geometry_rules.py").exists()
    is_mvp_root = (repo_dir / "src" / "m13" / "rules_signal" / "engine.py").exists()

    if not (is_build_phase or is_mvp_root):
        results.append(("FAIL", "Target repository layout", f"Unrecognized repo at {repo_dir}"))
        return results

    results.append(
        (
            "PASS",
            "Target repository layout",
            "Build-Phase (full 4-signal + GBDT)" if is_build_phase else "MVP root (rule engine)",
        )
    )

    # Git working tree check
    git_proc = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    )
    if git_proc.returncode == 0:
        dirty_lines = [ln for ln in git_proc.stdout.splitlines() if ln.strip()]
        results.append(
            (
                "PASS" if not dirty_lines else "WARN",
                "Git clean working tree before team branching",
                "Clean"
                if not dirty_lines
                else f"{len(dirty_lines)} uncommitted changes — commit/push before team starts",
            )
        )

    # Pytest check
    test_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    last_line = next(
        (ln.strip() for ln in reversed(test_proc.stdout.splitlines()) if ln.strip()),
        "No pytest output",
    )
    results.append(
        (
            "PASS" if test_proc.returncode == 0 else "FAIL",
            "Automated unit test suite (pytest)",
            last_line if test_proc.returncode == 0 else f"{last_line} | {test_proc.stderr.strip()}",
        )
    )

    if is_build_phase:
        # Gate 1: Data check
        img_dir = repo_dir / "data" / "images_subset_2k"
        n_imgs = len(list(img_dir.glob("*.jpg"))) if img_dir.exists() else 0
        clean_json = repo_dir / "data" / "annotations_clean.json"
        pred_pq = repo_dir / "data" / "model_predictions.parquet"

        results.append(
            (
                "PASS" if n_imgs >= 2000 and clean_json.exists() else "WARN",
                "GATE 1 — Real BDD100K 2,000-image subset",
                f"{n_imgs} .jpg files in data/images_subset_2k/ (need 2,000 BDD100K frames)",
            )
        )
        results.append(
            (
                "PASS" if pred_pq.exists() and pred_pq.stat().st_size > 100_000 else "WARN",
                "GATE 2 — Kaggle detector + SAHI predictions (.parquet)",
                f"{pred_pq.stat().st_size if pred_pq.exists() else 0} bytes (demo/mock until Kaggle export)",
            )
        )

        # Track 4 (Bang) Geometry Baseline 0 audit on clean frames
        if clean_json.exists():
            sys.path.insert(0, str(repo_dir))
            try:
                from src.config import load_config
                from src.data.bdd100k_parser import parse_bdd100k_json
                from src.signals.geometry_rules import evaluate_geometry_and_attribute_rules

                cfg = load_config(repo_dir / "configs" / "config.yaml")
                frames = parse_bdd100k_json(clean_json, images_dir=img_dir if img_dir.exists() else None)
                fp_counts: Counter[str] = Counter()
                for fr in frames:
                    _, reasons = evaluate_geometry_and_attribute_rules(fr, cfg)
                    for r in reasons:
                        fp_counts[r.issue_type] += 1
                total_fp = sum(fp_counts.values())
                results.append(
                    (
                        "PASS" if total_fp == 0 else "WARN",
                        "Track 4 Baseline 0 — Clean-frame geometry false-alarm audit",
                        f"{len(frames)} clean frames -> {total_fp} triggers: {dict(fp_counts)}",
                    )
                )
            except Exception as exc:
                results.append(("FAIL", "Track 4 Baseline 0 — Clean-frame geometry audit", str(exc)))

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-flight & Gate verification for M13 SpotlightQC.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the repository to verify (default: parent of scripts/).",
    )
    args = parser.parse_args()
    repo_dir = args.repo.resolve()

    print(f"=== M13 SPOTLIGHTQC PRE-FLIGHT CHECK ({repo_dir}) ===")
    env_rows, _ = check_python_and_packages()
    repo_rows = check_repo_and_gates(repo_dir)

    all_rows = env_rows + repo_rows
    fail_count = 0
    warn_count = 0
    for status, item, detail in all_rows:
        if status == "FAIL":
            fail_count += 1
        elif status == "WARN":
            warn_count += 1
        print(f"[{status:4s}] {item}: {detail}")

    print(f"\nSummary: FAIL={fail_count}, WARN={warn_count}, PASS={len(all_rows) - fail_count - warn_count}")
    return 1 if fail_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
