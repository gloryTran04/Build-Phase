"""Build the cross-fit fold assignment for the team's 2,000 labelled frames.

Why: a detector cannot audit labels it was trained on (it reproduces them, mistakes
included). With cross-fitting, every team frame is predicted by a model that never saw
it, while all 2,000 frames are still used for training.

Output: data/crossfit_folds.json, uploaded next to the team zip on Google Drive and read
by notebooks_cloud/M13_Colab_CrossFit_2K.ipynb. It contains:
  - folds: team image names per fold, stratified by annotator x driving domain
  - exclude_from_extra: names that must never enter the extra BDD100K training pool
    (all team frames + every eval_2k benchmark frame), so neither QC set leaks

Usage:
  python scripts/build_crossfit_folds.py [--n-folds 2] [--seed 42]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def driving_domain(attrs: dict) -> str:
    """Same 4-domain split the Colab notebook and the signal engine use."""
    weather = str(attrs.get("weather", "")).lower()
    tod = str(attrs.get("timeofday", "")).lower()
    if weather in {"rainy", "foggy", "snowy"}:
        return "adverse_weather"
    if tod == "night":
        return "night_clear"
    if tod == "dawn/dusk":
        return "dawn_dusk"
    return "daytime_clear"


def assign_folds(items: list[dict], n_folds: int, seed: int) -> dict[str, list[str]]:
    """Round-robin inside each (annotator, domain) stratum so folds stay balanced."""
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for it in items:
        a = it.get("attributes") or {}
        strata[(str(a.get("annotator_id", "unknown")), driving_domain(a))].append(it["name"])
    rng = random.Random(seed)
    folds: dict[str, list[str]] = {str(k): [] for k in range(n_folds)}
    offset = 0
    for key in sorted(strata):
        names = sorted(strata[key])
        rng.shuffle(names)
        for i, name in enumerate(names):
            folds[str((i + offset) % n_folds)].append(name)
        offset += len(names)  # rotate start so small strata do not always land in fold 0
    return {k: sorted(v) for k, v in folds.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--team-json", type=Path, default=DATA_DIR / "annotations_team_6class_2k.json")
    ap.add_argument("--eval-json", type=Path, default=DATA_DIR / "annotations_clean.json")
    ap.add_argument("--out", type=Path, default=DATA_DIR / "crossfit_folds.json")
    args = ap.parse_args()

    team = json.loads(args.team_json.read_text(encoding="utf-8"))
    eval_items = json.loads(args.eval_json.read_text(encoding="utf-8"))
    team_names = sorted({it["name"] for it in team})
    eval_names = sorted({it["name"] for it in eval_items})
    overlap = sorted(set(team_names) & set(eval_names))

    folds = assign_folds(team, args.n_folds, args.seed)
    assert sorted(n for f in folds.values() for n in f) == team_names, "every team frame must be in exactly one fold"

    by_name = {it["name"]: it.get("attributes") or {} for it in team}
    balance = {
        k: {
            "frames": len(v),
            "annotators": dict(Counter(str(by_name[n].get("annotator_id")) for n in v)),
            "domains": dict(Counter(driving_domain(by_name[n]) for n in v)),
        }
        for k, v in folds.items()
    }
    payload = {
        "version": 1,
        "n_folds": args.n_folds,
        "seed": args.seed,
        "team_frames": len(team_names),
        "folds": folds,
        "fold_balance": balance,
        "exclude_from_extra": {
            "team_2k": team_names,
            "eval_2k_benchmark": eval_names,
        },
        "team_eval_overlap": overlap,
        "checksum": hashlib.sha1(json.dumps(folds, sort_keys=True).encode()).hexdigest()[:12],
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.out} | checksum {payload['checksum']}")
    for k, b in balance.items():
        print(f"  fold {k}: {b['frames']} frames | annotators {b['annotators']} | domains {b['domains']}")
    print(
        f"  exclude from extra BDD pool: {len(team_names)} team + {len(eval_names)} eval_2k names "
        f"(team/eval overlap: {len(overlap)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
