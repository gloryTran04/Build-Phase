"""Realistic Human Annotation Error Simulator & Self-Contained BDD100K Benchmark Generator."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from src.config import BDD100K_CLASSES, VULNERABLE_ROAD_USERS
from src.schemas import (
    BBoxAnnotation,
    ErrorGroundTruth,
    FrameRecord,
    ModelPrediction,
    SceneAttributes,
)

CONFUSION_SWAPS: dict[str, str] = {
    "pedestrian": "rider",
    "rider": "pedestrian",
    "car": "truck",
    "truck": "bus",
    "bus": "truck",
    "motorcycle": "bicycle",
    "bicycle": "motorcycle",
    "traffic light": "traffic sign",
    "traffic sign": "traffic light",
}

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "pedestrian": (255, 95, 95),
    "rider": (255, 150, 65),
    "car": (70, 150, 240),
    "truck": (110, 120, 210),
    "bus": (85, 195, 165),
    "train": (160, 120, 200),
    "motorcycle": (240, 190, 60),
    "bicycle": (180, 225, 85),
    "traffic light": (255, 230, 75),
    "traffic sign": (235, 110, 210),
}


def _intersection_area(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def _box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    inter = _intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(box_a) + _box_area(box_b) - inter
    return inter / max(union, 1e-6)


def inject_realistic_human_errors(
    clean_frames: list[FrameRecord],
    error_frame_rate: float = 0.25,
    seed: int = 42,
) -> tuple[list[FrameRecord], list[ErrorGroundTruth]]:
    """Inject realistic human annotation defects into a subset of clean frames.

    Models real-world ADAS annotator failure modes:
      1. MISSING_OBJECT: Higher omission risk on small, dark, rainy, or occluded boxes.
      2. CLASS_CONFUSION: Confusing visually proximate twin classes (rider <-> pedestrian, etc.).
      3. BOUNDARY_MISMATCH: Sloppy loose or overly tight bounding boxes (IoU ~ 0.42..0.62).
      4. OCCLUSION_CONFLICT / TRUNCATION_CONFLICT: Forgetting boolean attributes.
      5. DUPLICATE_BOX / GHOST_BOX: Accidental double-drawing or labeling glare reflections.
    """
    rng = np.random.default_rng(seed)
    noisy_frames: list[FrameRecord] = []
    ground_truths: list[ErrorGroundTruth] = []

    # Detect active ontology (supports both 10-class full BDD100K and 6-class filtered BDD100K)
    present_cats = {a.category for f in clean_frames for a in f.annotations}
    active_swaps = dict(CONFUSION_SWAPS)
    if "rider" not in present_cats and "traffic sign" in present_cats:
        active_swaps["pedestrian"] = "traffic sign"

    # Compute scene complexity score so harder frames naturally induce slightly higher error propensity
    complexities = []
    for f in clean_frames:
        night_pen = 1.35 if f.scene_attrs.timeofday == "night" else 1.0
        rain_pen = 1.25 if f.scene_attrs.weather in {"rainy", "foggy", "snowy"} else 1.0
        crowd_pen = 1.0 + 0.025 * len(f.annotations)
        complexities.append(night_pen * rain_pen * crowd_pen)
    comp_arr = np.array(complexities, dtype=np.float64)
    probs = comp_arr / np.mean(comp_arr) * error_frame_rate
    probs = np.clip(probs, 0.05, 0.68)

    # Calibrate overall rate to match target error_frame_rate closely
    scale = error_frame_rate / max(float(np.mean(probs)), 1e-6)
    probs = np.clip(probs * scale, 0.04, 0.75)
    corrupt_draws = np.random.default_rng(seed + 31).random(len(clean_frames))

    for frame_idx, (frame, err_prob) in enumerate(zip(clean_frames, probs)):
        f_copy = copy.deepcopy(frame)
        anns = f_copy.annotations
        injected: list[dict[str, Any]] = []

        should_corrupt = bool(corrupt_draws[frame_idx] < err_prob) and len(anns) >= 2
        if not should_corrupt:
            # Normal careful annotation timing
            expected_sec = 8.0 + 3.8 * len(anns) * (
                1.2 if f_copy.scene_attrs.timeofday == "night" else 1.0
            )
            f_copy.scene_attrs.annotation_time_sec = float(
                max(4.0, rng.normal(expected_sec, expected_sec * 0.16))
            )
            noisy_frames.append(f_copy)
            ground_truths.append(
                ErrorGroundTruth(
                    image_id=f_copy.image_id,
                    has_error=False,
                    has_safety_critical_error=False,
                    injected_errors=[],
                )
            )
            continue

        # Decide 1 to 3 defects on this frame
        n_defects = int(rng.choice([1, 2, 3], p=[0.52, 0.35, 0.13]))
        used_ann_ids: set[int] = set()

        # ~35% of buggy frames exhibit rushed end-of-shift behavior
        is_rushed = bool(rng.random() < 0.35)
        expected_sec = 8.0 + 3.8 * len(anns) * (
            1.2 if f_copy.scene_attrs.timeofday == "night" else 1.0
        )
        if is_rushed:
            f_copy.scene_attrs.annotation_time_sec = float(
                max(2.2, expected_sec * rng.uniform(0.18, 0.34))
            )
        else:
            f_copy.scene_attrs.annotation_time_sec = float(
                max(4.0, rng.normal(expected_sec * 0.88, expected_sec * 0.18))
            )

        for _ in range(n_defects):
            defect_type = str(
                rng.choice(
                    [
                        "MISSING_OBJECT",
                        "CLASS_CONFUSION",
                        "BOUNDARY_MISMATCH",
                        "ATTRIBUTE_CONFLICT",
                        "DUPLICATE_OR_GHOST",
                    ],
                    p=[0.38, 0.24, 0.16, 0.14, 0.08],
                )
            )

            available = [a for a in f_copy.annotations if a.ann_id not in used_ann_ids]
            if not available and defect_type != "DUPLICATE_OR_GHOST":
                continue

            if defect_type == "MISSING_OBJECT" and len(f_copy.annotations) >= 2:
                # Prefer dropping actionable visible road objects (avoid tiny <400px2 distant horizon specks)
                vis_pool = [a for a in available if a.area >= 420.0]
                if not vis_pool:
                    vis_pool = [a for a in available if a.area >= 200.0]
                cand_pool = vis_pool if vis_pool else available
                weights = []
                for a in cand_pool:
                    small_w = 2.6 if a.area < 42 * 42 else (1.5 if a.area < 75 * 75 else 0.7)
                    occ_w = 1.6 if a.occluded else 1.0
                    vru_w = 1.3 if a.category in VULNERABLE_ROAD_USERS else 1.0
                    weights.append(small_w * occ_w * vru_w)
                w_arr = np.array(weights, dtype=np.float64)
                w_arr /= w_arr.sum()
                victim = cand_pool[int(rng.choice(len(cand_pool), p=w_arr))]
                used_ann_ids.add(victim.ann_id)
                f_copy.annotations = [a for a in f_copy.annotations if a.ann_id != victim.ann_id]
                injected.append(
                    {
                        "type": "MISSING_OBJECT",
                        "category": victim.category,
                        "bbox": victim.bbox,
                        "safety_critical": victim.category in VULNERABLE_ROAD_USERS
                        or victim.category in {"traffic light", "traffic sign"},
                    }
                )

            elif defect_type == "CLASS_CONFUSION":
                confusable = [
                    a for a in available
                    if a.category in active_swaps and (a.area >= 420.0 or len(available) == 1)
                ]
                if not confusable:
                    confusable = [a for a in available if a.category in active_swaps]
                if confusable:
                    victim = confusable[int(rng.integers(0, len(confusable)))]
                    old_cat = victim.category
                    new_cat = active_swaps[old_cat]
                    victim.category = new_cat
                    used_ann_ids.add(victim.ann_id)
                    injected.append(
                        {
                            "type": "CLASS_CONFUSION",
                            "ann_id": victim.ann_id,
                            "from_category": old_cat,
                            "to_category": new_cat,
                            "bbox": victim.bbox,
                            "safety_critical": old_cat in VULNERABLE_ROAD_USERS
                            or new_cat in VULNERABLE_ROAD_USERS,
                        }
                    )

            elif defect_type == "BOUNDARY_MISMATCH":
                vis_b = [a for a in available if a.area >= 520.0]
                if not vis_b:
                    vis_b = [a for a in available if a.area >= 320.0]
                pool_b = vis_b if vis_b else available
                victim = pool_b[int(rng.integers(0, len(pool_b)))]
                orig_box = list(victim.bbox)
                w = victim.width
                h = victim.height
                if rng.random() < 0.55:
                    # Loose sloppy box
                    dx1 = w * rng.uniform(0.18, 0.34)
                    dy1 = h * rng.uniform(0.16, 0.30)
                    dx2 = w * rng.uniform(0.18, 0.34)
                    dy2 = h * rng.uniform(0.12, 0.26)
                    victim.bbox = [
                        max(0.0, orig_box[0] - dx1),
                        max(0.0, orig_box[1] - dy1),
                        min(float(f_copy.width), orig_box[2] + dx2),
                        min(float(f_copy.height), orig_box[3] + dy2),
                    ]
                else:
                    # Overly tight clipped box
                    victim.bbox = [
                        orig_box[0] + w * rng.uniform(0.16, 0.28),
                        orig_box[1] + h * rng.uniform(0.14, 0.25),
                        orig_box[2] - w * rng.uniform(0.14, 0.25),
                        orig_box[3] - h * rng.uniform(0.10, 0.20),
                    ]
                used_ann_ids.add(victim.ann_id)
                injected.append(
                    {
                        "type": "BOUNDARY_MISMATCH",
                        "ann_id": victim.ann_id,
                        "category": victim.category,
                        "bbox": victim.bbox,
                        "iou_with_clean": round(_compute_iou(orig_box, victim.bbox), 3),
                        "safety_critical": victim.category in VULNERABLE_ROAD_USERS
                        and orig_box[3] > 460,
                    }
                )

            elif defect_type == "ATTRIBUTE_CONFLICT":
                # Prefer boxes with genuine physical box-to-box occlusion (>=35% covered by a closer ground box)
                phys_occ_candidates = []
                for a in available:
                    if not a.occluded or a.category in {"traffic light", "traffic sign"}:
                        continue
                    max_cov = 0.0
                    for b in f_copy.annotations:
                        if b.ann_id != a.ann_id and b.bbox[3] >= a.bbox[3] + 4.0 and _compute_iou(a.bbox, b.bbox) < 0.72:
                            max_cov = max(max_cov, _intersection_area(a.bbox, b.bbox) / max(a.area, 1.0))
                    if max_cov >= 0.44:
                        phys_occ_candidates.append(a)
                occ_candidates = phys_occ_candidates
                trunc_candidates = [
                    a for a in available
                    if a.truncated
                    and a.area > 260.0
                    and (
                        a.bbox[0] <= 4.0
                        or a.bbox[1] <= 4.0
                        or a.bbox[2] >= float(f_copy.width) - 4.0
                        or a.bbox[3] >= float(f_copy.height) - 4.0
                    )
                ]
                if not occ_candidates and not trunc_candidates:
                    occ_candidates = [a for a in available if a.occluded and a.area >= 600.0][:0]
                if occ_candidates:
                    victim = occ_candidates[int(rng.integers(0, len(occ_candidates)))]
                    victim.occluded = False
                    used_ann_ids.add(victim.ann_id)
                    injected.append(
                        {
                            "type": "OCCLUSION_CONFLICT",
                            "ann_id": victim.ann_id,
                            "category": victim.category,
                            "bbox": victim.bbox,
                            "safety_critical": False,
                        }
                    )
                elif trunc_candidates:
                    victim = trunc_candidates[int(rng.integers(0, len(trunc_candidates)))]
                    victim.truncated = False
                    used_ann_ids.add(victim.ann_id)
                    injected.append(
                        {
                            "type": "TRUNCATION_CONFLICT",
                            "ann_id": victim.ann_id,
                            "category": victim.category,
                            "bbox": victim.bbox,
                            "safety_critical": False,
                        }
                    )
                elif available:
                    # Fallback: introduce boundary mismatch so frame still gets a genuine defect
                    victim = available[0]
                    orig_box = list(victim.bbox)
                    victim.bbox = [
                        max(0.0, orig_box[0] - victim.width * 0.28),
                        max(0.0, orig_box[1] - victim.height * 0.24),
                        min(float(f_copy.width), orig_box[2] + victim.width * 0.26),
                        min(float(f_copy.height), orig_box[3] + victim.height * 0.20),
                    ]
                    used_ann_ids.add(victim.ann_id)
                    injected.append(
                        {
                            "type": "BOUNDARY_MISMATCH",
                            "ann_id": victim.ann_id,
                            "category": victim.category,
                            "bbox": victim.bbox,
                            "safety_critical": False,
                        }
                    )

            elif defect_type == "DUPLICATE_OR_GHOST":
                next_id = max((a.ann_id for a in f_copy.annotations), default=0) + 1
                if available and rng.random() < 0.6:
                    # Accidental duplicate box
                    victim = available[int(rng.integers(0, len(available)))]
                    dup_box = [
                        max(0.0, victim.bbox[0] + victim.width * rng.uniform(-0.07, 0.07)),
                        max(0.0, victim.bbox[1] + victim.height * rng.uniform(-0.07, 0.07)),
                        min(float(f_copy.width), victim.bbox[2] + victim.width * rng.uniform(-0.07, 0.07)),
                        min(float(f_copy.height), victim.bbox[3] + victim.height * rng.uniform(-0.07, 0.07)),
                    ]
                    f_copy.annotations.append(
                        BBoxAnnotation(
                            ann_id=next_id,
                            category=victim.category,
                            bbox=dup_box,
                            occluded=victim.occluded,
                            truncated=victim.truncated,
                        )
                    )
                    injected.append(
                        {
                            "type": "DUPLICATE_BOX",
                            "ann_id": next_id,
                            "category": victim.category,
                            "bbox": dup_box,
                            "safety_critical": False,
                        }
                    )
                else:
                    # Ghost / phantom box in upper sky/building region violating perspective
                    gx1 = float(rng.uniform(120, 1080))
                    gy1 = float(rng.uniform(90, 250))
                    gw = float(rng.uniform(75, 130))
                    gh = float(rng.uniform(65, 120))
                    ghost_box = [gx1, gy1, gx1 + gw, gy1 + gh]
                    f_copy.annotations.append(
                        BBoxAnnotation(
                            ann_id=next_id,
                            category="car",
                            bbox=ghost_box,
                            occluded=False,
                            truncated=False,
                        )
                    )
                    injected.append(
                        {
                            "type": "GHOST_BOX",
                            "ann_id": next_id,
                            "category": "car",
                            "bbox": ghost_box,
                            "safety_critical": False,
                        }
                    )

        has_err = len(injected) > 0
        has_safety = any(bool(item.get("safety_critical", False)) for item in injected)
        noisy_frames.append(f_copy)
        ground_truths.append(
            ErrorGroundTruth(
                image_id=f_copy.image_id,
                has_error=has_err,
                has_safety_critical_error=has_safety,
                injected_errors=injected,
            )
        )

    return noisy_frames, ground_truths


def _sample_clean_box(
    rng: np.random.Generator,
    category: str,
    width: int = 1280,
    height: int = 720,
) -> list[float]:
    """Sample a perspective-consistent 2D box on a 1280x720 driving frame."""
    if category == "traffic light":
        y2 = float(rng.uniform(165, 345))
        h = float(rng.uniform(26, 62))
        w = h * float(rng.uniform(0.38, 0.55))
        x_center = float(rng.uniform(140, 1140))
    elif category == "traffic sign":
        y2 = float(rng.uniform(220, 410))
        h = float(rng.uniform(22, 54))
        w = h * float(rng.uniform(0.80, 1.25))
        x_center = float(rng.uniform(80, 1200))
    else:
        # Ground-plane perspective scaling: objects closer to bottom y2=705 are larger
        u = float(rng.beta(1.5, 2.0))
        y2 = 358.0 + u * 335.0
        depth_span = max(28.0, y2 - 315.0)
        if category == "car":
            h = depth_span * float(rng.uniform(0.38, 0.50))
            w = h * float(rng.uniform(1.20, 1.68))
        elif category in {"truck", "bus", "train"}:
            h = depth_span * float(rng.uniform(0.56, 0.74))
            w = h * float(rng.uniform(1.10, 1.78))
        elif category in {"pedestrian", "rider"}:
            h = depth_span * float(rng.uniform(0.44, 0.58))
            w = h * float(rng.uniform(0.35, 0.52))
        else:  # motorcycle, bicycle
            h = depth_span * float(rng.uniform(0.33, 0.45))
            w = h * float(rng.uniform(0.68, 1.12))
        x_center = float(rng.uniform(30, width - 30))

    x1 = max(0.0, x_center - w / 2.0)
    x2 = min(float(width), x_center + w / 2.0)
    y1 = max(0.0, y2 - h)
    y2 = min(float(height), y2)
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def _make_class_probs(
    rng: np.random.Generator,
    true_cat: str,
    top_conf: float,
) -> dict[str, float]:
    rem = max(0.0, 1.0 - top_conf)
    twin = CONFUSION_SWAPS.get(true_cat, "car")
    twin_prob = rem * float(rng.uniform(0.45, 0.72))
    other_prob = max(0.0, rem - twin_prob) / max(1, len(BDD100K_CLASSES) - 2)
    probs: dict[str, float] = {}
    for c in BDD100K_CLASSES:
        if c == true_cat:
            probs[c] = round(top_conf, 4)
        elif c == twin:
            probs[c] = round(twin_prob, 4)
        else:
            probs[c] = round(other_prob, 4)
    return probs


def render_driving_scene_image(frame: FrameRecord, output_path: Path | str) -> str:
    """Render a clean, atmospheric 1280x720 street-scene image matching frame objects."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    w, h = frame.width, frame.height
    sa = frame.scene_attrs
    is_night = sa.timeofday == "night"
    is_dusk = sa.timeofday == "dawn/dusk"
    is_rain = sa.weather in {"rainy", "foggy", "snowy"}

    sky_col = (18, 24, 42) if is_night else ((88, 92, 128) if is_dusk else (135, 178, 222))
    road_col = (34, 38, 46) if is_night else ((58, 62, 70) if is_rain else (72, 76, 84))
    side_col = (26, 32, 38) if is_night else (95, 108, 96)

    img = Image.new("RGB", (w, h), sky_col)
    draw = ImageDraw.Draw(img, "RGBA")

    horizon_y = 335
    # Distant city silhouette
    rng = np.random.default_rng(abs(hash(frame.image_id)) % (2**31))
    for bx in range(0, w, 68):
        bh = int(rng.integers(38, 125))
        bcol = (28, 34, 52, 235) if is_night else (105, 118, 135, 210)
        draw.rectangle([bx, horizon_y - bh, bx + 62, horizon_y], fill=bcol)

    # Roadside ground & perspective asphalt trapezoid
    draw.rectangle([0, horizon_y, w, h], fill=side_col)
    draw.polygon([(460, horizon_y), (820, horizon_y), (w, h), (0, h)], fill=road_col)

    # Perspective lane markings
    for t in np.linspace(0.05, 0.92, 8):
        y_top = int(horizon_y + (h - horizon_y) * (t**1.5))
        y_bot = int(horizon_y + (h - horizon_y) * min(1.0, (t + 0.055) ** 1.5))
        draw.line([(w // 2, y_top), (w // 2, y_bot)], fill=(230, 220, 150, 190), width=4)

    # Glare / streetlamp halos at night or rain
    if is_night or is_rain:
        for _ in range(6):
            gx = int(rng.integers(140, w - 140))
            gy = int(rng.integers(170, 420))
            gr = int(rng.integers(18, 46))
            draw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(255, 245, 200, 68))

    # Render silhouettes corresponding to visible predictions (approx true scene objects)
    sorted_objs = sorted(frame.predictions, key=lambda p: p.bbox[3])
    for pred in sorted_objs:
        if pred.source == "sahi" or pred.confidence < 0.56:
            continue
        x1, y1, x2, y2 = pred.bbox
        base_rgb = CLASS_COLORS.get(pred.category, (120, 170, 230))
        fill_rgba = (base_rgb[0] // 2, base_rgb[1] // 2, base_rgb[2] // 2, 215)
        draw.rounded_rectangle([x1, y1, x2, y2], radius=5, fill=fill_rgba, outline=(220, 225, 235, 150), width=1)
        # Headlights / taillights cue on vehicles
        if pred.category in {"car", "truck", "bus"} and (x2 - x1) > 28:
            ly = y2 - max(5.0, (y2 - y1) * 0.28)
            draw.ellipse([x1 + 3, ly - 3, x1 + 9, ly + 3], fill=(255, 80, 70, 230))
            draw.ellipse([x2 - 9, ly - 3, x2 - 3, ly + 3], fill=(255, 80, 70, 230))

    img.save(out_file, format="JPEG", quality=86)
    return str(out_file)


def generate_synthetic_bdd100k_benchmark(
    n_frames: int = 500,
    error_frame_rate: float = 0.25,
    render_images_dir: Path | str | None = None,
    max_rendered_images: int = 60,
    seed: int = 42,
) -> tuple[list[FrameRecord], list[FrameRecord], list[ErrorGroundTruth]]:
    """Generate a realistic BDD100K benchmark with clean GT, noisy human labels, and detector/SAHI outputs.

    Returns:
        (clean_frames, noisy_frames, ground_truth_errors)
    """
    rng = np.random.default_rng(seed)
    class_probs_prior = np.array([0.14, 0.05, 0.42, 0.08, 0.04, 0.01, 0.05, 0.04, 0.09, 0.08])
    class_probs_prior /= class_probs_prior.sum()

    weathers = ["clear", "overcast", "partly cloudy", "rainy", "foggy", "snowy"]
    weather_p = [0.46, 0.18, 0.14, 0.14, 0.05, 0.03]
    times = ["daytime", "night", "dawn/dusk"]
    time_p = [0.56, 0.30, 0.14]
    scenes = ["city street", "highway", "residential", "parking lot", "tunnel"]
    scene_p = [0.52, 0.22, 0.15, 0.07, 0.04]
    annotators = ["ann_01", "ann_02", "ann_03", "ann_04", "ann_05"]

    clean_frames: list[FrameRecord] = []

    for idx in range(n_frames):
        weather = str(rng.choice(weathers, p=weather_p))
        timeofday = str(rng.choice(times, p=time_p))
        scene = str(rng.choice(scenes, p=scene_p))
        annotator_id = str(rng.choice(annotators))

        is_night = timeofday == "night"
        is_adverse = weather in {"rainy", "foggy", "snowy"}

        brightness = float(
            np.clip(
                rng.normal(46.0 if is_night else (92.0 if timeofday == "dawn/dusk" else 142.0), 16.0),
                14.0,
                225.0,
            )
        )
        glare_ratio = float(
            np.clip(
                rng.beta(2.2, 18.0) if (is_night or is_adverse) else rng.beta(1.2, 65.0),
                0.001,
                0.28,
            )
        )
        blur_score = float(
            np.clip(rng.normal(115.0 if is_adverse else 175.0, 35.0), 35.0, 320.0)
        )

        n_objs = int(
            rng.integers(5, 22) if scene == "city street" else rng.integers(3, 14)
        )
        raw_boxes: list[tuple[str, list[float]]] = []
        for _ in range(n_objs):
            cat = str(rng.choice(BDD100K_CLASSES, p=class_probs_prior))
            box = _sample_clean_box(rng, cat)
            # Avoid accidental near-identical duplicate boxes in clean GT
            if any(_compute_iou(box, prev_b) > 0.62 for _, prev_b in raw_boxes):
                continue
            raw_boxes.append((cat, box))

        # Sort by bottom y2 ascending (farther first, closer later) to compute true physical occlusion
        raw_boxes.sort(key=lambda pair: pair[1][3])

        annotations: list[BBoxAnnotation] = []
        for ann_idx, (cat, box) in enumerate(raw_boxes):
            area_self = max(_box_area(box), 1.0)
            # Check if any closer object (higher index => larger y2) covers > 32% of this object
            max_covered = 0.0
            for _, closer_box in raw_boxes[ann_idx + 1 :]:
                if closer_box[3] >= box[3] + 4.0:
                    cov = _intersection_area(box, closer_box) / area_self
                    max_covered = max(max_covered, cov)
            is_occluded = max_covered > 0.32
            is_truncated = (
                box[0] <= 3.0 or box[1] <= 3.0 or box[2] >= 1277.0 or box[3] >= 717.0
            )
            annotations.append(
                BBoxAnnotation(
                    ann_id=ann_idx + 1,
                    category=cat,
                    bbox=box,
                    occluded=is_occluded,
                    truncated=is_truncated,
                )
            )

        # Simulate realistic Reference Detector ("full") + Sliced Inference ("sahi") predictions
        predictions: list[ModelPrediction] = []
        pred_id = 1
        for ann in annotations:
            is_small = ann.area < 40.0 * 40.0
            env_drop = (0.10 if is_night else 0.0) + (0.07 if is_adverse else 0.0)

            # Full-frame detector: often misses small objects (< 40x40), strong on medium/large
            full_detect_prob = 0.42 if is_small else (0.90 if (is_night or is_adverse) else 0.97)
            if rng.random() < full_detect_prob:
                jitter = float(rng.uniform(0.015, 0.055))
                pbox = [
                    max(0.0, ann.bbox[0] + ann.width * float(rng.normal(0, jitter))),
                    max(0.0, ann.bbox[1] + ann.height * float(rng.normal(0, jitter))),
                    min(1280.0, ann.bbox[2] + ann.width * float(rng.normal(0, jitter))),
                    min(720.0, ann.bbox[3] + ann.height * float(rng.normal(0, jitter))),
                ]
                conf = float(np.clip(rng.normal(0.86 - env_drop, 0.07), 0.32, 0.98))
                predictions.append(
                    ModelPrediction(
                        pred_id=pred_id,
                        category=ann.category,
                        bbox=[round(v, 1) for v in pbox],
                        confidence=conf,
                        class_probs=_make_class_probs(rng, ann.category, conf),
                        source="full",
                    )
                )
                pred_id += 1

            # SAHI sliced detector: excels at catching small distant objects!
            if is_small and rng.random() < 0.88:
                jitter = float(rng.uniform(0.02, 0.06))
                sbox = [
                    max(0.0, ann.bbox[0] + ann.width * float(rng.normal(0, jitter))),
                    max(0.0, ann.bbox[1] + ann.height * float(rng.normal(0, jitter))),
                    min(1280.0, ann.bbox[2] + ann.width * float(rng.normal(0, jitter))),
                    min(720.0, ann.bbox[3] + ann.height * float(rng.normal(0, jitter))),
                ]
                sconf = float(np.clip(rng.normal(0.79 - env_drop * 0.5, 0.07), 0.40, 0.95))
                predictions.append(
                    ModelPrediction(
                        pred_id=pred_id,
                        category=ann.category,
                        bbox=[round(v, 1) for v in sbox],
                        confidence=sconf,
                        class_probs=_make_class_probs(rng, ann.category, sconf),
                        source="sahi",
                    )
                )
                pred_id += 1

        # Realistic Detector False Positives in Night/Rain/Glare!
        # (Unconfirmed full-frame glare/reflection boxes with moderate confidence ~0.46..0.61)
        if is_night or is_adverse:
            n_glare_fps = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.34, 0.24, 0.12]))
            for _ in range(n_glare_fps):
                fp_cat = str(rng.choice(["car", "pedestrian", "traffic light"]))
                fp_box = _sample_clean_box(rng, fp_cat)
                if any(_compute_iou(fp_box, a.bbox) > 0.20 for a in annotations):
                    continue
                fp_conf = float(rng.uniform(0.45, 0.59))
                predictions.append(
                    ModelPrediction(
                        pred_id=pred_id,
                        category=fp_cat,
                        bbox=fp_box,
                        confidence=fp_conf,
                        class_probs=_make_class_probs(rng, fp_cat, fp_conf),
                        source="full",
                    )
                )
                pred_id += 1

        frame_rec = FrameRecord(
            image_id=f"bdd100k_val_{idx:04d}.jpg",
            cvat_frame=idx,
            scene_attrs=SceneAttributes(
                weather=weather,
                scene=scene,
                timeofday=timeofday,
                brightness=brightness,
                glare_ratio=glare_ratio,
                blur_score=blur_score,
                annotator_id=annotator_id,
                annotation_time_sec=24.0,
            ),
            annotations=annotations,
            predictions=predictions,
        )
        clean_frames.append(frame_rec)

    noisy_frames, ground_truths = inject_realistic_human_errors(
        clean_frames, error_frame_rate=error_frame_rate, seed=seed + 7
    )

    if render_images_dir is not None:
        img_dir = Path(render_images_dir)
        # Render buggy frames + sample clean frames up to max_rendered_images for fast UI preview
        rendered = 0
        for clean_f, noisy_f, gt in zip(clean_frames, noisy_frames, ground_truths):
            if rendered < max_rendered_images and (gt.has_error or clean_f.cvat_frame < 20):
                p = render_driving_scene_image(clean_f, img_dir / clean_f.image_id)
                clean_f.image_path = p
                noisy_f.image_path = p
                rendered += 1

    return clean_frames, noisy_frames, ground_truths
