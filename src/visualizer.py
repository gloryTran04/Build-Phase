"""Spotlight visual overlay renderer and zoomed comparison views for SpotlightQC."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageStat

from src.data.error_simulator import render_driving_scene_image
from src.schemas import BBoxAnnotation, FrameRecord, ModelPrediction, RankedFrameResult, SuspectRegion

ISSUE_COLORS: dict[str, tuple[int, int, int]] = {
    "MISSING_OBJECT": (255, 55, 75),
    "CLASS_CONFUSION": (255, 165, 35),
    "BOUNDARY_MISMATCH": (255, 215, 45),
    "OCCLUSION_CONFLICT": (195, 95, 255),
    "TRUNCATION_CONFLICT": (165, 130, 255),
    "DUPLICATE_BOX": (255, 95, 195),
    "PERSPECTIVE_OUTLIER": (255, 110, 65),
    "GHOST_BOX": (255, 80, 140),
}


def _compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


@lru_cache(maxsize=16)
def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for font_name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _mean_luminance(img: Image.Image) -> float:
    return float(ImageStat.Stat(img.convert("L")).mean[0])


def _auto_brighten_dark_image(img: Image.Image, threshold: float = 85.0) -> tuple[Image.Image, bool]:
    """Lift gamma and contrast gently on dark/night images without washing out daytime frames."""
    rgb_img = img.convert("RGB")
    lum = _mean_luminance(rgb_img)
    if lum >= threshold:
        return rgb_img, False
    gamma = 0.55 if lum < 45.0 else 0.68
    lut = [min(255, max(0, int(round(((i / 255.0) ** gamma) * 255.0)))) for i in range(256)]
    bright = rgb_img.point(lut * 3)
    bright = ImageEnhance.Contrast(bright).enhance(1.12)
    return bright, True


def _load_frame_image(frame: FrameRecord, auto_brighten: bool = False) -> tuple[Image.Image, bool]:
    if frame.image_path and Path(frame.image_path).exists():
        base_img = Image.open(frame.image_path).convert("RGB")
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_img = Path(tmp_dir) / "preview.jpg"
            render_driving_scene_image(frame, tmp_img)
            base_img = Image.open(tmp_img).convert("RGB")
    if auto_brighten:
        return _auto_brighten_dark_image(base_img)
    return base_img, False


def _find_matching_prediction(
    frame: FrameRecord,
    target_bbox: list[float],
    target_class: str | None = None,
) -> ModelPrediction | None:
    """Find best AI prediction overlapping target_bbox (preferring target_class when specified)."""
    if not frame.predictions:
        return None
    if target_class:
        best_cls_pred: ModelPrediction | None = None
        best_cls_score = 0.0
        for pred in frame.predictions:
            if pred.category != target_class:
                continue
            iou = _compute_iou(target_bbox, pred.bbox)
            if iou >= 0.25:
                score = iou * (0.4 + 0.6 * float(pred.confidence))
                if score > best_cls_score:
                    best_cls_score = score
                    best_cls_pred = pred
        if best_cls_pred is not None:
            return best_cls_pred

    best_pred: ModelPrediction | None = None
    best_score = 0.0
    for pred in frame.predictions:
        iou = _compute_iou(target_bbox, pred.bbox)
        if iou >= 0.20:
            score = iou * (0.4 + 0.6 * float(pred.confidence))
            if score > best_score:
                best_score = score
                best_pred = pred
    if best_pred is not None:
        return best_pred

    # Fallback: allow IoU >= 0.15 if target_class or shifted box still weakly overlaps
    best_weak: ModelPrediction | None = None
    best_weak_score = 0.0
    for pred in frame.predictions:
        iou = _compute_iou(target_bbox, pred.bbox)
        if iou >= 0.15:
            score = iou * (0.4 + 0.6 * float(pred.confidence))
            if score > best_weak_score:
                best_weak_score = score
                best_weak = pred
    return best_weak


def _find_annotation_by_id(frame: FrameRecord, ann_id: int | None) -> BBoxAnnotation | None:
    if ann_id is None:
        return None
    for ann in frame.annotations:
        if ann.ann_id == ann_id:
            return ann
    return None


def _draw_label_pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    bg_rgba: tuple[int, int, int, int],
    fg_rgba: tuple[int, int, int, int],
    img_w: int,
    img_h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    tb = draw.textbbox((0, 0), text, font=font)
    tw = max(12, tb[2] - tb[0])
    th = max(10, tb[3] - tb[1])
    pad_x = 5
    pad_y = 2
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2

    px1 = max(0.0, min(float(max(0, img_w - box_w)), float(x)))
    py1 = max(0.0, min(float(max(0, img_h - box_h)), float(y)))
    px2 = min(float(img_w), px1 + box_w)
    py2 = min(float(img_h), py1 + box_h)

    draw.rounded_rectangle([px1, py1, px2, py2], radius=3, fill=bg_rgba)
    draw.text((px1 + pad_x - tb[0], py1 + pad_y - tb[1]), text, fill=fg_rgba, font=font)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    bbox: list[float],
    color: tuple[int, int, int, int],
    width: int = 3,
    dash_len: int = 12,
) -> None:
    x1, y1, x2, y2 = bbox
    if x2 <= x1 or y2 <= y1:
        return
    step = max(2, dash_len * 2)
    for start in range(int(x1), int(x2), step):
        end = min(int(x2), start + dash_len)
        draw.line([(start, y1), (end, y1)], fill=color, width=width)
        draw.line([(start, y2), (end, y2)], fill=color, width=width)
    for start in range(int(y1), int(y2), step):
        end = min(int(y2), start + dash_len)
        draw.line([(x1, start), (x1, end)], fill=color, width=width)
        draw.line([(x2, start), (x2, end)], fill=color, width=width)


def _human_tag(ann: BBoxAnnotation) -> str:
    flags: list[str] = []
    if ann.occluded:
        flags.append("occ")
    if ann.truncated:
        flags.append("trc")
    flag_str = f" [{','.join(flags)}]" if flags else ""
    return f"#{ann.ann_id} {ann.category}{flag_str}"


def _draw_suspect_overlays(
    draw: ImageDraw.ImageDraw,
    suspect_boxes: list[SuspectRegion],
    img_w: int,
    img_h: int,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    for idx, sr in enumerate(suspect_boxes, start=1):
        if sr.bbox_hint is None:
            continue
        x1, y1, x2, y2 = sr.bbox_hint
        rgb = ISSUE_COLORS.get(sr.issue_type, (255, 80, 80))
        rgba = (rgb[0], rgb[1], rgb[2], 255)

        if sr.issue_type == "MISSING_OBJECT":
            _draw_dashed_rect(draw, [x1 - 2, y1 - 2, x2 + 2, y2 + 2], color=rgba, width=3)
            badge = f"[!{idx}] NGHI SOT: {sr.target_class}"
        else:
            draw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=rgba, width=3)
            ann_str = f"#{sr.annotation_id} " if sr.annotation_id is not None else ""
            badge = f"[!{idx}] {ann_str}{sr.issue_type}"

        by1 = y2 + 3.0 if y2 + 22.0 <= img_h else max(0.0, y1 - 20.0)
        _draw_label_pill(
            draw,
            x=x1,
            y=by1,
            text=badge,
            bg_rgba=(rgb[0], rgb[1], rgb[2], 235),
            fg_rgba=(15, 15, 20, 255),
            img_w=img_w,
            img_h=img_h,
            font=font,
        )


def render_spotlight_overlay(
    frame: FrameRecord,
    result: RankedFrameResult,
    enable_spotlight: bool = True,
    show_human_boxes: bool = True,
    show_all_labels: bool = False,
    auto_brighten: bool = False,
) -> Image.Image:
    """Render annotated frame with adaptive Spotlight dimming and decluttered labels."""
    rgb_img, _ = _load_frame_image(frame, auto_brighten=auto_brighten)
    mean_lum = _mean_luminance(rgb_img)
    base_img = rgb_img.convert("RGBA")

    w, h = base_img.size
    font = _load_font(12)
    suspect_boxes = [r for r in result.reasons if r.bbox_hint is not None]

    # Dim non-suspect background gently when Spotlight mode is enabled
    if enable_spotlight and suspect_boxes:
        dim_alpha = 45 if mean_lum < 65.0 else 105
        mask_layer = Image.new("RGBA", (w, h), (10, 14, 24, dim_alpha))
        mask_draw = ImageDraw.Draw(mask_layer, "RGBA")
        pad = 24
        for sr in suspect_boxes:
            bx = sr.bbox_hint
            if bx is None:
                continue
            sx1 = max(0, int(bx[0]) - pad)
            sy1 = max(0, int(bx[1]) - pad)
            sx2 = min(w, int(bx[2]) + pad)
            sy2 = min(h, int(bx[3]) + pad)
            mask_draw.rounded_rectangle([sx1, sy1, sx2, sy2], radius=10, fill=(0, 0, 0, 0))
        base_img = Image.alpha_composite(base_img, mask_layer)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")

    # 1. Draw human annotations cleanly without text-pill clutter unless show_all_labels=True
    if show_human_boxes:
        suspect_ann_ids = {r.annotation_id for r in suspect_boxes if r.annotation_id is not None}
        for ann in frame.annotations:
            x1, y1, x2, y2 = ann.bbox
            is_flagged = ann.ann_id in suspect_ann_ids
            if is_flagged:
                draw.rectangle([x1, y1, x2, y2], outline=(255, 195, 65, 225), width=2)
                if show_all_labels:
                    _draw_label_pill(
                        draw,
                        x=x1,
                        y=max(0.0, y1 - 18.0),
                        text=_human_tag(ann),
                        bg_rgba=(22, 30, 46, 200),
                        fg_rgba=(255, 225, 140, 250),
                        img_w=w,
                        img_h=h,
                        font=font,
                    )
            else:
                draw.rectangle([x1, y1, x2, y2], outline=(75, 215, 250, 130), width=1)
                if show_all_labels:
                    _draw_label_pill(
                        draw,
                        x=x1,
                        y=max(0.0, y1 - 18.0),
                        text=_human_tag(ann),
                        bg_rgba=(16, 24, 38, 185),
                        fg_rgba=(215, 240, 255, 235),
                        img_w=w,
                        img_h=h,
                        font=font,
                    )

    # 2. Draw vivid Spotlight alerts on suspect regions
    _draw_suspect_overlays(draw, suspect_boxes, img_w=w, img_h=h, font=font)

    return Image.alpha_composite(base_img, overlay).convert("RGB")


def render_side_by_side_full(
    frame: FrameRecord,
    result: RankedFrameResult,
    show_all_labels: bool = False,
    auto_brighten: bool = False,
) -> tuple[Image.Image, Image.Image]:
    """Render full-frame side-by-side comparison: Left=Human Labels, Right=AI & Suspect Alerts."""
    rgb_img, _ = _load_frame_image(frame, auto_brighten=auto_brighten)
    w, h = rgb_img.size
    font = _load_font(12)
    suspect_boxes = [r for r in result.reasons if r.bbox_hint is not None]
    suspect_ann_ids = {r.annotation_id for r in suspect_boxes if r.annotation_id is not None}

    # Left: Human Input
    left_base = rgb_img.convert("RGBA")
    left_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    left_draw = ImageDraw.Draw(left_ov, "RGBA")
    for ann in frame.annotations:
        x1, y1, x2, y2 = ann.bbox
        is_flagged = ann.ann_id in suspect_ann_ids
        if is_flagged:
            left_draw.rectangle([x1, y1, x2, y2], outline=(255, 195, 55, 245), width=3)
            _draw_label_pill(
                left_draw,
                x=x1,
                y=max(0.0, y1 - 18.0),
                text=_human_tag(ann),
                bg_rgba=(25, 22, 12, 220),
                fg_rgba=(255, 215, 100, 255),
                img_w=w,
                img_h=h,
                font=font,
            )
        else:
            left_draw.rectangle([x1, y1, x2, y2], outline=(75, 215, 250, 145), width=1)
            if show_all_labels:
                _draw_label_pill(
                    left_draw,
                    x=x1,
                    y=max(0.0, y1 - 18.0),
                    text=_human_tag(ann),
                    bg_rgba=(16, 24, 38, 185),
                    fg_rgba=(215, 240, 255, 235),
                    img_w=w,
                    img_h=h,
                    font=font,
                )
    human_img = Image.alpha_composite(left_base, left_ov).convert("RGB")

    # Right: AI Detections + Suspect Highlights
    right_base = rgb_img.convert("RGBA")
    right_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    right_draw = ImageDraw.Draw(right_ov, "RGBA")
    for pred in frame.predictions:
        if pred.confidence < 0.45:
            continue
        px1, py1, px2, py2 = pred.bbox
        right_draw.rectangle([px1, py1, px2, py2], outline=(60, 230, 140, 150), width=1)
        if show_all_labels:
            _draw_label_pill(
                right_draw,
                x=px1,
                y=max(0.0, py1 - 18.0),
                text=f"AI {pred.category} {pred.confidence:.0%}",
                bg_rgba=(10, 35, 22, 190),
                fg_rgba=(160, 255, 200, 240),
                img_w=w,
                img_h=h,
                font=font,
            )

    # Highlight matched AI / human pairs for suspect items
    for sr in suspect_boxes:
        if sr.bbox_hint is None:
            continue
        ann = _find_annotation_by_id(frame, sr.annotation_id)
        ref_bbox = ann.bbox if ann is not None else sr.bbox_hint
        pred = _find_matching_prediction(frame, ref_bbox, target_class=sr.target_class or None)
        if sr.issue_type == "BOUNDARY_MISMATCH":
            if ann is not None:
                _draw_dashed_rect(right_draw, ann.bbox, color=(75, 225, 255, 225), width=2, dash_len=8)
            if pred is not None:
                px1, py1, px2, py2 = pred.bbox
                right_draw.rectangle([px1, py1, px2, py2], outline=(60, 240, 140, 245), width=3)
        elif sr.issue_type == "CLASS_CONFUSION" and pred is not None:
            px1, py1, px2, py2 = pred.bbox
            right_draw.rectangle([px1, py1, px2, py2], outline=(60, 240, 140, 245), width=3)
            _draw_label_pill(
                right_draw,
                x=px1,
                y=max(0.0, py1 - 19.0),
                text=f"AI: {pred.category} ({pred.confidence:.0%})",
                bg_rgba=(12, 48, 28, 225),
                fg_rgba=(175, 255, 210, 255),
                img_w=w,
                img_h=h,
                font=font,
            )

    _draw_suspect_overlays(right_draw, suspect_boxes, img_w=w, img_h=h, font=font)
    ai_img = Image.alpha_composite(right_base, right_ov).convert("RGB")
    return human_img, ai_img


def _compute_zoom_crop_box(
    boxes: list[list[float]],
    img_w: int,
    img_h: int,
) -> list[int]:
    ux1 = min(b[0] for b in boxes)
    uy1 = min(b[1] for b in boxes)
    ux2 = max(b[2] for b in boxes)
    uy2 = max(b[3] for b in boxes)

    uw = max(8.0, ux2 - ux1)
    uh = max(8.0, uy2 - uy1)
    pad = max(55.0, 0.95 * max(uw, uh))

    cx1 = max(0.0, ux1 - pad)
    cy1 = max(0.0, uy1 - pad)
    cx2 = min(float(img_w), ux2 + pad)
    cy2 = min(float(img_h), uy2 + pad)

    min_w = min(float(img_w), 220.0)
    min_h = min(float(img_h), 155.0)
    cur_w = cx2 - cx1
    cur_h = cy2 - cy1
    if cur_w < min_w:
        extra = (min_w - cur_w) * 0.5
        cx1 = max(0.0, cx1 - extra)
        cx2 = min(float(img_w), cx2 + extra)
        if cx2 - cx1 < min_w:
            if cx1 <= 0.0:
                cx2 = min(float(img_w), min_w)
            else:
                cx1 = max(0.0, float(img_w) - min_w)
    if cur_h < min_h:
        extra = (min_h - cur_h) * 0.5
        cy1 = max(0.0, cy1 - extra)
        cy2 = min(float(img_h), cy2 + extra)
        if cy2 - cy1 < min_h:
            if cy1 <= 0.0:
                cy2 = min(float(img_h), min_h)
            else:
                cy1 = max(0.0, float(img_h) - min_h)

    ix1 = max(0, int(round(cx1)))
    iy1 = max(0, int(round(cy1)))
    ix2 = min(img_w, max(ix1 + 1, int(round(cx2))))
    iy2 = min(img_h, max(iy1 + 1, int(round(cy2))))
    return [ix1, iy1, ix2, iy2]


def _crop_and_fit(
    img_rgb: Image.Image,
    crop_rect: list[int],
    panel_size: tuple[int, int],
) -> tuple[Image.Image, float, float, float, int, int]:
    cx1, cy1, cx2, cy2 = crop_rect
    pw, ph = panel_size
    cropped = img_rgb.crop((cx1, cy1, cx2, cy2))
    cw, ch = cropped.size
    scale = min(pw / max(1, cw), ph / max(1, ch))
    rw = max(1, int(round(cw * scale)))
    rh = max(1, int(round(ch * scale)))
    resized = cropped.resize((rw, rh), Image.Resampling.LANCZOS).convert("RGBA")

    canvas = Image.new("RGBA", (pw, ph), (18, 22, 30, 255))
    off_x = (pw - rw) // 2
    off_y = (ph - rh) // 2
    canvas.paste(resized, (off_x, off_y))
    return canvas, float(scale), float(off_x), float(off_y), rw, rh


def _map_box_to_panel(
    bbox: list[float],
    crop_rect: list[int],
    scale: float,
    off_x: float,
    off_y: float,
) -> list[float]:
    cx1, cy1, _, _ = crop_rect
    return [
        (bbox[0] - cx1) * scale + off_x,
        (bbox[1] - cy1) * scale + off_y,
        (bbox[2] - cx1) * scale + off_x,
        (bbox[3] - cy1) * scale + off_y,
    ]


def render_issue_zoom_comparison(
    frame: FrameRecord,
    reason: SuspectRegion,
    idx: int,
    auto_brighten: bool = True,
    panel_size: tuple[int, int] = (360, 250),
) -> dict[str, Any]:
    """Render 3 crisp zoomed-in panels (Raw | Human | AI Comparison) for a suspect region."""
    rgb_img, was_brightened = _load_frame_image(frame, auto_brighten=auto_brighten)
    w, h = rgb_img.size
    pw, ph = panel_size
    font = _load_font(12)

    ann = _find_annotation_by_id(frame, reason.annotation_id)
    hint_box = reason.bbox_hint or (ann.bbox if ann is not None else [0.0, 0.0, float(w), float(h)])
    ref_bbox = ann.bbox if ann is not None else hint_box
    preferred_cls = reason.target_class if reason.target_class else None
    matched_pred = _find_matching_prediction(frame, ref_bbox, target_class=preferred_cls)

    boxes_for_union: list[list[float]] = [hint_box]
    if ann is not None:
        boxes_for_union.append(ann.bbox)
    if matched_pred is not None:
        boxes_for_union.append(matched_pred.bbox)

    crop_rect = _compute_zoom_crop_box(boxes_for_union, img_w=w, img_h=h)
    cx1, cy1, cx2, cy2 = crop_rect

    # Panel 1: Raw crop without any boxes obscuring pixels
    raw_canvas, scale, off_x, off_y, rw, rh = _crop_and_fit(rgb_img, crop_rect, panel_size)
    raw_crop = raw_canvas.convert("RGB")

    # Panel 2: Human label crop
    human_canvas = raw_canvas.copy()
    h_ov = Image.new("RGBA", panel_size, (0, 0, 0, 0))
    h_draw = ImageDraw.Draw(h_ov, "RGBA")
    if reason.issue_type == "MISSING_OBJECT" and ann is None:
        _draw_dashed_rect(
            h_draw,
            _map_box_to_panel(hint_box, crop_rect, scale, off_x, off_y),
            color=(255, 90, 105, 130),
            width=2,
            dash_len=8,
        )
        _draw_label_pill(
            h_draw,
            x=off_x + 6.0,
            y=off_y + 6.0,
            text="Chưa có box người gán",
            bg_rgba=(120, 24, 34, 225),
            fg_rgba=(255, 230, 230, 255),
            img_w=pw,
            img_h=ph,
            font=font,
        )
        human_caption = f"Không có nhãn (AI nghi sót `{reason.target_class or 'object'}`)"
    elif ann is not None:
        hb = _map_box_to_panel(ann.bbox, crop_rect, scale, off_x, off_y)
        h_draw.rectangle(hb, outline=(75, 220, 255, 245), width=3)
        tag = _human_tag(ann)
        _draw_label_pill(
            h_draw,
            x=hb[0],
            y=hb[1] - 20.0 if hb[1] >= 22.0 else min(float(ph - 20), hb[3] + 3.0),
            text=tag,
            bg_rgba=(14, 34, 52, 230),
            fg_rgba=(175, 240, 255, 255),
            img_w=pw,
            img_h=ph,
            font=font,
        )
        human_caption = f"{tag} ({ann.width:.0f}x{ann.height:.0f}px)"
    else:
        hb = _map_box_to_panel(hint_box, crop_rect, scale, off_x, off_y)
        h_draw.rectangle(hb, outline=(255, 195, 65, 240), width=3)
        human_caption = f"Vùng nghi ngờ #{reason.annotation_id or idx}"
    human_crop = Image.alpha_composite(human_canvas, h_ov).convert("RGB")

    # Panel 3: AI & comparison evidence crop
    ai_canvas = raw_canvas.copy()
    a_ov = Image.new("RGBA", panel_size, (0, 0, 0, 0))
    a_draw = ImageDraw.Draw(a_ov, "RGBA")
    ai_caption = "Không có box AI đối chiếu"

    if reason.issue_type == "BOUNDARY_MISMATCH":
        if ann is not None:
            hb = _map_box_to_panel(ann.bbox, crop_rect, scale, off_x, off_y)
            _draw_dashed_rect(a_draw, hb, color=(75, 225, 255, 235), width=2, dash_len=7)
        if matched_pred is not None:
            pb = _map_box_to_panel(matched_pred.bbox, crop_rect, scale, off_x, off_y)
            a_draw.rectangle(pb, outline=(60, 240, 140, 250), width=3)
            iou = _compute_iou(ref_bbox, matched_pred.bbox)
            badge = f"AI: {matched_pred.category} {matched_pred.confidence:.0%} | IoU={iou:.2f}"
            _draw_label_pill(
                a_draw,
                x=pb[0],
                y=pb[1] - 20.0 if pb[1] >= 22.0 else min(float(ph - 20), pb[3] + 3.0),
                text=badge,
                bg_rgba=(12, 46, 28, 235),
                fg_rgba=(175, 255, 210, 255),
                img_w=pw,
                img_h=ph,
                font=font,
            )
            ai_caption = f"Xanh nét đứt: Người | Xanh lá: AI ({matched_pred.confidence:.0%}, IoU={iou:.2f})"
        else:
            ai_caption = "Không khớp được box AI tham chiếu"

    elif reason.issue_type == "CLASS_CONFUSION":
        if ann is not None:
            hb = _map_box_to_panel(ann.bbox, crop_rect, scale, off_x, off_y)
            _draw_dashed_rect(a_draw, hb, color=(75, 225, 255, 180), width=2, dash_len=6)
        if matched_pred is not None:
            pb = _map_box_to_panel(matched_pred.bbox, crop_rect, scale, off_x, off_y)
            a_draw.rectangle(pb, outline=(60, 240, 140, 255), width=3)
            badge = f"AI: {matched_pred.category} ({matched_pred.confidence:.0%})"
            _draw_label_pill(
                a_draw,
                x=pb[0],
                y=pb[1] - 20.0 if pb[1] >= 22.0 else min(float(ph - 20), pb[3] + 3.0),
                text=badge,
                bg_rgba=(12, 52, 30, 235),
                fg_rgba=(175, 255, 210, 255),
                img_w=pw,
                img_h=ph,
                font=font,
            )
            ai_caption = f"AI nhận là `{matched_pred.category}` ({matched_pred.confidence:.0%})"
        else:
            hb = _map_box_to_panel(hint_box, crop_rect, scale, off_x, off_y)
            a_draw.rectangle(hb, outline=(255, 165, 35, 245), width=3)
            ai_caption = f"Nghi đổi sang `{reason.target_class}`"

    elif reason.issue_type == "MISSING_OBJECT":
        target_box = matched_pred.bbox if matched_pred is not None else hint_box
        tb_panel = _map_box_to_panel(target_box, crop_rect, scale, off_x, off_y)
        _draw_dashed_rect(a_draw, tb_panel, color=(255, 70, 90, 255), width=3, dash_len=8)
        if matched_pred is not None:
            badge = f"AI: {matched_pred.category} ({matched_pred.confidence:.0%})"
            ai_caption = f"AI phát hiện `{matched_pred.category}` ({matched_pred.confidence:.0%})"
        else:
            badge = f"AI: {reason.target_class or 'object'}"
            ai_caption = f"AI phát hiện `{reason.target_class}`"
        _draw_label_pill(
            a_draw,
            x=tb_panel[0],
            y=tb_panel[1] - 20.0 if tb_panel[1] >= 22.0 else min(float(ph - 20), tb_panel[3] + 3.0),
            text=badge,
            bg_rgba=(125, 20, 35, 235),
            fg_rgba=(255, 230, 235, 255),
            img_w=pw,
            img_h=ph,
            font=font,
        )

    elif reason.issue_type == "TRUNCATION_CONFLICT":
        box_to_draw = ann.bbox if ann is not None else hint_box
        tb_panel = _map_box_to_panel(box_to_draw, crop_rect, scale, off_x, off_y)
        a_draw.rectangle(tb_panel, outline=(175, 130, 255, 250), width=3)
        touched: list[str] = []
        if box_to_draw[0] <= 4.0 and cx1 == 0:
            a_draw.line([(off_x + 2, off_y), (off_x + 2, off_y + rh)], fill=(255, 65, 75, 255), width=5)
            touched.append("trái")
        if box_to_draw[1] <= 4.0 and cy1 == 0:
            a_draw.line([(off_x, off_y + 2), (off_x + rw, off_y + 2)], fill=(255, 65, 75, 255), width=5)
            touched.append("trên")
        if box_to_draw[2] >= w - 4.0 and cx2 == w:
            a_draw.line([(off_x + rw - 2, off_y), (off_x + rw - 2, off_y + rh)], fill=(255, 65, 75, 255), width=5)
            touched.append("phải")
        if box_to_draw[3] >= h - 4.0 and cy2 == h:
            a_draw.line([(off_x, off_y + rh - 2), (off_x + rw, off_y + rh - 2)], fill=(255, 65, 75, 255), width=5)
            touched.append("dưới")
        edge_label = ", ".join(touched) if touched else "gần mép"
        _draw_label_pill(
            a_draw,
            x=off_x + 6.0,
            y=off_y + 6.0,
            text=f"Cắt mép ảnh ({edge_label})",
            bg_rgba=(95, 30, 145, 230),
            fg_rgba=(245, 230, 255, 255),
            img_w=pw,
            img_h=ph,
            font=font,
        )
        ai_caption = f"Vạch đỏ: mép ảnh bị chạm ({edge_label})"

    elif reason.issue_type in {"OCCLUSION_CONFLICT", "DUPLICATE_BOX"}:
        box_to_draw = ann.bbox if ann is not None else hint_box
        tb_panel = _map_box_to_panel(box_to_draw, crop_rect, scale, off_x, off_y)
        n_neighbors = 0
        for other in frame.annotations:
            if ann is not None and other.ann_id == ann.ann_id:
                continue
            ix1 = max(box_to_draw[0], other.bbox[0])
            iy1 = max(box_to_draw[1], other.bbox[1])
            ix2 = min(box_to_draw[2], other.bbox[2])
            iy2 = min(box_to_draw[3], other.bbox[3])
            if ix2 > ix1 and iy2 > iy1:
                n_neighbors += 1
                ob = _map_box_to_panel(other.bbox, crop_rect, scale, off_x, off_y)
                _draw_dashed_rect(a_draw, ob, color=(255, 215, 60, 225), width=2, dash_len=6)
        a_draw.rectangle(tb_panel, outline=(210, 100, 255, 255), width=3)
        if n_neighbors > 0:
            ai_caption = f"Vàng nét đứt: {n_neighbors} box chồng/che lân cận"
        elif matched_pred is not None:
            pb = _map_box_to_panel(matched_pred.bbox, crop_rect, scale, off_x, off_y)
            _draw_dashed_rect(a_draw, pb, color=(60, 240, 140, 225), width=2, dash_len=6)
            ai_caption = f"AI: {matched_pred.category} ({matched_pred.confidence:.0%})"
        else:
            ai_caption = "MobileSAM / hình học phát hiện che khuất"

    else:
        tb_panel = _map_box_to_panel(hint_box, crop_rect, scale, off_x, off_y)
        rgb = ISSUE_COLORS.get(reason.issue_type, (255, 110, 65))
        a_draw.rectangle(tb_panel, outline=(rgb[0], rgb[1], rgb[2], 255), width=3)
        if matched_pred is not None:
            pb = _map_box_to_panel(matched_pred.bbox, crop_rect, scale, off_x, off_y)
            _draw_dashed_rect(a_draw, pb, color=(60, 240, 140, 225), width=2, dash_len=6)
            ai_caption = f"AI: {matched_pred.category} ({matched_pred.confidence:.0%})"
        else:
            ai_caption = f"Cảnh báo hình học ({reason.issue_type})"

    ai_crop = Image.alpha_composite(ai_canvas, a_ov).convert("RGB")
    return {
        "raw_crop": raw_crop,
        "human_crop": human_crop,
        "ai_crop": ai_crop,
        "human_caption": human_caption,
        "ai_caption": ai_caption,
        "was_brightened": was_brightened,
        "crop_box": crop_rect,
    }


def render_gt_error_crop(
    frame: FrameRecord,
    gt_err: dict[str, Any],
    auto_brighten: bool = True,
    panel_size: tuple[int, int] = (320, 220),
) -> tuple[Image.Image, Image.Image] | None:
    """Render a 2-panel zoomed crop (Raw | Ground Truth Injected Error) for audit mode."""
    bbox = gt_err.get("bbox")
    if not bbox or len(bbox) != 4:
        return None
    gt_bbox = [float(v) for v in bbox]
    rgb_img, _ = _load_frame_image(frame, auto_brighten=auto_brighten)
    w, h = rgb_img.size
    pw, ph = panel_size
    font = _load_font(12)

    crop_rect = _compute_zoom_crop_box([gt_bbox], img_w=w, img_h=h)
    raw_canvas, scale, off_x, off_y, _, _ = _crop_and_fit(rgb_img, crop_rect, panel_size)
    raw_crop = raw_canvas.convert("RGB")

    gt_canvas = raw_canvas.copy()
    g_ov = Image.new("RGBA", panel_size, (0, 0, 0, 0))
    g_draw = ImageDraw.Draw(g_ov, "RGBA")
    gb = _map_box_to_panel(gt_bbox, crop_rect, scale, off_x, off_y)
    g_draw.rectangle(gb, outline=(255, 65, 195, 255), width=3)

    err_type = str(gt_err.get("type", "ERROR"))
    if gt_err.get("from_category") and gt_err.get("to_category"):
        tag = f"GT: {gt_err['from_category']} -> {gt_err['to_category']}"
    else:
        cat = gt_err.get("category") or ""
        tag = f"GT {err_type}" + (f" ({cat})" if cat else "")

    _draw_label_pill(
        g_draw,
        x=gb[0],
        y=gb[1] - 20.0 if gb[1] >= 22.0 else min(float(ph - 20), gb[3] + 3.0),
        text=tag,
        bg_rgba=(115, 18, 85, 235),
        fg_rgba=(255, 225, 245, 255),
        img_w=pw,
        img_h=ph,
        font=font,
    )
    gt_crop = Image.alpha_composite(gt_canvas, g_ov).convert("RGB")
    return raw_crop, gt_crop
