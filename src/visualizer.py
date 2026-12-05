"""Spotlight visual overlay renderer highlighting suspect boxes and missing-object zones."""

from __future__ import annotations

from pathlib import Path
import tempfile

from PIL import Image, ImageDraw

from src.data.error_simulator import render_driving_scene_image
from src.schemas import FrameRecord, RankedFrameResult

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


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    bbox: list[float],
    color: tuple[int, int, int, int],
    width: int = 3,
    dash_len: int = 12,
) -> None:
    x1, y1, x2, y2 = bbox
    for start in range(int(x1), int(x2), dash_len * 2):
        end = min(int(x2), start + dash_len)
        draw.line([(start, y1), (end, y1)], fill=color, width=width)
        draw.line([(start, y2), (end, y2)], fill=color, width=width)
    for start in range(int(y1), int(y2), dash_len * 2):
        end = min(int(y2), start + dash_len)
        draw.line([(x1, start), (x1, end)], fill=color, width=width)
        draw.line([(x2, start), (x2, end)], fill=color, width=width)


def render_spotlight_overlay(
    frame: FrameRecord,
    result: RankedFrameResult,
    enable_spotlight: bool = True,
    show_human_boxes: bool = True,
) -> Image.Image:
    """Render annotated frame with optional dark vignette Spotlight on suspect regions."""
    if frame.image_path and Path(frame.image_path).exists():
        base_img = Image.open(frame.image_path).convert("RGBA")
    else:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_img = Path(tmp_dir) / "preview.jpg"
            render_driving_scene_image(frame, tmp_img)
            base_img = Image.open(tmp_img).convert("RGBA")

    w, h = base_img.size
    suspect_boxes = [r for r in result.reasons if r.bbox_hint is not None]

    # Dim non-suspect background when Spotlight mode is enabled and suspect regions exist
    if enable_spotlight and suspect_boxes:
        mask_layer = Image.new("RGBA", (w, h), (10, 14, 24, 120))
        mask_draw = ImageDraw.Draw(mask_layer, "RGBA")
        pad = 22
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

    # 1. Draw human annotations
    if show_human_boxes:
        suspect_ann_ids = {r.annotation_id for r in suspect_boxes if r.annotation_id is not None}
        for ann in frame.annotations:
            x1, y1, x2, y2 = ann.bbox
            is_flagged = ann.ann_id in suspect_ann_ids
            col = (255, 195, 65, 220) if is_flagged else (75, 215, 250, 175)
            draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
            flags = []
            if ann.occluded:
                flags.append("occ")
            if ann.truncated:
                flags.append("trc")
            flag_str = f" [{','.join(flags)}]" if flags else ""
            tag = f"#{ann.ann_id} {ann.category}{flag_str}"
            tw = max(46, len(tag) * 6 + 8)
            ty1 = max(0.0, y1 - 16.0)
            draw.rectangle([x1, ty1, x1 + tw, ty1 + 15], fill=(16, 24, 38, 190))
            draw.text((x1 + 4, ty1 + 2), tag, fill=(225, 245, 255, 245))

    # 2. Draw vivid Spotlight alerts on suspect regions
    for idx, sr in enumerate(suspect_boxes, start=1):
        if sr.bbox_hint is None:
            continue
        x1, y1, x2, y2 = sr.bbox_hint
        rgb = ISSUE_COLORS.get(sr.issue_type, (255, 80, 80))
        rgba = (rgb[0], rgb[1], rgb[2], 255)

        if sr.issue_type == "MISSING_OBJECT":
            _draw_dashed_rect(draw, [x1 - 3, y1 - 3, x2 + 3, y2 + 3], color=rgba, width=3)
            badge = f"[!{idx}] NGHI SOT: {sr.target_class}"
        else:
            draw.rectangle([x1 - 2, y1 - 2, x2 + 2, y2 + 2], outline=rgba, width=4)
            badge = f"[!{idx}] {sr.issue_type}: #{sr.annotation_id or '?'}"

        bw = max(80.0, len(badge) * 7.0 + 10.0)
        bx1 = max(0.0, min(float(w) - bw, x1))
        bx2 = min(float(w), bx1 + bw)
        by1 = min(float(h) - 18.0, y2 + 2.0)
        by1 = max(0.0, by1)
        by2 = min(float(h), by1 + 17.0)
        draw.rectangle([bx1, by1, bx2, by2], fill=(rgb[0], rgb[1], rgb[2], 235))
        draw.text((bx1 + 5.0, by1 + 2.0), badge, fill=(15, 15, 20, 255))

    return Image.alpha_composite(base_img, overlay).convert("RGB")
