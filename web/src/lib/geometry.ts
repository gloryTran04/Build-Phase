import type { ConsensusPrediction } from "../types/qc";

/** Axis-aligned box in pixels: [x1, y1, x2, y2]. */
export type Box = [number, number, number, number];

export function iou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const ua = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const ub = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  const union = ua + ub - inter;
  return union > 0 ? inter / union : 0;
}

export function overlaps(a: Box, b: Box): boolean {
  return Math.min(a[2], b[2]) > Math.max(a[0], b[0]) && Math.min(a[3], b[3]) > Math.max(a[1], b[1]);
}

/** Best AI consensus box for a target region, preferring the expected class (tiered IoU fallback). */
export function findMatchingPrediction(
  preds: ConsensusPrediction[],
  target: Box,
  targetClass: string | null
): ConsensusPrediction | null {
  const pick = (minIou: number, cls: string | null) => {
    let best: ConsensusPrediction | null = null;
    let bestScore = 0;
    for (const p of preds) {
      if (cls && p.category !== cls) continue;
      const v = iou(target, p.bbox);
      if (v < minIou) continue;
      const score = v * (0.4 + 0.6 * p.confidence);
      if (score > bestScore) {
        bestScore = score;
        best = p;
      }
    }
    return best;
  };
  return (targetClass ? pick(0.25, targetClass) : null) ?? pick(0.2, null) ?? pick(0.15, null);
}

/** Zoom window around all evidence boxes with context padding and a minimum crop size. */
export function computeCropRect(boxes: Box[], imgW: number, imgH: number): Box {
  const ux1 = Math.min(...boxes.map((b) => b[0]));
  const uy1 = Math.min(...boxes.map((b) => b[1]));
  const ux2 = Math.max(...boxes.map((b) => b[2]));
  const uy2 = Math.max(...boxes.map((b) => b[3]));
  const pad = Math.max(55, 0.95 * Math.max(Math.max(8, ux2 - ux1), Math.max(8, uy2 - uy1)));
  let x1 = Math.max(0, ux1 - pad);
  let y1 = Math.max(0, uy1 - pad);
  const x2 = Math.min(imgW, ux2 + pad);
  const y2 = Math.min(imgH, uy2 + pad);

  // Keep the 3 panels at a stable 16:10 aspect so small objects are not stretched.
  const aspect = 1.6;
  const minW = Math.min(imgW, 220);
  let w = Math.max(minW, x2 - x1, (y2 - y1) * aspect);
  let h = Math.max(w / aspect, y2 - y1);
  w = Math.min(imgW, Math.max(w, h * aspect));
  h = Math.min(imgH, Math.max(h, w / aspect));
  const cx = 0.5 * (x1 + x2);
  const cy = 0.5 * (y1 + y2);
  x1 = Math.min(Math.max(0, cx - w / 2), imgW - w);
  y1 = Math.min(Math.max(0, cy - h / 2), imgH - h);
  return [x1, y1, x1 + w, y1 + h];
}
