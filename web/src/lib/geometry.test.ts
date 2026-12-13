import { describe, expect, it } from "vitest";
import type { ConsensusPrediction } from "../types/qc";
import { computeCropRect, findMatchingPrediction, iou, overlaps, type Box } from "./geometry";

const pred = (bbox: Box, category: string, confidence = 0.9): ConsensusPrediction => ({
  pred_id: 1,
  category,
  bbox,
  confidence,
  votes: 2,
  source: "full",
});

describe("iou", () => {
  it("is 1 for identical boxes and 0 for disjoint ones", () => {
    expect(iou([0, 0, 10, 10], [0, 0, 10, 10])).toBe(1);
    expect(iou([0, 0, 10, 10], [20, 20, 30, 30])).toBe(0);
  });

  it("matches the hand-computed value for a half overlap", () => {
    // intersection 50, union 150
    expect(iou([0, 0, 10, 10], [5, 0, 15, 10])).toBeCloseTo(1 / 3);
  });

  it("returns 0 for degenerate boxes instead of NaN", () => {
    expect(iou([5, 5, 5, 5], [5, 5, 5, 5])).toBe(0);
  });
});

describe("overlaps", () => {
  it("treats touching edges as not overlapping", () => {
    expect(overlaps([0, 0, 10, 10], [10, 0, 20, 10])).toBe(false);
    expect(overlaps([0, 0, 10, 10], [9, 9, 20, 20])).toBe(true);
  });
});

describe("findMatchingPrediction", () => {
  const target: Box = [100, 100, 200, 200];

  it("prefers the expected class over a better-overlapping other class", () => {
    const car = pred([100, 100, 200, 200], "car");
    const truck = pred([110, 110, 205, 205], "truck");
    expect(findMatchingPrediction([car, truck], target, "truck")).toBe(truck);
  });

  it("falls back to any class when the expected one is absent", () => {
    const car = pred([105, 105, 200, 200], "car");
    expect(findMatchingPrediction([car], target, "bus")).toBe(car);
  });

  it("returns null when nothing overlaps enough", () => {
    expect(findMatchingPrediction([pred([400, 400, 500, 500], "car")], target, null)).toBeNull();
  });
});

describe("computeCropRect", () => {
  it("stays inside the image and keeps a 16:10 window", () => {
    const [x1, y1, x2, y2] = computeCropRect([[600, 300, 640, 340]], 1280, 720);
    expect(x1).toBeGreaterThanOrEqual(0);
    expect(y1).toBeGreaterThanOrEqual(0);
    expect(x2).toBeLessThanOrEqual(1280);
    expect(y2).toBeLessThanOrEqual(720);
    expect((x2 - x1) / (y2 - y1)).toBeCloseTo(1.6, 5);
  });

  it("contains every evidence box", () => {
    const boxes: Box[] = [
      [10, 20, 60, 80],
      [1200, 650, 1270, 715],
    ];
    const [x1, y1, x2, y2] = computeCropRect(boxes, 1280, 720);
    for (const b of boxes) {
      expect(b[0]).toBeGreaterThanOrEqual(x1);
      expect(b[1]).toBeGreaterThanOrEqual(y1);
      expect(b[2]).toBeLessThanOrEqual(x2);
      expect(b[3]).toBeLessThanOrEqual(y2);
    }
  });
});
