"""Axis-aligned box primitives shared by the signals and the error simulator.

Boxes are ``[x1, y1, x2, y2]`` in pixels.
"""

from __future__ import annotations


def box_area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(box_a: list[float], box_b: list[float]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    inter = intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = box_area(box_a) + box_area(box_b) - inter
    return inter / max(union, 1e-6)
