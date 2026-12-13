"""Catalogue of the 12 defect detectors shown in the web app and the team label set."""

from __future__ import annotations

ALL_12_DETECTOR_SPECS: list[dict[str, str]] = [
    {
        "code": "CLASS_CONFUSION",
        "label": "Class Confusion",
        "family": "CCCL + Multi-View Consensus",
        "fix_summary": "Relabel to consensus category",
    },
    {
        "code": "MISSING_OBJECT",
        "label": "Missing Object",
        "family": "Ensemble + SAHI Disagreement",
        "fix_summary": "Insert missing consensus box",
    },
    {
        "code": "GHOST_BOX",
        "label": "Ghost / Hallucinated Box",
        "family": "CCCL False-Positive Check",
        "fix_summary": "Delete unverified ghost box",
    },
    {
        "code": "BOUNDARY_MISMATCH",
        "label": "Tight / Loose Boundary",
        "family": "IoU & Containment Gap",
        "fix_summary": "8-Handle Drag Resize or Snap Contour",
    },
    {
        "code": "DUPLICATE_BOX",
        "label": "Duplicate Overlapping Box",
        "family": "Intra-Frame NMS Rule",
        "fix_summary": "Remove duplicate overlapping box",
    },
    {
        "code": "OCCLUSION_CONFLICT",
        "label": "Unflagged Occlusion",
        "family": "Depth Overlap Geometry",
        "fix_summary": "Toggle occluded = true",
    },
    {
        "code": "TRUNCATION_CONFLICT",
        "label": "Unflagged Border Truncation",
        "family": "Frame Border Rule",
        "fix_summary": "Toggle truncated = true",
    },
    {
        "code": "TINY_OR_INVALID_BOX",
        "label": "Degenerate / Tiny Box",
        "family": "Micro-Box Geometry Filter",
        "fix_summary": "Prune degenerate <4px box",
    },
    {
        "code": "PERSPECTIVE_OUTLIER",
        "label": "Perspective / Aspect Outlier",
        "family": "Scene Z-Score Geometry",
        "fix_summary": "Resize aspect-ratio outlier or Snap Box",
    },
    {
        "code": "RUSHED_ANNOTATION",
        "label": "Rushed Annotation Speed",
        "family": "Annotator Stopwatch Telemetry",
        "fix_summary": "Visual full-frame sign-off verification",
    },
    {
        "code": "ACCIDENTAL_DELETION",
        "label": "Accidental Pre-Label Deletion",
        "family": "Pre-Label vs Human Diff",
        "fix_summary": "Restore deleted pre-label box",
    },
    {
        "code": "RUBBER_STAMP_SUBMISSION",
        "label": "Rubber-Stamp Zero-Edit Submit",
        "family": "Pre-Label Zero-Edit Telemetry",
        "fix_summary": "Full-frame review & verification sign-off",
    },
]


DETECTOR_CODES_SET: set[str] = {d["code"] for d in ALL_12_DETECTOR_SPECS}


TEAM_6CLASS_NAMES: list[str] = [
    "car",
    "traffic sign",
    "traffic light",
    "pedestrian",
    "truck",
    "bus",
]
