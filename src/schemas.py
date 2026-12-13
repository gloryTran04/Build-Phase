"""Core data structures and schemas for SpotlightQC (M13)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class BBoxAnnotation:
    """Single human-labeled 2D bounding box with BDD100K attributes."""

    ann_id: int
    category: str
    bbox: list[float]  # [x1, y1, x2, y2] in pixels
    occluded: bool = False
    truncated: bool = False

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class ModelPrediction:
    """Single reference detector or SAHI slice prediction."""

    pred_id: int
    category: str
    bbox: list[float]  # [x1, y1, x2, y2]
    confidence: float
    class_probs: dict[str, float] = field(default_factory=dict)
    source: str = "full"  # "full" | "sahi"

    @property
    def area(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0]) * max(0.0, self.bbox[3] - self.bbox[1])


@dataclass
class SceneAttributes:
    """Scene-level optical, environmental, and annotator telemetry metadata."""

    weather: str = "clear"
    scene: str = "city street"
    timeofday: str = "daytime"
    brightness: float = 128.0  # 0..255 mean luminance
    glare_ratio: float = 0.01  # fraction of saturated bright pixels > 245
    blur_score: float = 180.0  # Laplacian sharpness proxy (lower = blurrier)
    annotator_id: str = "ann_01"
    annotation_time_sec: float = 25.0


@dataclass
class FrameRecord:
    """Complete representation of an annotated frame to be triaged."""

    image_id: str
    cvat_frame: int
    width: int = 1280
    height: int = 720
    image_path: str | None = None
    scene_attrs: SceneAttributes = field(default_factory=SceneAttributes)
    annotations: list[BBoxAnnotation] = field(default_factory=list)
    predictions: list[ModelPrediction] = field(default_factory=list)


@dataclass
class ErrorGroundTruth:
    """Ground-truth error record for quantitative Recall@K benchmarking."""

    image_id: str
    has_error: bool
    has_safety_critical_error: bool = False
    injected_errors: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SuspectRegion:
    """Pinpointed suspect box or image region with Vietnamese (and English) explanation."""

    issue_type: str
    severity: str  # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    risk_contribution: float
    bbox_hint: list[float] | None
    annotation_id: int | None
    target_class: str
    pattern_key: str
    message_vi: str
    message_en: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RankedFrameResult:
    """Final output item in the prioritized review queue."""

    rank: int
    image_id: str
    cvat_frame: int
    risk_score: float  # 0..100
    raw_prob: float  # 0..1
    priority_tier: str  # "CRITICAL" | "HIGH" | "MEDIUM" | "LOW"
    estimated_manual_sec: float
    estimated_spotlight_sec: float
    cvat_url: str
    reasons: list[SuspectRegion] = field(default_factory=list)
    feature_dict: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "image_id": self.image_id,
            "cvat_frame": self.cvat_frame,
            "risk_score": round(self.risk_score, 2),
            "raw_prob": round(self.raw_prob, 4),
            "priority_tier": self.priority_tier,
            "estimated_manual_sec": round(self.estimated_manual_sec, 1),
            "estimated_spotlight_sec": round(self.estimated_spotlight_sec, 1),
            "cvat_url": self.cvat_url,
            "reasons": [r.to_dict() for r in self.reasons],
        }
