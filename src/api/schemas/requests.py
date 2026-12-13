"""Request bodies accepted by the SpotlightQC API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class BBoxItemPayload(BaseModel):
    """Single 2D bounding box annotation exchanged with the web editor."""

    ann_id: int
    category: str
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    occluded: bool = False
    truncated: bool = False


class UpdateAnnotationsRequest(BaseModel):
    """Payload for saving edited bounding boxes on a single frame and re-scoring live."""

    annotations: list[BBoxItemPayload]
    mark_frame_verified: bool = False
    budget_pct: float = 20.0


class SmartFixRequest(BaseModel):
    """Apply the suggested fix for one reason on a frame, or for all of them."""

    reason_index: int | None = None  # None applies every suggested fix on the frame
    budget_pct: float = 20.0


class FeedbackRequest(BaseModel):
    """Reviewer verdict on a frame, fed to online active learning."""

    verdict: Literal["confirmed_bug", "clean_pass", "false_alarm", "clear"]
    dismiss_pattern_key: str | None = None
    budget_pct: float = 20.0


class SwitchDatasetRequest(BaseModel):
    """Switch the active dataset."""

    dataset_id: str


class CVATConnectRequest(BaseModel):
    """Credentials for a CVAT server (token, or username and password)."""

    base_url: str = "https://app.cvat.ai"
    api_token: str = ""
    username: str = ""
    password: str = ""


class CVATPullJobRequest(CVATConnectRequest):
    """Pull the frames and labels of one CVAT job into a new dataset."""

    task_id: int
    job_id: int
    download_missing_images: bool = True


class CVATPushIssuesRequest(CVATConnectRequest):
    """Push flagged regions to a CVAT job as issues anchored on the image."""

    job_id: int
    min_risk_score: float = 45.0
    budget_pct: float = 20.0
    max_issues_per_frame: int = 3
    severities: list[str] = Field(default_factory=lambda: ["CRITICAL", "HIGH"])


class GuidelineApplyRequest(BaseModel):
    """Guideline profile to apply; ``None`` resets to the defaults in config.yaml."""

    profile: dict[str, Any] | None = None
