"""Pydantic request/response schemas for the SpotlightQC FastAPI backend."""

from __future__ import annotations

from typing import Any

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
    """Payload for applying 1-Click Smart Fix to one defect or all defects on a frame."""

    reason_index: int | None = None  # None => apply all smart fixes on the frame
    budget_pct: float = 20.0


class FeedbackRequest(BaseModel):
    """Reviewer Online Active Learning feedback payload."""

    verdict: str  # "confirmed_bug" | "clean_pass" | "false_alarm" | "clear"
    dismiss_pattern_key: str | None = None
    budget_pct: float = 20.0


class SwitchDatasetRequest(BaseModel):
    """Switch active workspace dataset."""

    dataset_id: str


class CVATConnectRequest(BaseModel):
    """Credentials to test connection and list tasks from a live CVAT instance."""

    base_url: str = "https://app.cvat.ai"
    api_token: str = ""
    username: str = ""
    password: str = ""


class CVATPullJobRequest(CVATConnectRequest):
    """Pull frames & labels from a live CVAT Task/Job into SpotlightQC."""

    task_id: int
    job_id: int
    download_missing_images: bool = True


class CVATPushIssuesRequest(CVATConnectRequest):
    """Push pinpointed SpotlightQC defect alerts to a live CVAT Job as anchored Issue pins."""

    job_id: int
    min_risk_score: float = 45.0
    budget_pct: float = 20.0
    max_issues_per_frame: int = 3
    severities: list[str] = Field(default_factory=lambda: ["CRITICAL", "HIGH"])
