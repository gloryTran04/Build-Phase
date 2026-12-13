"""Response bodies returned by the SpotlightQC API.

These models document the API in ``/docs`` and validate what the routes return. Routes are
registered with ``response_model_exclude_unset=True``, so optional keys that a service does not
produce are left out of the JSON instead of being sent as ``null``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from src.guideline.profile import GuidelineProfile

PriorityTier = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
BBox = list[float]


# --- system ------------------------------------------------------------------------------------


class HealthResponse(BaseModel):
    ok: bool
    active_dataset_id: str
    total_frames: int
    edited_frames: int


class InferenceStatusResponse(BaseModel):
    enabled: bool
    model: str | None
    onnxruntime: bool
    hflip_tta: bool
    conf_thresh: float
    max_images_per_upload: int


# --- datasets and workspace summary ------------------------------------------------------------


class DatasetInfo(BaseModel):
    dataset_id: str
    label: str
    description: str
    is_active: bool
    is_loaded: bool
    total_frames: int
    edited_count: int


class DatasetListResponse(BaseModel):
    active_dataset_id: str
    datasets: list[DatasetInfo]


class SwitchDatasetResponse(BaseModel):
    ok: bool
    active_dataset_id: str
    label: str
    total_frames: int


class DatasetOverview(BaseModel):
    dataset_id: str
    label: str
    description: str
    total_frames: int
    has_ground_truth: bool
    classes: list[str]
    all_bdd100k_classes: list[str]
    annotators: list[str]


class StopSummary(BaseModel):
    """Review effort for the chosen budget and the recommended point to stop reviewing."""

    total_frames: int
    budget_pct: float
    frames_to_review: int
    estimated_error_capture_pct: float
    baseline_100pct_manual_minutes: float
    spotlight_budget_minutes: float
    estimated_time_saved_pct: float
    recommended_stop_rank: int
    recommended_stop_pct: float
    live_recent_hit_rate: float | None
    live_safe_to_stop: bool


class GroundTruthMetrics(BaseModel):
    recall_pct: float
    safety_recall_pct: float
    precision_pct: float
    lift: float


class SliceSummary(BaseModel):
    slice_mode: str
    effective_budget_pct: float
    frames_in_slice: int
    stop_summary: StopSummary
    ground_truth_metrics: GroundTruthMetrics | None


class PatternPosterior(BaseModel):
    """Beta posterior of how often one alert pattern turns out to be a real error."""

    tp: float
    fp: float
    posterior_precision: float
    reliability_multiplier: float
    mean_surprise: float | None = None


class ActiveLearningState(BaseModel):
    n_feedback: int
    n_confirmed_bugs: int
    n_clean_dismissed: int
    newly_promoted_to_budget: int
    newly_promoted_to_top20: int | None = None
    budget_pct: float | None = None
    elapsed_ms: float
    pattern_posteriors: dict[str, PatternPosterior]


class ReviewProgress(BaseModel):
    edited_frames_count: int
    verified_frames_count: int
    decisions_count: int
    dismissed_patterns_count: int
    active_learning: ActiveLearningState


class DetectorSpec(BaseModel):
    code: str
    label: str
    family: str
    fix_summary: str


class DetectorAuditRow(DetectorSpec):
    flagged_frames: int
    captured_at_20_pct: float
    captured_at_30_pct: float
    captured_at_active_pct: float


class BudgetCurvePoint(BaseModel):
    budget_pct: float
    frames: int
    recall_pct: float
    safety_recall_pct: float
    precision_pct: float
    lift: float
    time_saved_pct: float
    is_ground_truth: bool


class DomainBreakdownRow(BaseModel):
    domain: str
    frames: int
    critical_frames: int
    mean_risk_score: float


class WorkspaceSummaryResponse(BaseModel):
    dataset: DatasetOverview
    slice: SliceSummary
    progress: ReviewProgress
    detectors_catalog: list[DetectorSpec]
    detector_audit: list[DetectorAuditRow]
    budget_curve: list[BudgetCurvePoint]
    domain_breakdown: list[DomainBreakdownRow]


# --- frames ------------------------------------------------------------------------------------


class FrameListItem(BaseModel):
    rank: int
    image_id: str
    cvat_frame: int
    risk_score: float
    priority_tier: PriorityTier
    domain: str
    weather: str
    timeofday: str
    annotator_id: str
    box_count: int
    issue_count: int
    issue_types: list[str]
    top_message_vi: str
    top_message_en: str
    is_edited: bool
    is_verified: bool
    reviewer_verdict: str | None


class FrameListResponse(BaseModel):
    dataset_id: str
    effective_budget_pct: float
    total_in_slice: int
    total_filtered: int
    page: int
    page_size: int
    items: list[FrameListItem]


class Annotation(BaseModel):
    ann_id: int
    category: str
    bbox: BBox
    occluded: bool
    truncated: bool


class ConsensusPrediction(BaseModel):
    pred_id: int
    category: str
    bbox: BBox
    confidence: float
    votes: int
    source: str


class SmartFix(BaseModel):
    action: Literal["relabel", "add_box", "delete_box", "set_occluded", "set_truncated", "snap_bbox", "verify_frame"]
    label: str
    target_class: str
    annotation_id: int | None
    suggested_bbox: BBox | None


class SuspectReason(BaseModel):
    index: int
    issue_type: str
    severity: PriorityTier
    risk_contribution: float
    bbox_hint: BBox | None
    annotation_id: int | None
    target_class: str
    pattern_key: str
    message_vi: str
    message_en: str
    smart_fix: SmartFix


class SceneAttributes(BaseModel):
    weather: str
    scene: str
    timeofday: str
    brightness: float
    glare_ratio: float
    blur_score: float
    annotator_id: str
    annotation_time_sec: float


class FrameDetail(BaseModel):
    dataset_id: str
    image_id: str
    cvat_frame: int
    width: int
    height: int
    image_url: str
    cvat_url: str
    rank: int
    total_frames: int
    risk_score: float
    priority_tier: PriorityTier
    domain: str
    is_edited: bool
    is_verified: bool
    reviewer_verdict: str | None
    has_ground_truth_error: bool | None
    scene_attrs: SceneAttributes
    annotations: list[Annotation]
    consensus_predictions: list[ConsensusPrediction]
    reasons: list[SuspectReason]


class RescoreResult(BaseModel):
    image_id: str
    old_risk_score: float
    new_risk_score: float
    old_rank: int
    new_rank: int
    remaining_issues: int
    rescore_ms: float
    active_learning: ActiveLearningState


class FrameEditResponse(BaseModel):
    ok: bool
    rescore: RescoreResult
    frame: FrameDetail


class FeedbackResponse(BaseModel):
    ok: bool
    active_learning: ActiveLearningState
    frame: FrameDetail


class PrelabelIssue(BaseModel):
    issue_type: str
    severity: PriorityTier
    target_class: str
    bbox_hint: BBox | None
    message_vi: str
    message_en: str


class PrelabelDiffRow(BaseModel):
    rank: int
    image_id: str
    cvat_frame: int
    risk_score: float
    priority_tier: PriorityTier
    annotator_id: str
    prelabel_box_count: int
    submitted_box_count: int
    issues: list[PrelabelIssue]


class PrelabelDiffResponse(BaseModel):
    dataset_id: str
    total_flagged: int
    items: list[PrelabelDiffRow]


# --- batch upload ------------------------------------------------------------------------------


class UploadLiveStats(BaseModel):
    """What the live detector did for images that arrived without predictions."""

    needed: int
    detected: int
    no_image: int
    cached: int
    model: str | None
    sec_per_image: float | None


class UploadResponse(BaseModel):
    ok: bool
    dataset_id: str
    label: str
    total_frames: int
    live_stats: UploadLiveStats | None


class UploadJob(BaseModel):
    job_id: str
    filename: str
    status: Literal["parsing", "detecting", "scoring", "done", "error"]
    done: int
    total: int
    error: str | None
    dataset_id: str | None
    label: str | None
    total_frames: int
    live_stats: UploadLiveStats | None
    elapsed_sec: float | None = None


# --- guideline ---------------------------------------------------------------------------------


class GuidelineStateResponse(BaseModel):
    active: GuidelineProfile
    is_default: bool
    unmapped_fields: list[str]
    presets: dict[str, GuidelineProfile]


class GuidelineApplyResponse(GuidelineStateResponse):
    ok: bool
    dataset_id: str
    total_frames: int
    flagged_frames: int
    elapsed_sec: float


class GuidelineDocxReport(BaseModel):
    source_name: str | None
    detected_bbox_classes: list[str]
    occ_max_annotate_ratio: float | None
    min_box_px: float | None
    min_box_px_note: str | None
    check_occluded: bool
    check_truncated: bool
    trunc_edges: list[str]
    cvat_issue_types: list[str]
    ignored_sections: list[str]


class GuidelineDocxResponse(BaseModel):
    profile: GuidelineProfile
    report: GuidelineDocxReport
    unmapped_fields: list[str]


# --- CVAT --------------------------------------------------------------------------------------


class CVATTaskSummary(BaseModel):
    task_id: int
    name: str
    size: int
    job_ids: list[int]


class CVATConnectResponse(BaseModel):
    ok: bool
    url: str
    tasks: list[CVATTaskSummary]


class CVATPullResponse(BaseModel):
    ok: bool
    dataset_id: str
    total_frames: int
    existing_cvat_issues: int


class CVATPushResponse(BaseModel):
    created_count: int
    created_issue_ids: list[int]
    skipped_duplicate: int
    errors: list[str]


class ErrorResponse(BaseModel):
    detail: str
