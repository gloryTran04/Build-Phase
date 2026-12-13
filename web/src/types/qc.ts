export type SliceMode = "top_pct" | "auto_stop" | "min_risk" | "critical_only" | "all";
export type PriorityTier = "CRITICAL" | "HIGH" | "MEDIUM" | "LOW";

export interface DatasetInfo {
  dataset_id: string;
  label: string;
  description: string;
  is_active: boolean;
  is_loaded: boolean;
  total_frames: number;
  edited_count: number;
}

export interface DetectorSpec {
  code: string;
  label: string;
  family: string;
  fix_summary: string;
}

export interface DetectorAuditRow extends DetectorSpec {
  flagged_frames: number;
  captured_at_20_pct: number;
  captured_at_30_pct: number;
  captured_at_active_pct: number;
}

export interface BudgetCurvePoint {
  budget_pct: number;
  frames: number;
  recall_pct: number;
  safety_recall_pct: number;
  precision_pct: number;
  lift: number;
  time_saved_pct: number;
  is_ground_truth: boolean;
}

export interface DomainBreakdownRow {
  domain: string;
  frames: number;
  critical_frames: number;
  mean_risk_score: number;
}

export interface SmartStoppingSummary {
  total_frames: number;
  budget_pct: number;
  frames_to_review: number;
  estimated_error_capture_pct: number;
  baseline_100pct_manual_minutes: number;
  spotlight_budget_minutes: number;
  estimated_time_saved_pct: number;
  recommended_stop_rank: number;
  recommended_stop_pct: number;
  live_recent_hit_rate: number | null;
  live_safe_to_stop: boolean;
}

export interface WorkspaceSummary {
  dataset: {
    dataset_id: string;
    label: string;
    description: string;
    total_frames: number;
    has_ground_truth: boolean;
    classes: string[];
    all_bdd100k_classes: string[];
    annotators: string[];
  };
  slice: {
    slice_mode: SliceMode;
    effective_budget_pct: number;
    frames_in_slice: number;
    stop_summary: SmartStoppingSummary;
    ground_truth_metrics: {
      recall_pct: number;
      safety_recall_pct: number;
      precision_pct: number;
      lift: number;
    } | null;
  };
  progress: {
    edited_frames_count: number;
    verified_frames_count: number;
    decisions_count: number;
    dismissed_patterns_count: number;
    active_learning: {
      n_feedback: number;
      n_confirmed_bugs: number;
      n_clean_dismissed: number;
      newly_promoted_to_budget: number;
      elapsed_ms: number;
      pattern_posteriors: Record<string, { tp: number; fp: number; posterior_precision: number; reliability_multiplier: number }>;
    };
  };
  detectors_catalog: DetectorSpec[];
  detector_audit: DetectorAuditRow[];
  budget_curve: BudgetCurvePoint[];
  domain_breakdown: DomainBreakdownRow[];
}

export interface FrameListItem {
  rank: number;
  image_id: string;
  cvat_frame: number;
  risk_score: number;
  priority_tier: PriorityTier;
  domain: string;
  weather: string;
  timeofday: string;
  annotator_id: string;
  box_count: number;
  issue_count: number;
  issue_types: string[];
  top_message_vi: string;
  top_message_en?: string;
  is_edited: boolean;
  is_verified: boolean;
  reviewer_verdict: string | null;
}

export interface PaginatedFramesResponse {
  dataset_id: string;
  effective_budget_pct: number;
  total_in_slice: number;
  total_filtered: number;
  page: number;
  page_size: number;
  items: FrameListItem[];
}

export interface BBoxAnnotation {
  ann_id: number;
  category: string;
  bbox: [number, number, number, number];
  occluded: boolean;
  truncated: boolean;
}

export interface ConsensusPrediction {
  pred_id: number;
  category: string;
  bbox: [number, number, number, number];
  confidence: number;
  votes: number;
  source: string;
}

export interface SmartFixDescriptor {
  action: "relabel" | "add_box" | "delete_box" | "set_occluded" | "set_truncated" | "snap_bbox" | "verify_frame";
  label: string;
  target_class: string;
  annotation_id: number | null;
  suggested_bbox: [number, number, number, number] | null;
}

export interface SuspectReason {
  index: number;
  issue_type: string;
  severity: PriorityTier;
  risk_contribution: number;
  bbox_hint: [number, number, number, number] | null;
  annotation_id: number | null;
  target_class: string;
  pattern_key: string;
  message_vi: string;
  message_en?: string;
  smart_fix: SmartFixDescriptor;
}

export interface FrameDetail {
  dataset_id: string;
  image_id: string;
  cvat_frame: number;
  width: number;
  height: number;
  image_url: string;
  cvat_url: string;
  rank: number;
  total_frames: number;
  risk_score: number;
  priority_tier: PriorityTier;
  domain: string;
  is_edited: boolean;
  is_verified: boolean;
  reviewer_verdict: string | null;
  has_ground_truth_error: boolean | null;
  scene_attrs: {
    weather: string;
    scene: string;
    timeofday: string;
    brightness: number;
    glare_ratio: number;
    blur_score: number;
    annotator_id: string;
    annotation_time_sec: number;
  };
  annotations: BBoxAnnotation[];
  consensus_predictions: ConsensusPrediction[];
  reasons: SuspectReason[];
}

export interface RescoreResult {
  image_id: string;
  old_risk_score: number;
  new_risk_score: number;
  old_rank: number;
  new_rank: number;
  remaining_issues: number;
  rescore_ms: number;
}

export interface PrelabelDiffRow {
  rank: number;
  image_id: string;
  cvat_frame: number;
  risk_score: number;
  priority_tier: PriorityTier;
  annotator_id: string;
  prelabel_box_count: number;
  submitted_box_count: number;
  issues: {
    issue_type: string;
    severity: PriorityTier;
    target_class: string;
    bbox_hint: [number, number, number, number] | null;
    message_vi: string;
    message_en?: string;
  }[];
}
