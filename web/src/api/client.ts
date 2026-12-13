import type {
  BBoxAnnotation,
  DatasetInfo,
  FrameDetail,
  PaginatedFramesResponse,
  PrelabelDiffRow,
  RescoreResult,
  SliceMode,
  WorkspaceSummary,
} from "../types/qc";
import { BROWSER_BACKEND, backendFetch, downloadFromBackend, resolveImageUrls } from "../runtime/browserBackend";

export interface UploadLiveStats {
  needed: number;
  detected: number;
  no_image: number;
  cached: number;
  model: string | null;
  sec_per_image: number | null;
}

export interface UploadJob {
  job_id: string;
  filename: string;
  status: "parsing" | "detecting" | "scoring" | "done" | "error";
  done: number;
  total: number;
  error: string | null;
  dataset_id: string | null;
  label: string | null;
  total_frames: number;
  live_stats: UploadLiveStats | null;
  elapsed_sec?: number;
}

export interface InferenceStatus {
  enabled: boolean;
  model: string | null;
  onnxruntime: boolean;
  hflip_tta: boolean;
  conf_thresh: number;
  max_images_per_upload: number;
}

export interface GuidelineProfile {
  name: string;
  description: string;
  allowed_classes: string[];
  enabled_checks: Record<string, boolean>;
  min_box_px: number;
  min_box_px_by_class: Record<string, number>;
  good_boundary_iou: number;
  boundary_sym4_min: number;
  boundary_min_conf: number;
  duplicate_iou_threshold: number;
  check_occluded: boolean;
  occ_min_overlap_ratio: number;
  occ_max_annotate_ratio: number;
  occ_exempt_over_80: boolean;
  occ_ignore_same_class_vru: boolean;
  check_truncated: boolean;
  trunc_edges: string[];
  trunc_margin_px: number;
  trunc_min_span_ratio: number;
  trunc_min_border_px: number;
  trunc_ignore_elevated: boolean;
  detector_conf_floor: number;
  class_swap_margin_floor: number;
  night_conf_shift: number;
  rain_conf_shift: number;
  flag_low_visibility_context: boolean;
  scoring_weights: Record<string, number>;
}

export interface GuidelineState {
  active: GuidelineProfile;
  is_default: boolean;
  unmapped_fields: string[];
  presets: Record<string, GuidelineProfile>;
  ok?: boolean;
  flagged_frames?: number;
  total_frames?: number;
  elapsed_sec?: number;
}

export interface GuidelineDocxResult {
  profile: GuidelineProfile;
  unmapped_fields: string[];
  report: {
    source_name: string;
    detected_bbox_classes: string[];
    occ_max_annotate_ratio: number;
    min_box_px: number;
    check_occluded: boolean;
    check_truncated: boolean;
    trunc_edges: string[];
    cvat_issue_types: string[];
  };
}

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const doFetch = BROWSER_BACKEND ? backendFetch : fetch;
  const resp = await doFetch(url, {
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
    ...init,
  });
  if (!resp.ok) {
    const raw = await resp.text();
    let errText = raw || `HTTP ${resp.status}`;
    try {
      const data = JSON.parse(raw);
      errText = data.detail || raw;
    } catch {
      // not JSON: keep the raw body
    }
    throw new Error(errText);
  }
  const data = (await resp.json()) as T;
  return BROWSER_BACKEND ? resolveImageUrls(data) : data;
}

/** Open an export: a new tab against the server, or an in-browser download in the serverless build. */
export function openExport(url: string): void {
  if (!BROWSER_BACKEND) {
    window.open(url, "_blank");
    return;
  }
  downloadFromBackend(url).catch((err) => window.alert(String(err instanceof Error ? err.message : err)));
}

export const qcApi = {
  listDatasets: () =>
    apiJson<{ active_dataset_id: string; datasets: DatasetInfo[] }>("/api/datasets"),

  switchDataset: (dataset_id: string) =>
    apiJson<{ ok: boolean; active_dataset_id: string; label: string; total_frames: number }>(
      "/api/datasets/switch",
      { method: "POST", body: JSON.stringify({ dataset_id }) }
    ),

  getSummary: (params: { slice_mode: SliceMode; budget_pct: number; min_risk_score: number }) => {
    const qs = new URLSearchParams({
      slice_mode: params.slice_mode,
      budget_pct: String(params.budget_pct),
      min_risk_score: String(params.min_risk_score),
    });
    return apiJson<WorkspaceSummary>(`/api/workspace/summary?${qs}`);
  },

  listFrames: (params: {
    slice_mode: SliceMode;
    budget_pct: number;
    min_risk_score: number;
    detectors: string[];
    domain: string;
    tier: string;
    annotator: string;
    only_edited: boolean;
    search: string;
    page: number;
    page_size: number;
  }) => {
    const qs = new URLSearchParams({
      slice_mode: params.slice_mode,
      budget_pct: String(params.budget_pct),
      min_risk_score: String(params.min_risk_score),
      detectors: params.detectors.join(","),
      domain: params.domain,
      tier: params.tier,
      annotator: params.annotator,
      only_edited: String(params.only_edited),
      search: params.search,
      page: String(params.page),
      page_size: String(params.page_size),
    });
    return apiJson<PaginatedFramesResponse>(`/api/frames?${qs}`);
  },

  getFrame: (imageId: string) =>
    apiJson<FrameDetail>(`/api/frames/${encodeURIComponent(imageId)}`),

  saveAnnotations: (
    imageId: string,
    annotations: BBoxAnnotation[],
    mark_frame_verified: boolean,
    budget_pct: number
  ) =>
    apiJson<{ ok: boolean; rescore: RescoreResult; frame: FrameDetail }>(
      `/api/frames/${encodeURIComponent(imageId)}/annotations`,
      {
        method: "PUT",
        body: JSON.stringify({ annotations, mark_frame_verified, budget_pct }),
      }
    ),

  smartFix: (imageId: string, reason_index: number | null, budget_pct: number) =>
    apiJson<{ ok: boolean; rescore: RescoreResult; frame: FrameDetail }>(
      `/api/frames/${encodeURIComponent(imageId)}/smart-fix`,
      {
        method: "POST",
        body: JSON.stringify({ reason_index, budget_pct }),
      }
    ),

  resetFrame: (imageId: string, budget_pct: number) =>
    apiJson<{ ok: boolean; rescore: RescoreResult; frame: FrameDetail }>(
      `/api/frames/${encodeURIComponent(imageId)}/reset?budget_pct=${budget_pct}`,
      { method: "POST" }
    ),

  submitFeedback: (
    imageId: string,
    verdict: string,
    budget_pct: number,
    dismiss_pattern_key?: string
  ) =>
    apiJson<{ ok: boolean; frame: FrameDetail }>(
      `/api/frames/${encodeURIComponent(imageId)}/feedback`,
      {
        method: "POST",
        body: JSON.stringify({ verdict, dismiss_pattern_key: dismiss_pattern_key || null, budget_pct }),
      }
    ),

  getPrelabelDiff: () =>
    apiJson<{ dataset_id: string; total_flagged: number; items: PrelabelDiffRow[] }>(
      "/api/prelabel-diff?limit=150"
    ),

  uploadBatch: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiJson<{ ok: boolean; dataset_id: string; label: string; total_frames: number }>(
      "/api/batch/upload",
      { method: "POST", body: fd }
    );
  },

  startUploadJob: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiJson<UploadJob>("/api/batch/upload-job", { method: "POST", body: fd });
  },

  getUploadJob: (jobId: string) => apiJson<UploadJob>(`/api/batch/jobs/${encodeURIComponent(jobId)}`),

  getInferenceStatus: () => apiJson<InferenceStatus>("/api/inference/status"),

  getGuideline: () => apiJson<GuidelineState>("/api/guideline"),

  applyGuideline: (profile: GuidelineProfile | null) =>
    apiJson<GuidelineState>("/api/guideline/apply", { method: "POST", body: JSON.stringify({ profile }) }),

  parseGuidelineDocx: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return apiJson<GuidelineDocxResult>("/api/guideline/parse-docx", { method: "POST", body: fd });
  },

  cvatConnect: (payload: { base_url: string; api_token: string; username: string; password: string }) =>
    apiJson<{ ok: boolean; url: string; tasks: { task_id: number; name: string; size: number; job_ids: number[] }[] }>(
      "/api/cvat/connect",
      { method: "POST", body: JSON.stringify(payload) }
    ),

  cvatPullJob: (payload: {
    base_url: string;
    api_token: string;
    username: string;
    password: string;
    task_id: number;
    job_id: number;
    download_missing_images: boolean;
  }) =>
    apiJson<{ ok: boolean; dataset_id: string; total_frames: number; existing_cvat_issues: number }>(
      "/api/cvat/pull-job",
      { method: "POST", body: JSON.stringify(payload) }
    ),

  cvatPushIssues: (payload: {
    base_url: string;
    api_token: string;
    username: string;
    password: string;
    job_id: number;
    min_risk_score: number;
    budget_pct: number;
  }) =>
    apiJson<{ created_count: number; skipped_duplicate: number; errors: string[] }>(
      "/api/cvat/push-issues",
      { method: "POST", body: JSON.stringify(payload) }
    ),
};
