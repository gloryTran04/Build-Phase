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

async function apiJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
    ...init,
  });
  if (!resp.ok) {
    let errText = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      errText = data.detail || JSON.stringify(data);
    } catch {
      errText = await resp.text();
    }
    throw new Error(errText);
  }
  return resp.json() as Promise<T>;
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
