import { CheckCircle2, Filter, ShieldAlert, Target } from "lucide-react";
import type { WorkspaceSummary } from "../../types/qc";

export function KpiStrip({
  summary,
  activeDetectorsCount,
  lastActionNote,
}: {
  summary: WorkspaceSummary | null;
  activeDetectorsCount: number;
  lastActionNote: string;
}) {
  if (!summary) {
    return (
      <section className="grid grid-cols-2 xl:grid-cols-4 gap-3 px-4 pt-3">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-20 rounded-lg border border-border bg-card animate-pulse" />
        ))}
      </section>
    );
  }

  const stop = summary.slice.stop_summary;
  const gt = summary.slice.ground_truth_metrics;
  const capturePct = gt ? gt.recall_pct : stop.estimated_error_capture_pct;
  const subCapture = gt
    ? `${gt.lift.toFixed(2)}x lift · Safety Recall ${gt.safety_recall_pct}%`
    : `Smart Stop @ #${stop.recommended_stop_rank} (${stop.recommended_stop_pct}%)`;

  const avgDet20 =
    summary.detector_audit.reduce((acc, r) => acc + r.captured_at_20_pct, 0) /
    Math.max(1, summary.detector_audit.length);

  return (
    <section className="grid grid-cols-2 xl:grid-cols-4 gap-3 px-4 pt-3">
      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>Active Review Slice</span>
          <Filter className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {summary.slice.frames_in_slice.toLocaleString()} / {summary.dataset.total_frames.toLocaleString()}
        </div>
        <div className="text-xs text-muted-foreground tabular-nums mt-0.5">
          Est. {stop.estimated_time_saved_pct}% QA time saved ({stop.spotlight_budget_minutes}m vs {stop.baseline_100pct_manual_minutes}m)
        </div>
      </div>

      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{gt ? "Ground-Truth Recall@K" : "Expected Defect Capture"}</span>
          <Target className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {capturePct.toFixed(1)}% defects caught
        </div>
        <div className="text-xs text-muted-foreground tabular-nums mt-0.5">{subCapture}</div>
      </div>

      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>12 Defect Detectors</span>
          <ShieldAlert className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {activeDetectorsCount === 0 ? "All 12 active" : `${activeDetectorsCount} / 12 filtered`}
        </div>
        <div className="text-xs text-muted-foreground tabular-nums mt-0.5">
          Mean capture @ Top 20%: {avgDet20.toFixed(1)}%
        </div>
      </div>

      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>Live Edits &amp; Active Learning</span>
          <CheckCircle2 className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {summary.progress.edited_frames_count} edited · {summary.progress.decisions_count} AL votes
        </div>
        <div className="text-xs text-muted-foreground truncate mt-0.5" title={lastActionNote}>
          {lastActionNote}
        </div>
      </div>
    </section>
  );
}
