import { CheckCircle2, Filter, ShieldAlert, Target } from "lucide-react";
import type { WorkspaceSummary } from "../../types/qc";
import { useI18n } from "../../i18n";

export function KpiStrip({
  summary,
  activeDetectorsCount,
  lastActionNote,
}: {
  summary: WorkspaceSummary | null;
  activeDetectorsCount: number;
  lastActionNote: string;
}) {
  const { t } = useI18n();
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
    ? t("{lift}x lift · Safety Recall {pct}%", { lift: gt.lift.toFixed(2), pct: gt.safety_recall_pct })
    : t("Smart Stop @ #{rank} ({pct}%)", { rank: stop.recommended_stop_rank, pct: stop.recommended_stop_pct });

  const avgDet20 =
    summary.detector_audit.reduce((acc, r) => acc + r.captured_at_20_pct, 0) /
    Math.max(1, summary.detector_audit.length);

  return (
    <section className="grid grid-cols-2 xl:grid-cols-4 gap-3 px-4 pt-3">
      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{t("Active Review Slice")}</span>
          <Filter className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {summary.slice.frames_in_slice.toLocaleString()} / {summary.dataset.total_frames.toLocaleString()}
        </div>
        <div className="text-xs text-muted-foreground tabular-nums mt-0.5">
          {t("Est. {pct}% QA time saved ({a}m vs {b}m)", { pct: stop.estimated_time_saved_pct, a: stop.spotlight_budget_minutes, b: stop.baseline_100pct_manual_minutes })}
        </div>
      </div>

      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{gt ? t("Ground-Truth Recall@K") : t("Expected Defect Capture")}</span>
          <Target className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {t("{pct}% defects caught", { pct: capturePct.toFixed(1) })}
        </div>
        <div className="text-xs text-muted-foreground tabular-nums mt-0.5">{subCapture}</div>
      </div>

      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{t("12 Defect Detectors")}</span>
          <ShieldAlert className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {activeDetectorsCount === 0 ? t("All 12 active") : t("{n} / 12 filtered", { n: activeDetectorsCount })}
        </div>
        <div className="text-xs text-muted-foreground tabular-nums mt-0.5">
          {t("Mean capture @ Top 20%: {pct}%", { pct: avgDet20.toFixed(1) })}
        </div>
      </div>

      <div className="rounded-lg border border-border bg-card p-3.5">
        <div className="flex items-center justify-between text-xs text-muted-foreground">
          <span>{t("Live Edits & Active Learning")}</span>
          <CheckCircle2 className="w-3.5 h-3.5" strokeWidth={1.75} />
        </div>
        <div className="text-lg font-semibold tabular-nums mt-1">
          {t("{e} edited · {v} AL votes", { e: summary.progress.edited_frames_count, v: summary.progress.decisions_count })}
        </div>
        <div className="text-xs text-muted-foreground truncate mt-0.5" title={lastActionNote}>
          {lastActionNote}
        </div>
      </div>
    </section>
  );
}
