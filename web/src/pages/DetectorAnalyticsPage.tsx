import type { WorkspaceSummary } from "../types/qc";
import { ZincButton } from "../components/ui/Primitives";
import { useI18n } from "../i18n";

export function DetectorAnalyticsPage({
  summary,
  onSelectDetectorFilter,
  onSelectBudgetPct,
}: {
  summary: WorkspaceSummary | null;
  onSelectDetectorFilter: (code: string) => void;
  onSelectBudgetPct: (pct: number) => void;
}) {
  const { t } = useI18n();
  if (!summary) return null;

  const curve = summary.budget_curve;
  const activePct = summary.slice.effective_budget_pct;
  const stopPct = summary.slice.stop_summary.recommended_stop_pct;

  // SVG Gain Curve coordinates (W=560, H=240, pad=36)
  const W = 560;
  const H = 230;
  const padL = 42;
  const padR = 18;
  const padT = 16;
  const padB = 30;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const xOf = (pct: number) => padL + (pct / 100) * plotW;
  const yOf = (rec: number) => padT + (1 - rec / 100) * plotH;

  const polyPts = [
    `${xOf(0)},${yOf(0)}`,
    ...curve.map((pt) => `${xOf(pt.budget_pct)},${yOf(pt.recall_pct)}`),
  ].join(" ");

  return (
    <div className="space-y-4">
      {/* Row 1: Cumulative Gain Curve + 4 Operational Domains Breakdown */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
        <div className="xl:col-span-7 rounded-lg border border-border bg-card p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <div className="font-semibold text-[13px]">
                {t("Multi-Budget Defect Capture Gain Curve (Flexible Top K% vs Random Audit)")}
              </div>
              <div className="text-xs text-muted-foreground">
                {t("Click any budget preset below to slice the review queue immediately.")}
              </div>
            </div>
            <span className="px-2 py-0.5 rounded border border-border bg-muted font-mono text-xs tabular-nums">
              {t("Active: Top {pct}%", { pct: activePct })}
            </span>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
            {[0, 25, 50, 75, 100].map((v) => (
              <g key={v}>
                <line
                  x1={padL}
                  y1={yOf(v)}
                  x2={W - padR}
                  y2={yOf(v)}
                  stroke="currentColor"
                  className="text-border"
                  strokeWidth={1}
                />
                <text
                  x={padL - 6}
                  y={yOf(v) + 4}
                  textAnchor="end"
                  className="fill-muted-foreground font-mono"
                  fontSize={10}
                >
                  {v}%
                </text>
              </g>
            ))}

            {/* Random Baseline Diagonal */}
            <line
              x1={xOf(0)}
              y1={yOf(0)}
              x2={xOf(100)}
              y2={yOf(100)}
              stroke="currentColor"
              className="text-muted-foreground"
              strokeWidth={1.3}
              strokeDasharray="5 4"
            />

            {/* Smart Auto-Stop Vertical Marker */}
            <line
              x1={xOf(stopPct)}
              y1={padT}
              x2={xOf(stopPct)}
              y2={H - padB}
              stroke="#f59e0b"
              strokeWidth={1.5}
              strokeDasharray="4 3"
            />
            <text
              x={Math.min(W - 90, xOf(stopPct) + 4)}
              y={padT + 12}
              fill="#f59e0b"
              fontSize={10}
              fontFamily="monospace"
            >
              {t("Auto-Stop {pct}%", { pct: stopPct })}
            </text>

            {/* Active Budget Vertical Marker */}
            <line
              x1={xOf(activePct)}
              y1={padT}
              x2={xOf(activePct)}
              y2={H - padB}
              stroke="#38bdf8"
              strokeWidth={1.8}
            />

            {/* SpotlightQC Gain Curve */}
            <polyline
              fill="none"
              stroke="currentColor"
              className="text-foreground"
              strokeWidth={2.4}
              points={polyPts}
            />
            {curve.map((pt) => (
              <circle
                key={pt.budget_pct}
                cx={xOf(pt.budget_pct)}
                cy={yOf(pt.recall_pct)}
                r={3.5}
                className="fill-primary cursor-pointer"
                onClick={() => onSelectBudgetPct(pt.budget_pct)}
              />
            ))}

            {[0, 10, 20, 30, 40, 50, 75, 100].map((bx) => (
              <text
                key={bx}
                x={xOf(bx)}
                y={H - 10}
                textAnchor="middle"
                className="fill-muted-foreground font-mono"
                fontSize={10}
              >
                {bx}%
              </text>
            ))}
          </svg>

          <div className="flex flex-wrap items-center gap-1.5 mt-2">
            {curve.map((pt) => (
              <ZincButton
                key={pt.budget_pct}
                size="xs"
                variant={Math.round(activePct) === pt.budget_pct ? "primary" : "outline"}
                onClick={() => onSelectBudgetPct(pt.budget_pct)}
              >
                <span className="font-mono tabular-nums">
                  {t("Top {pct}% ({rec}% rec)", { pct: pt.budget_pct, rec: pt.recall_pct })}
                </span>
              </ZincButton>
            ))}
          </div>
        </div>

        {/* Right: Multi-Budget Table & 4-Domain Adaptation Breakdown */}
        <div className="xl:col-span-5 space-y-3">
          <div className="rounded-lg border border-border bg-card overflow-hidden">
            <div className="px-3.5 py-2.5 border-b border-border bg-muted/30 font-semibold text-xs">
              {t("Domain-Stratified Calibration Breakdown (4 Driving Sub-Domains)")}
            </div>
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-border text-muted-foreground">
                  <th className="py-2 px-3 font-medium">{t("Operational Domain")}</th>
                  <th className="py-2 px-3 font-medium">{t("Frames")}</th>
                  <th className="py-2 px-3 font-medium">CRITICAL</th>
                  <th className="py-2 px-3 font-medium">{t("Mean Risk")}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border font-mono tabular-nums">
                {summary.domain_breakdown.map((d) => (
                  <tr key={d.domain}>
                    <td className="py-2 px-3">{d.domain}</td>
                    <td className="py-2 px-3">{d.frames}</td>
                    <td className="py-2 px-3">{d.critical_frames}</td>
                    <td className="py-2 px-3">{d.mean_risk_score.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-lg border border-border bg-card overflow-hidden">
            <div className="px-3.5 py-2.5 border-b border-border bg-muted/30 font-semibold text-xs">
              {t("Multi-Budget Review ROI Matrix")}
            </div>
            <div className="max-h-48 overflow-y-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="border-b border-border text-muted-foreground">
                    <th className="py-1.5 px-3 font-medium">{t("Slice")}</th>
                    <th className="py-1.5 px-3 font-medium">{t("Frames")}</th>
                    <th className="py-1.5 px-3 font-medium">{t("Recall")}</th>
                    <th className="py-1.5 px-3 font-medium">{t("Lift")}</th>
                    <th className="py-1.5 px-3 font-medium">{t("Saved")}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border font-mono tabular-nums">
                  {curve.map((pt) => (
                    <tr
                      key={pt.budget_pct}
                      onClick={() => onSelectBudgetPct(pt.budget_pct)}
                      className="hover:bg-accent/50 cursor-pointer"
                    >
                      <td className="py-1.5 px-3 font-semibold">{t("Top {pct}%", { pct: pt.budget_pct })}</td>
                      <td className="py-1.5 px-3">{pt.frames}</td>
                      <td className="py-1.5 px-3">{pt.recall_pct}%</td>
                      <td className="py-1.5 px-3">{pt.lift.toFixed(2)}x</td>
                      <td className="py-1.5 px-3">{pt.time_saved_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>

      {/* Row 2: Complete 12-Detector Audit Matrix */}
      <div className="rounded-lg border border-border bg-card overflow-hidden">
        <div className="px-4 py-3 border-b border-border bg-muted/30 flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="font-semibold text-[13px]">
              {t("All 12 Defect Detectors — Live Coverage & Capture Matrix")}
            </div>
            <div className="text-xs text-muted-foreground">
              {t("Click any detector row to filter the Triage Queue & Interactive Box Editor by that exact error type.")}
            </div>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-border bg-muted/20 text-muted-foreground">
                <th className="py-2.5 px-3 font-medium">{t("Detector Code")}</th>
                <th className="py-2.5 px-3 font-medium">{t("Signal Family")}</th>
                <th className="py-2.5 px-3 font-medium">{t("Flagged Frames")}</th>
                <th className="py-2.5 px-3 font-medium">{t("Capture @ Top 20%")}</th>
                <th className="py-2.5 px-3 font-medium">{t("Capture @ Top 30%")}</th>
                <th className="py-2.5 px-3 font-medium">{t("Capture @ Active ({pct}%)", { pct: activePct })}</th>
                <th className="py-2.5 px-3 font-medium">{t("Direct In-App Smart Fix")}</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-border">
              {summary.detector_audit.map((d) => (
                <tr
                  key={d.code}
                  onClick={() => onSelectDetectorFilter(d.code)}
                  className="hover:bg-accent/50 cursor-pointer transition-colors"
                >
                  <td className="py-2.5 px-3 font-mono font-semibold">{d.code}</td>
                  <td className="py-2.5 px-3 text-muted-foreground">{t(d.family)}</td>
                  <td className="py-2.5 px-3 font-mono tabular-nums">{d.flagged_frames}</td>
                  <td className="py-2.5 px-3 font-mono tabular-nums">
                    <div className="flex items-center gap-2">
                      <div className="w-20 h-2 rounded bg-muted overflow-hidden">
                        <div
                          className="h-full bg-foreground"
                          style={{ width: `${Math.min(100, d.captured_at_20_pct)}%` }}
                        />
                      </div>
                      <span>{d.captured_at_20_pct}%</span>
                    </div>
                  </td>
                  <td className="py-2.5 px-3 font-mono tabular-nums">{d.captured_at_30_pct}%</td>
                  <td className="py-2.5 px-3 font-mono font-semibold tabular-nums">
                    {d.captured_at_active_pct}%
                  </td>
                  <td className="py-2.5 px-3 text-muted-foreground">{t(d.fix_summary)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
