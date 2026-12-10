import { useEffect, useRef, useState } from "react";
import { ChevronDown, Database, Download, OctagonAlert } from "lucide-react";
import type { DatasetInfo, SliceMode, WorkspaceSummary } from "../../types/qc";
import { ZincButton } from "../ui/Primitives";

export function TopHeaderBar({
  viewTitle,
  datasets,
  activeDatasetId,
  onSwitchDataset,
  sliceMode,
  onChangeSliceMode,
  budgetPct,
  onChangeBudgetPct,
  minRiskScore,
  onChangeMinRiskScore,
  summary,
}: {
  viewTitle: string;
  datasets: DatasetInfo[];
  activeDatasetId: string;
  onSwitchDataset: (id: string) => void;
  sliceMode: SliceMode;
  onChangeSliceMode: (m: SliceMode) => void;
  budgetPct: number;
  onChangeBudgetPct: (p: number) => void;
  minRiskScore: number;
  onChangeMinRiskScore: (s: number) => void;
  summary: WorkspaceSummary | null;
}) {
  const [exportOpen, setExportOpen] = useState(false);
  const expRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const fn = (e: MouseEvent) => {
      if (expRef.current && !expRef.current.contains(e.target as Node)) setExportOpen(false);
    };
    document.addEventListener("mousedown", fn);
    return () => document.removeEventListener("mousedown", fn);
  }, []);

  const triggerExport = (fmt: string, scope: string) => {
    setExportOpen(false);
    const qs = new URLSearchParams({
      scope,
      slice_mode: sliceMode,
      budget_pct: String(budgetPct),
    });
    window.open(`/api/export/${fmt}?${qs}`, "_blank");
  };

  const stopPct = summary?.slice.stop_summary.recommended_stop_pct ?? 48.7;

  return (
    <header className="min-h-14 px-4 py-2.5 border-b border-border bg-background flex flex-wrap items-center justify-between gap-3">
      {/* Breadcrumb & Active Real Dataset Switcher */}
      <div className="flex flex-wrap items-center gap-2.5 min-w-0">
        <div className="flex items-center gap-1.5 px-2.5 h-8 rounded-md border border-border bg-card">
          <Database className="w-3.5 h-3.5 text-muted-foreground flex-shrink-0" strokeWidth={1.75} />
          <select
            value={activeDatasetId}
            onChange={(e) => onSwitchDataset(e.target.value)}
            className="bg-transparent text-xs font-medium text-foreground outline-none max-w-[260px] sm:max-w-[340px] truncate cursor-pointer"
          >
            {datasets.map((d) => (
              <option key={d.dataset_id} value={d.dataset_id} className="bg-popover text-popover-foreground">
                {d.label}
              </option>
            ))}
          </select>
        </div>
        <span className="text-muted-foreground hidden sm:inline">/</span>
        <span className="font-semibold text-[13px] truncate">{viewTitle}</span>
      </div>

      {/* Flexible Review Budget Controls & Multi-Format Export */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-2 px-2.5 h-8 rounded-md border border-border bg-card text-xs">
          <span className="text-muted-foreground">Review Slice:</span>
          <select
            value={sliceMode}
            onChange={(e) => onChangeSliceMode(e.target.value as SliceMode)}
            className="bg-transparent font-medium text-foreground outline-none cursor-pointer"
          >
            <option value="top_pct" className="bg-popover text-popover-foreground">Custom Top K%</option>
            <option value="auto_stop" className="bg-popover text-popover-foreground">Smart Auto-Stop ({stopPct}%)</option>
            <option value="min_risk" className="bg-popover text-popover-foreground">Risk Score &ge; Threshold</option>
            <option value="critical_only" className="bg-popover text-popover-foreground">CRITICAL Tier Only</option>
            <option value="all" className="bg-popover text-popover-foreground">Full Batch (100%)</option>
          </select>

          {sliceMode === "top_pct" && (
            <>
              <input
                type="range"
                min={5}
                max={100}
                step={1}
                value={budgetPct}
                onChange={(e) => onChangeBudgetPct(Number(e.target.value))}
                className="w-24 accent-primary cursor-pointer"
              />
              <span className="font-mono font-semibold tabular-nums w-24 text-right">
                Top {budgetPct}% ({summary?.slice.frames_in_slice ?? 0})
              </span>
            </>
          )}

          {sliceMode === "min_risk" && (
            <>
              <input
                type="range"
                min={10}
                max={95}
                step={5}
                value={minRiskScore}
                onChange={(e) => onChangeMinRiskScore(Number(e.target.value))}
                className="w-20 accent-primary cursor-pointer"
              />
              <span className="font-mono font-semibold tabular-nums">
                &ge;{minRiskScore} ({summary?.slice.frames_in_slice ?? 0})
              </span>
            </>
          )}
        </div>

        {sliceMode !== "auto_stop" && (
          <ZincButton
            variant="outline"
            onClick={() => onChangeSliceMode("auto_stop")}
            title="Switch to statistically safe stopping point"
          >
            <OctagonAlert className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>Auto-Stop {stopPct}%</span>
          </ZincButton>
        )}

        {/* Export Cleaned Dataset Menu */}
        <div ref={expRef} className="relative">
          <ZincButton variant="primary" onClick={() => setExportOpen((o) => !o)}>
            <Download className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>Export Dataset</span>
            <ChevronDown className="w-3.5 h-3.5" strokeWidth={1.75} />
          </ZincButton>

          {exportOpen && (
            <div className="absolute right-0 top-9 z-40 w-64 rounded-lg border border-border bg-popover text-popover-foreground shadow-xl p-1.5 text-xs space-y-1">
              <div className="px-2 py-1 text-[11px] font-medium text-muted-foreground border-b border-border">
                Full Dataset (with All In-App Fixes)
              </div>
              <button
                type="button"
                onClick={() => triggerExport("bdd100k_json", "all")}
                className="w-full text-left px-2.5 py-1.5 rounded hover:bg-accent font-medium"
              >
                BDD100K Cleaned (.json)
              </button>
              <button
                type="button"
                onClick={() => triggerExport("cvat_xml", "all")}
                className="w-full text-left px-2.5 py-1.5 rounded hover:bg-accent font-medium"
              >
                CVAT for Images 1.1 (.xml)
              </button>
              <button
                type="button"
                onClick={() => triggerExport("yolo_zip", "all")}
                className="w-full text-left px-2.5 py-1.5 rounded hover:bg-accent font-medium"
              >
                YOLO 6-Class Labels (.zip)
              </button>
              <div className="px-2 py-1 text-[11px] font-medium text-muted-foreground border-t border-b border-border">
                Active Review Slice ({summary?.slice.frames_in_slice ?? 0} frames)
              </div>
              <button
                type="button"
                onClick={() => triggerExport("triage_csv", "slice")}
                className="w-full text-left px-2.5 py-1.5 rounded hover:bg-accent font-medium"
              >
                Prioritized Triage Queue (.csv)
              </button>
              <button
                type="button"
                onClick={() => triggerExport("cvat_xml", "slice")}
                className="w-full text-left px-2.5 py-1.5 rounded hover:bg-accent font-medium"
              >
                Active Slice CVAT 1.1 (.xml)
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
