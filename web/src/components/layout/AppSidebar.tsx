import {
  BarChart3,
  GitCompare,
  Layers,
  Moon,
  Scan,
  Sun,
  Table2,
  UploadCloud,
} from "lucide-react";
import type { WorkspaceSummary } from "../../types/qc";

export type AppView = "editor" | "table" | "analytics" | "diff" | "cvat";

export function AppSidebar({
  activeView,
  onSelectView,
  summary,
  darkMode,
  onToggleDark,
}: {
  activeView: AppView;
  onSelectView: (v: AppView) => void;
  summary: WorkspaceSummary | null;
  darkMode: boolean;
  onToggleDark: () => void;
}) {
  const navItems: { id: AppView; label: string; icon: typeof Scan; badge?: string | number }[] = [
    {
      id: "editor",
      label: "Triage & Box Editor",
      icon: Scan,
      badge: summary?.slice.frames_in_slice,
    },
    {
      id: "table",
      label: "Queue Data Table",
      icon: Table2,
      badge: summary?.dataset.total_frames,
    },
    {
      id: "analytics",
      label: "12-Detector & ROI",
      icon: BarChart3,
      badge: "12",
    },
    {
      id: "diff",
      label: "Pre-Label Diff",
      icon: GitCompare,
    },
    {
      id: "cvat",
      label: "CVAT Sync & Upload",
      icon: UploadCloud,
    },
  ];

  return (
    <aside className="w-full lg:w-60 flex-shrink-0 border-b lg:border-b-0 lg:border-r border-border bg-card flex flex-col justify-between">
      <div>
        <div className="h-14 px-4 flex items-center justify-between border-b border-border">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-md bg-primary text-primary-foreground flex items-center justify-center">
              <Layers className="w-4 h-4" strokeWidth={2} />
            </div>
            <div>
              <div className="font-semibold text-[13px] tracking-tight leading-tight">
                SpotlightQC
              </div>
              <div className="text-xs text-muted-foreground leading-tight font-mono">
                M13 Workbench v2.0
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={onToggleDark}
            title="Toggle Zinc Light / Dark theme"
            className="w-8 h-8 rounded-md border border-border bg-background hover:bg-accent flex items-center justify-center text-foreground"
          >
            {darkMode ? (
              <Sun className="w-4 h-4" strokeWidth={1.75} />
            ) : (
              <Moon className="w-4 h-4" strokeWidth={1.75} />
            )}
          </button>
        </div>

        <nav className="p-2.5 flex lg:flex-col gap-1 overflow-x-auto">
          <div className="hidden lg:block px-2.5 py-1.5 text-xs font-medium text-muted-foreground">
            Quality Assurance
          </div>
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectView(item.id)}
                className={`flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-xs font-medium transition-colors whitespace-nowrap lg:w-full ${
                  active
                    ? "bg-muted text-foreground"
                    : "text-muted-foreground hover:text-foreground hover:bg-accent/60"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="w-4 h-4 flex-shrink-0" strokeWidth={1.75} />
                  <span>{item.label}</span>
                </span>
                {item.badge !== undefined && (
                  <span className="px-1.5 py-0.5 rounded bg-background border border-border font-mono text-[11px] tabular-nums">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {summary && (
        <div className="hidden lg:block p-3.5 border-t border-border space-y-2 text-xs">
          <div className="flex items-center justify-between text-muted-foreground">
            <span>Edited Frames</span>
            <span className="font-mono font-semibold text-foreground tabular-nums">
              {summary.progress.edited_frames_count}
            </span>
          </div>
          <div className="flex items-center justify-between text-muted-foreground">
            <span>AL Feedback</span>
            <span className="font-mono font-semibold text-foreground tabular-nums">
              {summary.progress.decisions_count} ({summary.progress.active_learning.elapsed_ms.toFixed(0)}ms)
            </span>
          </div>
          <div className="flex items-center justify-between text-muted-foreground">
            <span>Auto-Stop Rank</span>
            <span className="font-mono text-foreground tabular-nums">
              #{summary.slice.stop_summary.recommended_stop_rank} ({summary.slice.stop_summary.recommended_stop_pct}%)
            </span>
          </div>
        </div>
      )}
    </aside>
  );
}
