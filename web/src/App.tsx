import { useCallback, useEffect, useState } from "react";
import { RotateCcw, Search } from "lucide-react";
import { qcApi } from "./api/client";
import { AppSidebar, type AppView } from "./components/layout/AppSidebar";
import { KpiStrip } from "./components/layout/KpiStrip";
import { TopHeaderBar } from "./components/layout/TopHeaderBar";
import { FacetedDetectorPopover, ZincButton } from "./components/ui/Primitives";
import { CvatSyncUploadPage } from "./pages/CvatSyncUploadPage";
import { GuidelinePage } from "./pages/GuidelinePage";
import { DetectorAnalyticsPage } from "./pages/DetectorAnalyticsPage";
import { PrelabelDiffPage } from "./pages/PrelabelDiffPage";
import { QueueDataTablePage } from "./pages/QueueDataTablePage";
import { TriageWorkstationPage } from "./pages/TriageWorkstationPage";
import { useI18n } from "./i18n";
import type {
  DatasetInfo,
  PaginatedFramesResponse,
  SliceMode,
  WorkspaceSummary,
} from "./types/qc";

export default function App() {
  const { t } = useI18n();
  const [darkMode, setDarkMode] = useState(true);
  const [activeView, setActiveView] = useState<AppView>("editor");

  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState("");
  const [summary, setSummary] = useState<WorkspaceSummary | null>(null);
  const [framesPage, setFramesPage] = useState<PaginatedFramesResponse | null>(null);
  const [selectedImageId, setSelectedImageId] = useState<string | null>(null);

  // Flexible review budget & faceted filter state
  const [sliceMode, setSliceMode] = useState<SliceMode>("top_pct");
  const [budgetPct, setBudgetPct] = useState<number>(20);
  const [minRiskScore, setMinRiskScore] = useState<number>(50);
  const [selectedDetectors, setSelectedDetectors] = useState<string[]>([]);
  const [domainFilter, setDomainFilter] = useState<string>("");
  const [tierFilter, setTierFilter] = useState<string>("");
  const [annotatorFilter, setAnnotatorFilter] = useState<string>("");
  const [onlyEdited, setOnlyEdited] = useState<boolean>(false);
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [page, setPage] = useState<number>(1);

  // null = default "ready" note, rendered in the active language
  const [lastActionNote, setLastActionNote] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  const loadDatasets = useCallback(async () => {
    const res = await qcApi.listDatasets();
    setDatasets(res.datasets);
    setActiveDatasetId(res.active_dataset_id);
  }, []);

  useEffect(() => {
    let cancelled = false;
    qcApi
      .listDatasets()
      .then((res) => {
        if (cancelled) return;
        setDatasets(res.datasets);
        setActiveDatasetId(res.active_dataset_id);
      })
      .catch((err) => console.error("Dataset list load error:", err));
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    qcApi
      .getSummary({ slice_mode: sliceMode, budget_pct: budgetPct, min_risk_score: minRiskScore })
      .then((s) => {
        if (!cancelled) setSummary(s);
      })
      .catch((err) => console.error("Summary load error:", err));
    return () => {
      cancelled = true;
    };
  }, [activeDatasetId, sliceMode, budgetPct, minRiskScore, refreshTick]);

  useEffect(() => {
    let cancelled = false;
    qcApi
      .listFrames({
        slice_mode: sliceMode,
        budget_pct: budgetPct,
        min_risk_score: minRiskScore,
        detectors: selectedDetectors,
        domain: domainFilter,
        tier: tierFilter,
        annotator: annotatorFilter,
        only_edited: onlyEdited,
        search: searchQuery,
        page,
        page_size: 40,
      })
      .then((fp) => {
        if (cancelled) return;
        setFramesPage(fp);
        setSelectedImageId((prev) => {
          if (prev && fp.items.some((i) => i.image_id === prev)) return prev;
          return fp.items[0]?.image_id ?? prev;
        });
      })
      .catch((err) => console.error("Frames load error:", err));
    return () => {
      cancelled = true;
    };
  }, [
    activeDatasetId,
    sliceMode,
    budgetPct,
    minRiskScore,
    selectedDetectors,
    domainFilter,
    tierFilter,
    annotatorFilter,
    onlyEdited,
    searchQuery,
    page,
    refreshTick,
  ]);

  const handleSwitchDataset = async (datasetId: string) => {
    setLastActionNote(t("Loading dataset '{id}'...", { id: datasetId }));
    const res = await qcApi.switchDataset(datasetId);
    setActiveDatasetId(res.active_dataset_id);
    setSelectedImageId(null);
    setAnnotatorFilter("");
    setPage(1);
    await loadDatasets();
    setLastActionNote(t("Switched to {label} ({n} frames)", { label: res.label, n: res.total_frames }));
  };

  const hasActiveFilters =
    selectedDetectors.length > 0 ||
    domainFilter !== "" ||
    tierFilter !== "" ||
    annotatorFilter !== "" ||
    onlyEdited ||
    searchQuery !== "";

  const viewTitles: Record<AppView, string> = {
    editor: t("Triage & Interactive Box Editor"),
    table: t("Prioritized Queue Data Table"),
    analytics: t("12-Detector Coverage & Multi-Budget ROI"),
    diff: t("Pre-Label vs Human Diff Inspector"),
    guideline: t("Annotation Guideline Rules"),
    cvat: t("CVAT Live Bridge & Batch Upload"),
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-background text-foreground">
      <AppSidebar
        activeView={activeView}
        onSelectView={setActiveView}
        summary={summary}
        darkMode={darkMode}
        onToggleDark={() => setDarkMode((d) => !d)}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        <TopHeaderBar
          viewTitle={viewTitles[activeView]}
          datasets={datasets}
          activeDatasetId={activeDatasetId}
          onSwitchDataset={handleSwitchDataset}
          sliceMode={sliceMode}
          onChangeSliceMode={(m) => {
            setSliceMode(m);
            setPage(1);
          }}
          budgetPct={budgetPct}
          onChangeBudgetPct={(p) => {
            setBudgetPct(p);
            setPage(1);
          }}
          minRiskScore={minRiskScore}
          onChangeMinRiskScore={(s) => {
            setMinRiskScore(s);
            setPage(1);
          }}
          summary={summary}
        />

        <KpiStrip
          summary={summary}
          activeDetectorsCount={selectedDetectors.length}
          lastActionNote={lastActionNote ?? t("Ready — 12 defect detectors & 8-handle interactive box editor active")}
        />

        {/* Faceted Filter Bar (visible on Editor & Data Table views) */}
        {(activeView === "editor" || activeView === "table") && (
          <section className="px-4 pt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-muted-foreground absolute left-2.5 top-2.5" />
                <input
                  type="text"
                  placeholder={t("Search frame ID, class, weather...")}
                  value={searchQuery}
                  onChange={(e) => {
                    setSearchQuery(e.target.value);
                    setPage(1);
                  }}
                  className="h-8 pl-8 pr-3 w-52 rounded-md border border-border bg-background text-xs outline-none focus:border-foreground/50"
                />
              </div>

              <FacetedDetectorPopover
                auditRows={summary?.detector_audit ?? []}
                selected={selectedDetectors}
                onChange={(codes) => {
                  setSelectedDetectors(codes);
                  setPage(1);
                }}
              />

              <select
                value={domainFilter}
                onChange={(e) => {
                  setDomainFilter(e.target.value);
                  setPage(1);
                }}
                className="h-8 px-2.5 rounded-md border border-dashed border-border bg-background text-xs cursor-pointer"
              >
                <option value="">{t("All Domains (4)")}</option>
                <option value="daytime_clear">daytime_clear</option>
                <option value="dawn_dusk">dawn_dusk</option>
                <option value="night_clear">night_clear</option>
                <option value="adverse_weather">adverse_weather</option>
              </select>

              <select
                value={tierFilter}
                onChange={(e) => {
                  setTierFilter(e.target.value);
                  setPage(1);
                }}
                className="h-8 px-2.5 rounded-md border border-dashed border-border bg-background text-xs cursor-pointer"
              >
                <option value="">{t("All Tiers")}</option>
                <option value="CRITICAL">CRITICAL</option>
                <option value="HIGH">HIGH</option>
                <option value="MEDIUM">MEDIUM</option>
                <option value="LOW">LOW / CLEAN</option>
              </select>

              {summary && summary.dataset.annotators.length > 1 && (
                <select
                  value={annotatorFilter}
                  onChange={(e) => {
                    setAnnotatorFilter(e.target.value);
                    setPage(1);
                  }}
                  className="h-8 px-2.5 rounded-md border border-dashed border-border bg-background text-xs cursor-pointer font-mono"
                >
                  <option value="">{t("All Members ({n})", { n: summary.dataset.annotators.length })}</option>
                  {summary.dataset.annotators.map((ann) => (
                    <option key={ann} value={ann}>
                      {t("Member: {name}", { name: ann })}
                    </option>
                  ))}
                </select>
              )}

              <label className="inline-flex items-center gap-1.5 px-2.5 h-8 rounded-md border border-dashed border-border bg-background text-xs cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={onlyEdited}
                  onChange={(e) => {
                    setOnlyEdited(e.target.checked);
                    setPage(1);
                  }}
                  className="accent-primary"
                />
                <span>{t("Edited Only")}</span>
              </label>

              {hasActiveFilters && (
                <ZincButton
                  variant="ghost"
                  onClick={() => {
                    setSelectedDetectors([]);
                    setDomainFilter("");
                    setTierFilter("");
                    setAnnotatorFilter("");
                    setOnlyEdited(false);
                    setSearchQuery("");
                    setPage(1);
                  }}
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>{t("Reset")}</span>
                </ZincButton>
              )}
            </div>

            <div className="hidden xl:flex items-center gap-1.5 text-[11px] text-muted-foreground font-mono">
              <span className="px-1.5 py-0.5 rounded border border-border bg-card">{t("J/K Queue")}</span>
              <span className="px-1.5 py-0.5 rounded border border-border bg-card">{t("N Draw")}</span>
              <span className="px-1.5 py-0.5 rounded border border-border bg-card">{t("M Ensemble")}</span>
              <span className="px-1.5 py-0.5 rounded border border-border bg-card">{t("Del Delete")}</span>
              <span className="px-1.5 py-0.5 rounded border border-border bg-card">{t("Ctrl+Z Undo")}</span>
            </div>
          </section>
        )}

        {/* Active Page Body */}
        <main className="flex-1 p-4 pt-3 min-w-0">
          {activeView === "editor" && (
            <TriageWorkstationPage
              framesPage={framesPage}
              selectedImageId={selectedImageId}
              onSelectImageId={setSelectedImageId}
              onPageChange={setPage}
              availableClasses={summary?.dataset.classes ?? ["car", "pedestrian", "traffic sign", "traffic light", "truck", "bus"]}
              budgetPct={summary?.slice.effective_budget_pct ?? budgetPct}
              onFrameMutated={(note) => {
                setLastActionNote(note);
                setRefreshTick((t) => t + 1);
              }}
            />
          )}

          {activeView === "table" && (
            <QueueDataTablePage
              framesPage={framesPage}
              onPageChange={setPage}
              onOpenInEditor={(id) => {
                setSelectedImageId(id);
                setActiveView("editor");
              }}
            />
          )}

          {activeView === "analytics" && (
            <DetectorAnalyticsPage
              summary={summary}
              onSelectDetectorFilter={(code) => {
                setSelectedDetectors([code]);
                setPage(1);
                setActiveView("editor");
              }}
              onSelectBudgetPct={(pct) => {
                setSliceMode("top_pct");
                setBudgetPct(pct);
                setPage(1);
              }}
            />
          )}

          {activeView === "diff" && (
            <PrelabelDiffPage
              datasetId={activeDatasetId}
              onOpenInEditor={(id) => {
                setSelectedImageId(id);
                setActiveView("editor");
              }}
            />
          )}

          {activeView === "guideline" && (
            <GuidelinePage
              onApplied={(msg) => {
                setLastActionNote(msg);
                setRefreshTick((t) => t + 1);
              }}
            />
          )}

          {activeView === "cvat" && (
            <CvatSyncUploadPage
              budgetPct={summary?.slice.effective_budget_pct ?? budgetPct}
              onDatasetIngested={async (did, note) => {
                await loadDatasets();
                setActiveDatasetId(did);
                setSelectedImageId(null);
                setLastActionNote(note);
                setRefreshTick((t) => t + 1);
                setActiveView("editor");
              }}
            />
          )}
        </main>
      </div>
    </div>
  );
}
