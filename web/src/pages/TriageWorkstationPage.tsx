import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, Edit3 } from "lucide-react";
import { qcApi } from "../api/client";
import type {
  BBoxAnnotation,
  FrameDetail,
  FrameListItem,
  PaginatedFramesResponse,
} from "../types/qc";
import { BoundingBoxStage } from "../components/editor/BoundingBoxStage";
import { DefectActionPanel } from "../components/editor/DefectActionPanel";
import { DefectZoomComparison } from "../components/editor/DefectZoomComparison";
import { TierBadge, ZincButton } from "../components/ui/Primitives";
import { useI18n } from "../i18n";

export function TriageWorkstationPage({
  framesPage,
  selectedImageId,
  onSelectImageId,
  onPageChange,
  availableClasses,
  budgetPct,
  onFrameMutated,
}: {
  framesPage: PaginatedFramesResponse | null;
  selectedImageId: string | null;
  onSelectImageId: (id: string) => void;
  onPageChange: (nextPage: number) => void;
  availableClasses: string[];
  budgetPct: number;
  onFrameMutated: (note: string) => void;
}) {
  const { t } = useI18n();
  const [loadedFrame, setFrameDetail] = useState<FrameDetail | null>(null);
  const frameDetail = selectedImageId ? loadedFrame : null;
  const [draftBoxes, setDraftBoxes] = useState<BBoxAnnotation[]>([]);
  const [selectedBoxId, setSelectedBoxId] = useState<number | null>(null);
  const [hoveredReasonIdx, setHoveredReasonIdx] = useState<number | null>(null);
  const [isDirty, setIsDirty] = useState(false);
  const [isBusy, setIsBusy] = useState(false);

  useEffect(() => {
    if (!selectedImageId) return;
    let cancelled = false;
    qcApi
      .getFrame(selectedImageId)
      .then((d) => {
        if (cancelled) return;
        setFrameDetail(d);
        setDraftBoxes(d.annotations.map((b) => ({ ...b, bbox: [...b.bbox] })));
        setSelectedBoxId(null);
        setHoveredReasonIdx(null);
        setIsDirty(false);
      })
      .catch((err) => console.error("Failed loading frame:", err));
    return () => {
      cancelled = true;
    };
  }, [selectedImageId]);

  // Keyboard J / K queue navigation
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (!framesPage || framesPage.items.length === 0) return;
      const curIdx = framesPage.items.findIndex((i) => i.image_id === selectedImageId);
      if (e.key === "j" || e.key === "J") {
        const next = framesPage.items[Math.min(framesPage.items.length - 1, curIdx + 1)];
        if (next) onSelectImageId(next.image_id);
      } else if (e.key === "k" || e.key === "K") {
        const prev = framesPage.items[Math.max(0, curIdx - 1)];
        if (prev) onSelectImageId(prev.image_id);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  });

  const handleSaveAndRescore = async () => {
    if (!frameDetail) return;
    setIsBusy(true);
    try {
      const res = await qcApi.saveAnnotations(
        frameDetail.image_id,
        draftBoxes,
        false,
        budgetPct
      );
      setFrameDetail(res.frame);
      setDraftBoxes(res.frame.annotations.map((b) => ({ ...b, bbox: [...b.bbox] })));
      setIsDirty(false);
      onFrameMutated(
        t("Saved {id}: Risk {a} -> {b} ({ms}ms)", {
          id: frameDetail.image_id,
          a: res.rescore.old_risk_score.toFixed(1),
          b: res.rescore.new_risk_score.toFixed(1),
          ms: res.rescore.rescore_ms,
        })
      );
    } catch (err) {
      alert(t("Save failed: {err}", { err: (err as Error).message }));
    } finally {
      setIsBusy(false);
    }
  };

  const handleSmartFix = async (reasonIdx: number | null) => {
    if (!frameDetail) return;
    setIsBusy(true);
    try {
      // If user also moved/edited boxes locally before clicking Smart Fix, persist draft first
      if (isDirty) {
        await qcApi.saveAnnotations(frameDetail.image_id, draftBoxes, false, budgetPct);
      }
      const res = await qcApi.smartFix(frameDetail.image_id, reasonIdx, budgetPct);
      setFrameDetail(res.frame);
      setDraftBoxes(res.frame.annotations.map((b) => ({ ...b, bbox: [...b.bbox] })));
      setIsDirty(false);
      setSelectedBoxId(null);
      onFrameMutated(
        t("Smart Fix on F#{f}: Score {a} -> {b} ({ms}ms)", {
          f: frameDetail.cvat_frame,
          a: res.rescore.old_risk_score.toFixed(1),
          b: res.rescore.new_risk_score.toFixed(1),
          ms: res.rescore.rescore_ms,
        })
      );
    } catch (err) {
      alert(t("Smart Fix failed: {err}", { err: (err as Error).message }));
    } finally {
      setIsBusy(false);
    }
  };

  const handleResetOriginal = async () => {
    if (!frameDetail) return;
    setIsBusy(true);
    try {
      const res = await qcApi.resetFrame(frameDetail.image_id, budgetPct);
      setFrameDetail(res.frame);
      setDraftBoxes(res.frame.annotations.map((b) => ({ ...b, bbox: [...b.bbox] })));
      setIsDirty(false);
      setSelectedBoxId(null);
      onFrameMutated(t("Reset {id} back to original labels", { id: frameDetail.image_id }));
    } finally {
      setIsBusy(false);
    }
  };

  const handleFeedback = async (verdict: string, dismissPatternKey?: string) => {
    if (!frameDetail) return;
    setIsBusy(true);
    try {
      const nextVerdict = frameDetail.reviewer_verdict === verdict && !dismissPatternKey ? "clear" : verdict;
      const res = await qcApi.submitFeedback(
        frameDetail.image_id,
        nextVerdict,
        budgetPct,
        dismissPatternKey
      );
      setFrameDetail(res.frame);
      onFrameMutated(
        dismissPatternKey
          ? t("Suppressed false-alarm pattern '{p}' across queue", { p: dismissPatternKey })
          : t("Active Learning vote '{v}' applied to {id}", { v: nextVerdict, id: frameDetail.image_id })
      );
    } finally {
      setIsBusy(false);
    }
  };

  const items: FrameListItem[] = framesPage?.items ?? [];
  const totalPages = framesPage
    ? Math.max(1, Math.ceil(framesPage.total_filtered / framesPage.page_size))
    : 1;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-3">
      {/* Left Queue List */}
      <div className="xl:col-span-3 rounded-lg border border-border bg-card flex flex-col overflow-hidden max-h-[680px]">
        <div className="px-3 py-2.5 border-b border-border bg-muted/30 flex items-center justify-between text-xs">
          <span className="font-semibold">{t("Prioritized Queue [J/K]")}</span>
          <span className="font-mono text-muted-foreground tabular-nums">
            {t("{n} frames", { n: framesPage?.total_filtered ?? 0 })}
          </span>
        </div>

        <div className="divide-y divide-border overflow-y-auto flex-1">
          {items.length === 0 ? (
            <div className="p-6 text-center text-xs text-muted-foreground">
              {t("No frames match current filter slice.")}
            </div>
          ) : (
            items.map((it) => {
              const active = it.image_id === selectedImageId;
              return (
                <button
                  key={it.image_id}
                  type="button"
                  onClick={() => onSelectImageId(it.image_id)}
                  className={`w-full text-left p-2.5 transition-colors ${
                    active ? "bg-muted" : "hover:bg-accent/50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1.5">
                    <span className="font-mono font-semibold text-xs tabular-nums">
                      #{it.rank} · F{it.cvat_frame}
                    </span>
                    <TierBadge
                      tier={it.priority_tier}
                      score={it.risk_score}
                      isCleanOverride={it.issue_count === 0}
                    />
                  </div>
                  <div className="flex items-center justify-between gap-1 mt-1 text-[11px] text-muted-foreground font-mono">
                    <span className="truncate">{it.image_id}</span>
                    {it.is_edited && (
                      <span className="inline-flex items-center gap-0.5 text-foreground font-semibold">
                        <Edit3 className="w-3 h-3" /> {t("edited")}
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-1 mt-1.5">
                    <span className="px-1.5 py-0.2 rounded bg-background border border-border text-[11px] font-mono">
                      {it.annotator_id}
                    </span>
                    <span className="px-1.5 py-0.2 rounded bg-background border border-border text-[11px] font-mono tabular-nums">
                      {t("{b}b · {e} err", { b: it.box_count, e: it.issue_count })}
                    </span>
                    {it.issue_types.slice(0, 1).map((c) => (
                      <span
                        key={c}
                        className="px-1.5 py-0.2 rounded bg-background border border-border text-[10px] font-mono truncate max-w-[130px]"
                      >
                        {c}
                      </span>
                    ))}
                  </div>
                </button>
              );
            })
          )}
        </div>

        {framesPage && totalPages > 1 && (
          <div className="px-3 py-2 border-t border-border bg-muted/30 flex items-center justify-between text-xs">
            <ZincButton
              size="xs"
              disabled={framesPage.page <= 1}
              onClick={() => onPageChange(framesPage.page - 1)}
            >
              <ChevronLeft className="w-3.5 h-3.5" />
              <span>{t("Prev")}</span>
            </ZincButton>
            <span className="font-mono tabular-nums text-muted-foreground">
              {framesPage.page} / {totalPages}
            </span>
            <ZincButton
              size="xs"
              disabled={framesPage.page >= totalPages}
              onClick={() => onPageChange(framesPage.page + 1)}
            >
              <span>{t("Next")}</span>
              <ChevronRight className="w-3.5 h-3.5" />
            </ZincButton>
          </div>
        )}
      </div>

      {/* Center FiftyOne Interactive Bounding-Box Editor */}
      <div className="xl:col-span-6 min-w-0">
        {frameDetail ? (
          <BoundingBoxStage
            frame={frameDetail}
            availableClasses={availableClasses}
            draftBoxes={draftBoxes}
            onChangeDraftBoxes={(next) => {
              setDraftBoxes(next);
              setIsDirty(true);
            }}
            selectedBoxId={selectedBoxId}
            onSelectBoxId={setSelectedBoxId}
            hoveredReasonIdx={hoveredReasonIdx}
            isDirty={isDirty}
            isSaving={isBusy}
            onSaveAndRescore={handleSaveAndRescore}
            onResetOriginal={handleResetOriginal}
            onSmartFixReason={(idx) => handleSmartFix(idx)}
          />
        ) : (
          <div className="h-[540px] rounded-lg border border-border bg-card flex items-center justify-center text-xs text-muted-foreground">
            {t("Select a frame from the Triage Queue to inspect and edit bounding boxes.")}
          </div>
        )}
      </div>

      {/* Right panel: flagged regions and their suggested fixes */}
      <div className="xl:col-span-3 min-w-0">
        {frameDetail && (
          <DefectActionPanel
            frame={frameDetail}
            isBusy={isBusy}
            onHoverReason={setHoveredReasonIdx}
            onSelectBoxId={setSelectedBoxId}
            onSmartFixReason={(idx) => handleSmartFix(idx)}
            onSmartFixAll={() => handleSmartFix(null)}
            onFeedback={handleFeedback}
          />
        )}
      </div>

      {/* Full-width per-defect zoom comparison: Raw | Annotator | AI evidence */}
      {frameDetail && frameDetail.reasons.length > 0 && (
        <div className="xl:col-span-12 min-w-0">
          <DefectZoomComparison
            key={frameDetail.image_id}
            frame={frameDetail}
            draftBoxes={draftBoxes}
            isBusy={isBusy}
            hoveredReasonIdx={hoveredReasonIdx}
            onHoverReason={setHoveredReasonIdx}
            onSelectBoxId={setSelectedBoxId}
            onSmartFixReason={(idx) => handleSmartFix(idx)}
          />
        </div>
      )}
    </div>
  );
}
