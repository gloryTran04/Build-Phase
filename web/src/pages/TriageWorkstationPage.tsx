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
import { TierBadge, ZincButton } from "../components/ui/Primitives";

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
  const [frameDetail, setFrameDetail] = useState<FrameDetail | null>(null);
  const [draftBoxes, setDraftBoxes] = useState<BBoxAnnotation[]>([]);
  const [selectedBoxId, setSelectedBoxId] = useState<number | null>(null);
  const [hoveredReasonIdx, setHoveredReasonIdx] = useState<number | null>(null);
  const [isDirty, setIsDirty] = useState(false);
  const [isBusy, setIsBusy] = useState(false);

  useEffect(() => {
    if (!selectedImageId) {
      setFrameDetail(null);
      return;
    }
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
        `Saved ${frameDetail.image_id}: Risk ${res.rescore.old_risk_score.toFixed(1)} -> ${res.rescore.new_risk_score.toFixed(1)} (${res.rescore.rescore_ms}ms)`
      );
    } catch (err) {
      alert(`Save failed: ${(err as Error).message}`);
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
        `Smart Fix on F#${frameDetail.cvat_frame}: Score ${res.rescore.old_risk_score.toFixed(1)} -> ${res.rescore.new_risk_score.toFixed(1)} (${res.rescore.rescore_ms}ms)`
      );
    } catch (err) {
      alert(`Smart Fix failed: ${(err as Error).message}`);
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
      onFrameMutated(`Reset ${frameDetail.image_id} back to original labels`);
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
          ? `Suppressed false-alarm pattern '${dismissPatternKey}' across queue`
          : `Active Learning vote '${nextVerdict}' applied to ${frameDetail.image_id}`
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
          <span className="font-semibold">Prioritized Queue [J/K]</span>
          <span className="font-mono text-muted-foreground tabular-nums">
            {framesPage?.total_filtered ?? 0} frames
          </span>
        </div>

        <div className="divide-y divide-border overflow-y-auto flex-1">
          {items.length === 0 ? (
            <div className="p-6 text-center text-xs text-muted-foreground">
              No frames match current filter slice.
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
                        <Edit3 className="w-3 h-3" /> edited
                      </span>
                    )}
                  </div>
                  <div className="flex flex-wrap items-center gap-1 mt-1.5">
                    <span className="px-1.5 py-0.2 rounded bg-background border border-border text-[11px] font-mono">
                      {it.annotator_id}
                    </span>
                    <span className="px-1.5 py-0.2 rounded bg-background border border-border text-[11px] font-mono tabular-nums">
                      {it.box_count}b · {it.issue_count} err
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
              <span>Prev</span>
            </ZincButton>
            <span className="font-mono tabular-nums text-muted-foreground">
              {framesPage.page} / {totalPages}
            </span>
            <ZincButton
              size="xs"
              disabled={framesPage.page >= totalPages}
              onClick={() => onPageChange(framesPage.page + 1)}
            >
              <span>Next</span>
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
            Select a frame from the Triage Queue to inspect and edit bounding boxes.
          </div>
        )}
      </div>

      {/* Right Pinpointed Defects & 1-Click Smart Fix Panel */}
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
    </div>
  );
}
