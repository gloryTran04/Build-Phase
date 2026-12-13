import React, { useEffect, useRef, useState } from "react";
import {
  Check,
  Eye,
  Maximize2,
  MousePointer,
  PlusSquare,
  RotateCcw,
  Trash2,
  Undo2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type { BBoxAnnotation, FrameDetail } from "../../types/qc";
import { ZincButton } from "../ui/Primitives";
import { useI18n } from "../../i18n";

const CLASS_HEX: Record<string, string> = {
  car: "#38bdf8",
  truck: "#f59e0b",
  bus: "#c084fc",
  pedestrian: "#22c55e",
  rider: "#fb923c",
  motorcycle: "#f472b6",
  bicycle: "#a3e635",
  "traffic sign": "#eab308",
  "traffic light": "#fb7185",
  train: "#94a3b8",
};

type DragState =
  | {
      kind: "move";
      annId: number;
      orig: [number, number, number, number];
      startX: number;
      startY: number;
    }
  | {
      kind: "resize";
      annId: number;
      handle: string;
      orig: [number, number, number, number];
      startX: number;
      startY: number;
    }
  | {
      kind: "draw";
      startX: number;
      startY: number;
      curX: number;
      curY: number;
    }
  | {
      kind: "pan";
      startClientX: number;
      startClientY: number;
      origVx: number;
      origVy: number;
    };

export function BoundingBoxStage({
  frame,
  availableClasses,
  draftBoxes,
  onChangeDraftBoxes,
  selectedBoxId,
  onSelectBoxId,
  hoveredReasonIdx,
  isDirty,
  isSaving,
  onSaveAndRescore,
  onResetOriginal,
  onSmartFixReason,
}: {
  frame: FrameDetail;
  availableClasses: string[];
  draftBoxes: BBoxAnnotation[];
  onChangeDraftBoxes: (next: BBoxAnnotation[], pushHistory?: boolean) => void;
  selectedBoxId: number | null;
  onSelectBoxId: (id: number | null) => void;
  hoveredReasonIdx: number | null;
  isDirty: boolean;
  isSaving: boolean;
  onSaveAndRescore: () => void;
  onResetOriginal: () => void;
  onSmartFixReason: (reasonIdx: number) => void;
}) {
  const { t } = useI18n();
  const svgRef = useRef<SVGSVGElement>(null);
  const [toolMode, setToolMode] = useState<"select" | "draw">("select");
  const [drawClass, setDrawClass] = useState<string>("car");
  const [showAllBoxes, setShowAllBoxes] = useState(true);
  const [showModelOverlay, setShowModelOverlay] = useState(false);
  const [spacePressed, setSpacePressed] = useState(false);
  const [drag, setDrag] = useState<DragState | null>(null);
  const [undoStack, setUndoStack] = useState<BBoxAnnotation[][]>([]);

  const imgW = frame.width || 1280;
  const imgH = frame.height || 720;
  const [viewBox, setViewBox] = useState({ vx: 0, vy: 0, vw: imgW, vh: imgH });

  // Reset zoom, undo history and tool when another frame is opened.
  const frameKey = `${frame.image_id}:${imgW}x${imgH}`;
  const [shownFrameKey, setShownFrameKey] = useState(frameKey);
  if (shownFrameKey !== frameKey) {
    setShownFrameKey(frameKey);
    setViewBox({ vx: 0, vy: 0, vw: imgW, vh: imgH });
    setUndoStack([]);
    setToolMode("select");
  }

  const zoom = imgW / Math.max(1, viewBox.vw);

  const pushHistory = (snapshot: BBoxAnnotation[]) => {
    setUndoStack((prev) => [...prev.slice(-24), snapshot.map((b) => ({ ...b, bbox: [...b.bbox] }))]);
  };

  const handleUndo = () => {
    setUndoStack((prev) => {
      if (prev.length === 0) return prev;
      const last = prev[prev.length - 1];
      onChangeDraftBoxes(last, false);
      return prev.slice(0, -1);
    });
  };

  const handleDeleteSelected = () => {
    if (selectedBoxId === null) return;
    pushHistory(draftBoxes);
    onChangeDraftBoxes(
      draftBoxes.filter((b) => b.ann_id !== selectedBoxId),
      false
    );
    onSelectBoxId(null);
  };

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.code === "Space") {
        e.preventDefault();
        setSpacePressed(true);
      } else if (e.key === "n" || e.key === "N") {
        setToolMode("draw");
      } else if (e.key === "Escape") {
        setToolMode("select");
        onSelectBoxId(null);
      } else if (e.key === "m" || e.key === "M") {
        setShowModelOverlay((v) => !v);
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        handleDeleteSelected();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        handleUndo();
      } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        onSaveAndRescore();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpacePressed(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  });

  const clientToImage = (clientX: number, clientY: number) => {
    const svg = svgRef.current;
    if (!svg) return { x: 0, y: 0 };
    const rect = svg.getBoundingClientRect();
    const rx = (clientX - rect.left) / Math.max(1, rect.width);
    const ry = (clientY - rect.top) / Math.max(1, rect.height);
    return {
      x: Math.max(0, Math.min(imgW, viewBox.vx + rx * viewBox.vw)),
      y: Math.max(0, Math.min(imgH, viewBox.vy + ry * viewBox.vh)),
    };
  };

  const zoomBy = (factor: number, centerImgX?: number, centerImgY?: number) => {
    setViewBox((prev) => {
      const nextVw = Math.max(imgW / 5.5, Math.min(imgW, prev.vw / factor));
      const nextVh = (nextVw / imgW) * imgH;
      const cx = centerImgX ?? prev.vx + prev.vw / 2;
      const cy = centerImgY ?? prev.vy + prev.vh / 2;
      const rx = (cx - prev.vx) / prev.vw;
      const ry = (cy - prev.vy) / prev.vh;
      const vx = Math.max(0, Math.min(imgW - nextVw, cx - rx * nextVw));
      const vy = Math.max(0, Math.min(imgH - nextVh, cy - ry * nextVh));
      return { vx, vy, vw: nextVw, vh: nextVh };
    });
  };

  // Wheel zoom needs a non-passive listener: React registers onWheel as passive, so calling
  // preventDefault there neither stops the page from scrolling nor stays quiet in the console.
  const wheelZoomRef = useRef<(e: WheelEvent) => void>(() => {});
  useEffect(() => {
    wheelZoomRef.current = (e: WheelEvent) => {
      e.preventDefault();
      const pt = clientToImage(e.clientX, e.clientY);
      zoomBy(e.deltaY < 0 ? 1.18 : 1 / 1.18, pt.x, pt.y);
    };
  });
  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const listener = (e: WheelEvent) => wheelZoomRef.current(e);
    svg.addEventListener("wheel", listener, { passive: false });
    return () => svg.removeEventListener("wheel", listener);
  }, []);

  const onMouseDown = (e: React.MouseEvent<SVGSVGElement>) => {
    if (spacePressed || e.button === 1) {
      e.preventDefault();
      setDrag({
        kind: "pan",
        startClientX: e.clientX,
        startClientY: e.clientY,
        origVx: viewBox.vx,
        origVy: viewBox.vy,
      });
      return;
    }

    const pt = clientToImage(e.clientX, e.clientY);
    if (toolMode === "draw") {
      setDrag({ kind: "draw", startX: pt.x, startY: pt.y, curX: pt.x, curY: pt.y });
      return;
    }

    const target = e.target as Element;
    const handleAttr = target.getAttribute("data-handle");
    if (handleAttr && selectedBoxId !== null) {
      const sel = draftBoxes.find((b) => b.ann_id === selectedBoxId);
      if (sel) {
        pushHistory(draftBoxes);
        setDrag({
          kind: "resize",
          annId: sel.ann_id,
          handle: handleAttr,
          orig: [...sel.bbox],
          startX: pt.x,
          startY: pt.y,
        });
        return;
      }
    }

    const hintGroup = target.closest("[data-hint-ridx]");
    if (hintGroup) {
      const ridx = Number(hintGroup.getAttribute("data-hint-ridx"));
      onSmartFixReason(ridx);
      return;
    }

    const boxGroup = target.closest("[data-box-id]");
    if (boxGroup) {
      const bid = Number(boxGroup.getAttribute("data-box-id"));
      onSelectBoxId(bid);
      const found = draftBoxes.find((b) => b.ann_id === bid);
      if (found) {
        pushHistory(draftBoxes);
        setDrag({
          kind: "move",
          annId: bid,
          orig: [...found.bbox],
          startX: pt.x,
          startY: pt.y,
        });
      }
      return;
    }

    onSelectBoxId(null);
  };

  useEffect(() => {
    if (!drag) return;
    const onMove = (e: MouseEvent) => {
      if (drag.kind === "pan") {
        const svg = svgRef.current;
        if (!svg) return;
        const rect = svg.getBoundingClientRect();
        const dx = ((e.clientX - drag.startClientX) / Math.max(1, rect.width)) * viewBox.vw;
        const dy = ((e.clientY - drag.startClientY) / Math.max(1, rect.height)) * viewBox.vh;
        setViewBox((prev) => ({
          ...prev,
          vx: Math.max(0, Math.min(imgW - prev.vw, drag.origVx - dx)),
          vy: Math.max(0, Math.min(imgH - prev.vh, drag.origVy - dy)),
        }));
        return;
      }

      const pt = clientToImage(e.clientX, e.clientY);
      if (drag.kind === "draw") {
        setDrag({ ...drag, curX: pt.x, curY: pt.y });
        return;
      }

      const dx = pt.x - drag.startX;
      const dy = pt.y - drag.startY;

      if (drag.kind === "move") {
        const w = drag.orig[2] - drag.orig[0];
        const h = drag.orig[3] - drag.orig[1];
        const nx1 = Math.max(0, Math.min(imgW - w, drag.orig[0] + dx));
        const ny1 = Math.max(0, Math.min(imgH - h, drag.orig[1] + dy));
        onChangeDraftBoxes(
          draftBoxes.map((b) =>
            b.ann_id === drag.annId
              ? { ...b, bbox: [nx1, ny1, nx1 + w, ny1 + h] }
              : b
          ),
          false
        );
      } else if (drag.kind === "resize") {
        let [x1, y1, x2, y2] = drag.orig;
        if (drag.handle.includes("w")) x1 = Math.min(x2 - 6, Math.max(0, x1 + dx));
        if (drag.handle.includes("e")) x2 = Math.max(x1 + 6, Math.min(imgW, x2 + dx));
        if (drag.handle.includes("n")) y1 = Math.min(y2 - 6, Math.max(0, y1 + dy));
        if (drag.handle.includes("s")) y2 = Math.max(y1 + 6, Math.min(imgH, y2 + dy));
        onChangeDraftBoxes(
          draftBoxes.map((b) => (b.ann_id === drag.annId ? { ...b, bbox: [x1, y1, x2, y2] } : b)),
          false
        );
      }
    };

    const onUp = () => {
      if (drag.kind === "draw") {
        const x1 = Math.min(drag.startX, drag.curX);
        const y1 = Math.min(drag.startY, drag.curY);
        const x2 = Math.max(drag.startX, drag.curX);
        const y2 = Math.max(drag.startY, drag.curY);
        if (x2 - x1 >= 8 && y2 - y1 >= 8) {
          pushHistory(draftBoxes);
          const nextId = draftBoxes.reduce((m, b) => Math.max(m, b.ann_id), 90000) + 1;
          const created: BBoxAnnotation = {
            ann_id: nextId,
            category: drawClass,
            bbox: [
              Math.round(x1 * 10) / 10,
              Math.round(y1 * 10) / 10,
              Math.round(x2 * 10) / 10,
              Math.round(y2 * 10) / 10,
            ],
            occluded: false,
            truncated: false,
          };
          onChangeDraftBoxes([...draftBoxes, created], false);
          onSelectBoxId(nextId);
        }
        setToolMode("select");
      }
      setDrag(null);
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  });

  const suspectIds = new Set(
    frame.reasons.filter((r) => r.annotation_id !== null).map((r) => r.annotation_id as number)
  );
  const hoveredReason =
    hoveredReasonIdx !== null ? frame.reasons.find((r) => r.index === hoveredReasonIdx) : null;
  const selectedBox = draftBoxes.find((b) => b.ann_id === selectedBoxId) || null;
  const uScale = 1 / zoom;

  return (
    <div className="rounded-lg border border-border bg-card flex flex-col overflow-hidden">
      {/* Top Canvas Toolbar */}
      <div className="px-3 py-2 border-b border-border bg-muted/30 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <ZincButton
            size="xs"
            variant={toolMode === "select" ? "primary" : "outline"}
            onClick={() => setToolMode("select")}
          >
            <MousePointer className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Select / Edit")}</span>
          </ZincButton>

          <ZincButton
            size="xs"
            variant={toolMode === "draw" ? "primary" : "outline"}
            onClick={() => setToolMode("draw")}
          >
            <PlusSquare className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Draw [N]")}</span>
          </ZincButton>

          {toolMode === "draw" && (
            <select
              value={drawClass}
              onChange={(e) => setDrawClass(e.target.value)}
              className="h-7 px-2 rounded-md border border-border bg-background text-xs font-mono"
            >
              {availableClasses.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          )}

          <ZincButton
            size="xs"
            variant="outline"
            disabled={undoStack.length === 0}
            onClick={handleUndo}
            title={t("Undo [Ctrl+Z]")}
          >
            <Undo2 className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Undo")}</span>
          </ZincButton>

          <div className="h-4 w-px bg-border mx-0.5" />

          <ZincButton size="xs" variant="ghost" onClick={() => zoomBy(1.25)} title={t("Zoom in")}>
            <ZoomIn className="w-3.5 h-3.5" />
          </ZincButton>
          <span className="font-mono text-xs text-muted-foreground tabular-nums">
            {zoom.toFixed(1)}x
          </span>
          <ZincButton size="xs" variant="ghost" onClick={() => zoomBy(0.8)} title={t("Zoom out")}>
            <ZoomOut className="w-3.5 h-3.5" />
          </ZincButton>
          {zoom > 1.02 && (
            <ZincButton
              size="xs"
              variant="ghost"
              onClick={() => setViewBox({ vx: 0, vy: 0, vw: imgW, vh: imgH })}
              title={t("Reset zoom")}
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </ZincButton>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <label className="inline-flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showAllBoxes}
              onChange={(e) => setShowAllBoxes(e.target.checked)}
              className="accent-primary"
            />
            <span>{t("All ({n})", { n: draftBoxes.length })}</span>
          </label>

          <label
            className="inline-flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer select-none"
            title={t("Overlay 5-View Ensemble & SAHI predictions [M]")}
          >
            <input
              type="checkbox"
              checked={showModelOverlay}
              onChange={(e) => setShowModelOverlay(e.target.checked)}
              className="accent-primary"
            />
            <Eye className="w-3.5 h-3.5" />
            <span>{t("Ensemble [M]")}</span>
          </label>

          {frame.is_edited && (
            <ZincButton size="xs" variant="outline" onClick={onResetOriginal} title={t("Restore original dataset labels")}>
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{t("Reset")}</span>
            </ZincButton>
          )}

          <ZincButton
            size="xs"
            variant="primary"
            disabled={isSaving}
            onClick={onSaveAndRescore}
          >
            <Check className="w-3.5 h-3.5" strokeWidth={2} />
            <span>{isSaving ? t("Scoring...") : isDirty ? t("Save & Re-Score*") : t("Re-Score")}</span>
          </ZincButton>
        </div>
      </div>

      {/* Image viewport: boxes are drawn in image pixel coordinates */}
      <div className="relative bg-[#09090b] select-none overflow-hidden flex items-center justify-center">
        <svg
          ref={svgRef}
          viewBox={`${viewBox.vx} ${viewBox.vy} ${viewBox.vw} ${viewBox.vh}`}
          onMouseDown={onMouseDown}
          className={`w-full h-auto block max-h-[540px] ${
            spacePressed ? "cursor-grab" : toolMode === "draw" ? "cursor-crosshair" : "cursor-default"
          }`}
        >
          <image
            href={frame.image_url}
            x={0}
            y={0}
            width={imgW}
            height={imgH}
            preserveAspectRatio="none"
          />

          {/* Optional Model Ensemble Prediction Overlay */}
          {showModelOverlay &&
            frame.consensus_predictions.map((p) => {
              const [x1, y1, x2, y2] = p.bbox;
              return (
                <g key={`pred-${p.pred_id}`} className="pointer-events-none">
                  <rect
                    x={x1}
                    y={y1}
                    width={Math.max(2, x2 - x1)}
                    height={Math.max(2, y2 - y1)}
                    fill="none"
                    stroke="#22d3ee"
                    strokeWidth={1.8 * uScale}
                    strokeDasharray={`${5 * uScale} ${4 * uScale}`}
                  />
                  <text
                    x={x1 + 3 * uScale}
                    y={Math.min(imgH - 4, y2 - 4 * uScale)}
                    fill="#22d3ee"
                    fontSize={11 * uScale}
                    fontFamily="monospace"
                    fontWeight={700}
                  >
                    {p.category} {(p.confidence * 100).toFixed(0)}% ({p.votes}v)
                  </text>
                </g>
              );
            })}

          {/* Human Bounding Boxes */}
          {draftBoxes.map((ann) => {
            const isSuspect = suspectIds.has(ann.ann_id);
            const isSelected = ann.ann_id === selectedBoxId;
            const isHovered = hoveredReason?.annotation_id === ann.ann_id;
            if (!showAllBoxes && !isSuspect && !isSelected) return null;

            const [x1, y1, x2, y2] = ann.bbox;
            const w = Math.max(3, x2 - x1);
            const h = Math.max(3, y2 - y1);
            const col = isSuspect ? "#ef4444" : CLASS_HEX[ann.category] || "#38bdf8";
            const sw = (isSelected || isHovered ? 3.4 : isSuspect ? 2.6 : 1.8) * uScale;
            const fill = isSelected
              ? "rgba(56,189,248,0.18)"
              : isHovered
              ? "rgba(239,68,68,0.22)"
              : isSuspect
              ? "rgba(239,68,68,0.10)"
              : "rgba(0,0,0,0.01)";
            const tag = `#${ann.ann_id} ${ann.category}${ann.occluded ? " [occ]" : ""}`;
            const tagH = 18 * uScale;
            const tagW = Math.min(250 * uScale, (tag.length * 7.4 + 10) * uScale);
            const tagY = y1 > tagH + 2 ? y1 - tagH : y1;

            return (
              <g
                key={ann.ann_id}
                data-box-id={ann.ann_id}
                className="cursor-move"
              >
                <rect
                  x={x1}
                  y={y1}
                  width={w}
                  height={h}
                  fill={fill}
                  stroke={col}
                  strokeWidth={sw}
                  strokeDasharray={isSuspect ? `${8 * uScale} ${4 * uScale}` : undefined}
                  className={isSuspect ? "suspect-dash" : undefined}
                />
                {(isSelected || isSuspect || isHovered || zoom >= 1.6) && (
                  <>
                    <rect x={x1} y={tagY} width={tagW} height={tagH} rx={2.5 * uScale} fill={col} />
                    <text
                      x={x1 + 4 * uScale}
                      y={tagY + 13 * uScale}
                      fill="#09090b"
                      fontSize={11.5 * uScale}
                      fontFamily="monospace"
                      fontWeight={700}
                    >
                      {tag}
                    </text>
                  </>
                )}
              </g>
            );
          })}

          {/* Hints for missing or deleted boxes: click one to insert it */}
          {frame.reasons
            .filter((r) => r.annotation_id === null && r.bbox_hint !== null)
            .map((r) => {
              const [x1, y1, x2, y2] = r.bbox_hint as [number, number, number, number];
              const isHov = hoveredReason?.index === r.index;
              const tagH = 19 * uScale;
              return (
                <g
                  key={`hint-${r.index}`}
                  data-hint-ridx={r.index}
                  className="cursor-pointer"
                >
                  <rect
                    x={x1}
                    y={y1}
                    width={Math.max(6, x2 - x1)}
                    height={Math.max(6, y2 - y1)}
                    fill={isHov ? "rgba(250,204,21,0.28)" : "rgba(250,204,21,0.14)"}
                    stroke="#facc15"
                    strokeWidth={(isHov ? 3.5 : 2.6) * uScale}
                    strokeDasharray={`${7 * uScale} ${4 * uScale}`}
                    className="suspect-dash"
                  />
                  <rect
                    x={x1}
                    y={Math.max(0, y1 - tagH)}
                    width={185 * uScale}
                    height={tagH}
                    rx={2.5 * uScale}
                    fill="#facc15"
                  />
                  <text
                    x={x1 + 5 * uScale}
                    y={Math.max(13 * uScale, y1 - 5 * uScale)}
                    fill="#09090b"
                    fontSize={11.5 * uScale}
                    fontFamily="monospace"
                    fontWeight={700}
                  >
                    + {r.issue_type === "ACCIDENTAL_DELETION" ? t("RESTORE") : t("ADD")}: {r.target_class}
                  </text>
                </g>
              );
            })}

          {/* 8 Resize Handles on Selected Box */}
          {selectedBox &&
            (() => {
              const [x1, y1, x2, y2] = selectedBox.bbox;
              const mx = (x1 + x2) / 2;
              const my = (y1 + y2) / 2;
              const hs = 10 * uScale;
              const pts: [string, number, number][] = [
                ["nw", x1, y1],
                ["n", mx, y1],
                ["ne", x2, y1],
                ["e", x2, my],
                ["se", x2, y2],
                ["s", mx, y2],
                ["sw", x1, y2],
                ["w", x1, my],
              ];
              return pts.map(([dir, hx, hy]) => (
                <rect
                  key={dir}
                  data-handle={dir}
                  x={hx - hs / 2}
                  y={hy - hs / 2}
                  width={hs}
                  height={hs}
                  rx={1.5 * uScale}
                  fill="#fafafa"
                  stroke="#09090b"
                  strokeWidth={1.8 * uScale}
                  className="cursor-pointer"
                />
              ));
            })()}

          {/* Active Draw Preview Rectangle */}
          {drag?.kind === "draw" && (
            <rect
              x={Math.min(drag.startX, drag.curX)}
              y={Math.min(drag.startY, drag.curY)}
              width={Math.abs(drag.curX - drag.startX)}
              height={Math.abs(drag.curY - drag.startY)}
              fill="rgba(56,189,248,0.20)"
              stroke="#38bdf8"
              strokeWidth={2.4 * uScale}
              strokeDasharray={`${6 * uScale} ${4 * uScale}`}
            />
          )}
        </svg>
      </div>

      {/* Bottom Selected Box Direct Attribute & Coordinate Inspector Bar */}
      <div className="px-3 py-2 border-t border-border bg-muted/30 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-muted-foreground">{t("Box:")}</span>
          <span className="font-mono font-semibold">
            {selectedBox ? `#${selectedBox.ann_id}` : t("None (click box)")}
          </span>

          <select
            disabled={!selectedBox}
            value={selectedBox?.category || "car"}
            onChange={(e) => {
              if (!selectedBox) return;
              pushHistory(draftBoxes);
              onChangeDraftBoxes(
                draftBoxes.map((b) =>
                  b.ann_id === selectedBox.ann_id ? { ...b, category: e.target.value } : b
                ),
                false
              );
            }}
            className="h-7 px-2 rounded border border-border bg-background font-mono text-xs disabled:opacity-45"
          >
            {availableClasses.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>

          <label className="inline-flex items-center gap-1 cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={!selectedBox}
              checked={!!selectedBox?.occluded}
              onChange={(e) => {
                if (!selectedBox) return;
                pushHistory(draftBoxes);
                onChangeDraftBoxes(
                  draftBoxes.map((b) =>
                    b.ann_id === selectedBox.ann_id ? { ...b, occluded: e.target.checked } : b
                  ),
                  false
                );
              }}
              className="accent-primary"
            />
            <span>occluded</span>
          </label>

          <label className="inline-flex items-center gap-1 cursor-pointer select-none">
            <input
              type="checkbox"
              disabled={!selectedBox}
              checked={!!selectedBox?.truncated}
              onChange={(e) => {
                if (!selectedBox) return;
                pushHistory(draftBoxes);
                onChangeDraftBoxes(
                  draftBoxes.map((b) =>
                    b.ann_id === selectedBox.ann_id ? { ...b, truncated: e.target.checked } : b
                  ),
                  false
                );
              }}
              className="accent-primary"
            />
            <span>truncated</span>
          </label>
        </div>

        <div className="flex items-center gap-2">
          <span className="font-mono text-muted-foreground tabular-nums">
            {selectedBox
              ? `[${selectedBox.bbox.map((v) => Math.round(v)).join(", ")}]`
              : t("{w}x{h} · Wheel Zoom · Space+Drag Pan", { w: imgW, h: imgH })}
          </span>
          <ZincButton
            size="xs"
            variant="destructive"
            disabled={!selectedBox}
            onClick={handleDeleteSelected}
            title={t("Delete selected box [Del]")}
          >
            <Trash2 className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Delete")}</span>
          </ZincButton>
        </div>
      </div>
    </div>
  );
}
