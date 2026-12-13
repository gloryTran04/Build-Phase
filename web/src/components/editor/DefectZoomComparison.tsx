import { useMemo, useState } from "react";
import { Check, Crosshair, Sun } from "lucide-react";
import type {
  BBoxAnnotation,
  FrameDetail,
  SuspectReason,
} from "../../types/qc";
import { TierBadge, ZincButton } from "../ui/Primitives";
import { reasonText, smartFixLabel, useI18n, type TFn } from "../../i18n";
import { computeCropRect, findMatchingPrediction, iou, overlaps, type Box } from "../../lib/geometry";


const COLOR = {
  human: "#38bdf8",
  ai: "#34d399",
  alert: "#f87171",
  neighbor: "#fbbf24",
  attribute: "#a78bfa",
  hint: "#facc15",
} as const;

interface Overlay {
  key: string;
  box: Box;
  color: string;
  dashed?: boolean;
  label?: string;
  labelBelow?: boolean;
}

interface EdgeMark {
  side: "left" | "right" | "top" | "bottom";
}

interface PanelSpec {
  overlays: Overlay[];
  edges?: EdgeMark[];
  cornerTag?: { text: string; color: string };
  caption: string;
}

function ZoomPanel({
  imageUrl,
  imgW,
  imgH,
  crop,
  spec,
  brighten,
  title,
}: {
  imageUrl: string;
  imgW: number;
  imgH: number;
  crop: Box;
  spec: PanelSpec;
  brighten: boolean;
  title: string;
}) {
  const [cx1, cy1, cx2, cy2] = crop;
  const cw = cx2 - cx1;
  const ch = cy2 - cy1;
  // 1 screen px in crop units, assuming panels render ~300 px wide.
  const u = cw / 300;
  const fontSize = 10.5 * u;
  const tagH = 15 * u;

  const renderTag = (text: string, color: string, x: number, y: number, key: string) => {
    const tw = (text.length * 6.1 + 8) * u;
    const tx = Math.min(Math.max(cx1 + 2 * u, x), cx2 - tw - 2 * u);
    const ty = Math.min(Math.max(cy1 + 2 * u, y), cy2 - tagH - 2 * u);
    return (
      <g key={key}>
        <rect x={tx} y={ty} width={tw} height={tagH} rx={2 * u} fill="#09090b" fillOpacity={0.82} stroke={color} strokeWidth={0.8 * u} />
        <text x={tx + 4 * u} y={ty + tagH - 4 * u} fill={color} fontSize={fontSize} fontFamily="ui-monospace, monospace" fontWeight={600}>
          {text}
        </text>
      </g>
    );
  };

  return (
    <figure className="min-w-0 space-y-1.5">
      <div className="relative rounded-md border border-border bg-zinc-950 overflow-hidden">
        <svg viewBox={`${cx1} ${cy1} ${cw} ${ch}`} className="w-full h-auto block aspect-[16/10]" preserveAspectRatio="xMidYMid meet">
          <image
            href={imageUrl}
            x={0}
            y={0}
            width={imgW}
            height={imgH}
            preserveAspectRatio="none"
            style={brighten ? { filter: "brightness(1.55) contrast(1.08)" } : undefined}
          />
          {spec.edges?.map((e) => {
            const sw = 4 * u;
            const pts =
              e.side === "left"
                ? [0 + sw / 2, cy1, 0 + sw / 2, cy2]
                : e.side === "right"
                ? [imgW - sw / 2, cy1, imgW - sw / 2, cy2]
                : e.side === "top"
                ? [cx1, 0 + sw / 2, cx2, 0 + sw / 2]
                : [cx1, imgH - sw / 2, cx2, imgH - sw / 2];
            return <line key={e.side} x1={pts[0]} y1={pts[1]} x2={pts[2]} y2={pts[3]} stroke={COLOR.alert} strokeWidth={sw} />;
          })}
          {spec.overlays.map((o) => (
            <rect
              key={o.key}
              x={o.box[0]}
              y={o.box[1]}
              width={Math.max(1, o.box[2] - o.box[0])}
              height={Math.max(1, o.box[3] - o.box[1])}
              fill="none"
              stroke={o.color}
              strokeWidth={2}
              vectorEffect="non-scaling-stroke"
              strokeDasharray={o.dashed ? "6 4" : undefined}
            />
          ))}
          {spec.overlays
            .filter((o) => o.label)
            .map((o) => {
              const above = o.box[1] - tagH - 2 * u;
              const below = o.box[3] + 2 * u;
              const y = o.labelBelow ? (below + tagH <= cy2 ? below : above) : above >= cy1 ? above : below;
              return renderTag(o.label as string, o.color, o.box[0], y, `tag-${o.key}`);
            })}
          {spec.cornerTag && renderTag(spec.cornerTag.text, spec.cornerTag.color, cx1 + 4 * u, cy1 + 4 * u, "corner")}
        </svg>
        <span className="absolute left-1.5 bottom-1.5 px-1.5 py-0.5 rounded bg-zinc-950/80 text-[10px] font-mono text-zinc-300 border border-zinc-800">
          {title}
        </span>
      </div>
      <figcaption className="text-[11px] text-muted-foreground leading-snug">{spec.caption}</figcaption>
    </figure>
  );
}

function boxSize(b: Box): string {
  return `${Math.round(b[2] - b[0])}x${Math.round(b[3] - b[1])}px`;
}

function humanTag(a: BBoxAnnotation): string {
  const flags = [a.occluded ? "occ" : "", a.truncated ? "trunc" : ""].filter(Boolean).join(",");
  return `#${a.ann_id} ${a.category}${flags ? ` [${flags}]` : ""}`;
}

/** Build the 3 panel specs (raw / annotator / AI evidence) for one suspect reason. */
function buildEvidence(frame: FrameDetail, boxes: BBoxAnnotation[], r: SuspectReason, t: TFn) {
  const W = frame.width;
  const H = frame.height;
  const ann = r.annotation_id !== null ? boxes.find((b) => b.ann_id === r.annotation_id) ?? null : null;
  const hint: Box = (r.bbox_hint ?? ann?.bbox ?? [0, 0, W, H]) as Box;
  const ref: Box = (ann?.bbox ?? hint) as Box;
  const pred = findMatchingPrediction(frame.consensus_predictions, ref, r.target_class || null);

  // Duplicate partners have near-identical size, so keep them fully inside the zoom window.
  const dupPartners =
    r.issue_type === "DUPLICATE_BOX" && ann
      ? boxes.filter((b) => b.ann_id !== ann.ann_id && iou(ann.bbox, b.bbox) >= 0.3)
      : [];

  const union: Box[] = [hint];
  if (ann) union.push(ann.bbox);
  if (pred) union.push(pred.bbox);
  for (const b of dupPartners) union.push(b.bbox);
  const crop = computeCropRect(union, W, H);

  // Panel 2: what the annotator submitted
  let human: PanelSpec;
  if (r.annotation_id !== null && !ann) {
    human = {
      overlays: [{ key: "h", box: hint, color: COLOR.hint, dashed: true }],
      cornerTag: { text: t("Removed in draft"), color: COLOR.hint },
      caption: t("Box #{id} is no longer in the current draft", { id: r.annotation_id }),
    };
  } else if (!ann && r.issue_type === "MISSING_OBJECT") {
    human = {
      overlays: [{ key: "h", box: hint, color: COLOR.alert, dashed: true }],
      cornerTag: { text: t("No annotator box"), color: COLOR.alert },
      caption: t("No label here — AI suspects a missing '{cls}'", { cls: r.target_class || "object" }),
    };
  } else if (!ann && r.issue_type === "ACCIDENTAL_DELETION") {
    human = {
      overlays: [{ key: "h", box: hint, color: COLOR.alert, dashed: true }],
      cornerTag: { text: t("Deleted by annotator"), color: COLOR.alert },
      caption: t("Pre-label '{cls}' was removed in the submission", { cls: r.target_class || "object" }),
    };
  } else if (ann) {
    human = {
      overlays: [{ key: "h", box: ann.bbox, color: COLOR.human, label: humanTag(ann) }],
      caption: `${humanTag(ann)} · ${boxSize(ann.bbox)}`,
    };
  } else {
    human = {
      overlays: [{ key: "h", box: hint, color: COLOR.hint }],
      caption: t("Suspect region (no linked annotation)"),
    };
  }

  // Panel 3: AI / rule evidence, specific to each defect type
  const ai: PanelSpec = { overlays: [], caption: t("No AI box to compare") };
  const predLabel = pred ? `AI ${pred.category} ${(pred.confidence * 100).toFixed(0)}%` : "";
  const target: Box = (ann?.bbox ?? hint) as Box;

  switch (r.issue_type) {
    case "BOUNDARY_MISMATCH": {
      if (ann) ai.overlays.push({ key: "h", box: ann.bbox, color: COLOR.human, dashed: true });
      if (pred) {
        const v = iou(ref, pred.bbox);
        ai.overlays.push({ key: "p", box: pred.bbox, color: COLOR.ai, label: `${predLabel} · IoU ${v.toFixed(2)}` });
        ai.caption = t("Dashed blue: annotator · Green: AI consensus (IoU {iou})", { iou: v.toFixed(2) });
      } else {
        ai.caption = t("No reference AI box matched");
      }
      break;
    }
    case "CLASS_CONFUSION": {
      if (ann) ai.overlays.push({ key: "h", box: ann.bbox, color: COLOR.human, dashed: true });
      if (pred) {
        ai.overlays.push({ key: "p", box: pred.bbox, color: COLOR.ai, label: predLabel });
        ai.caption = t("Annotator '{a}' vs AI '{b}' ({conf}%)", { a: ann?.category ?? "?", b: pred.category, conf: (pred.confidence * 100).toFixed(0) });
      } else {
        ai.overlays.push({ key: "t", box: target, color: COLOR.neighbor });
        ai.caption = t("Suggested class: '{cls}'", { cls: r.target_class });
      }
      break;
    }
    case "MISSING_OBJECT":
    case "ACCIDENTAL_DELETION": {
      const box = (pred?.bbox ?? hint) as Box;
      const label = pred ? predLabel : `AI ${r.target_class || "object"}`;
      ai.overlays.push({ key: "p", box, color: COLOR.alert, dashed: true, label });
      ai.caption = pred
        ? t("AI detects '{cls}' ({conf}%, {votes} votes)", { cls: pred.category, conf: (pred.confidence * 100).toFixed(0), votes: pred.votes })
        : r.issue_type === "ACCIDENTAL_DELETION"
        ? t("Pre-label box '{cls}' was deleted", { cls: r.target_class })
        : t("AI detects '{cls}'", { cls: r.target_class });
      break;
    }
    case "TRUNCATION_CONFLICT": {
      ai.overlays.push({ key: "t", box: target, color: COLOR.attribute });
      const m = 4;
      const edges: EdgeMark[] = [];
      if (target[0] <= m && crop[0] <= 0.5) edges.push({ side: "left" });
      if (target[1] <= m && crop[1] <= 0.5) edges.push({ side: "top" });
      if (target[2] >= W - m && crop[2] >= W - 0.5) edges.push({ side: "right" });
      if (target[3] >= H - m && crop[3] >= H - 0.5) edges.push({ side: "bottom" });
      ai.edges = edges;
      const names = edges.map((e) => t(e.side)).join(", ") || t("near border");
      ai.cornerTag = { text: t("Touches image edge ({edges})", { edges: names }), color: COLOR.alert };
      ai.caption = t("Red bar: image border touched ({edges}) but truncated = false", { edges: names });
      break;
    }
    case "DUPLICATE_BOX": {
      for (const b of dupPartners) {
        ai.overlays.push({ key: `d${b.ann_id}`, box: b.bbox, color: COLOR.neighbor, dashed: true, label: humanTag(b), labelBelow: true });
      }
      ai.overlays.push({ key: "t", box: target, color: COLOR.attribute, label: ann ? humanTag(ann) : undefined });
      ai.caption = dupPartners.length
        ? t("Box #{id} overlaps {others} on the same object (IoU {iou})", {
            id: ann?.ann_id ?? "?",
            others: dupPartners.map((b) => `#${b.ann_id}`).join(", "),
            iou: iou(target, dupPartners[0].bbox).toFixed(2),
          })
        : t("Duplicate geometry rule flagged this box");
      break;
    }
    case "OCCLUSION_CONFLICT": {
      let n = 0;
      for (const o of boxes) {
        if (ann && o.ann_id === ann.ann_id) continue;
        if (!overlaps(target, o.bbox)) continue;
        n += 1;
        ai.overlays.push({ key: `n${o.ann_id}`, box: o.bbox, color: COLOR.neighbor, dashed: true });
      }
      ai.overlays.push({ key: "t", box: target, color: COLOR.attribute, label: ann ? humanTag(ann) : undefined });
      if (n > 0) {
        ai.caption = t("Dashed amber: {n} box(es) overlapping this object, occluded = false", { n });
      } else if (pred) {
        ai.overlays.push({ key: "p", box: pred.bbox, color: COLOR.ai, dashed: true });
        ai.caption = t("AI {cls} ({conf}%)", { cls: pred.category, conf: (pred.confidence * 100).toFixed(0) });
      } else {
        ai.caption = t("Geometry rule flagged this box");
      }
      break;
    }
    default: {
      ai.overlays.push({ key: "t", box: target, color: COLOR.neighbor });
      if (pred) {
        ai.overlays.push({ key: "p", box: pred.bbox, color: COLOR.ai, dashed: true, label: predLabel });
        ai.caption = t("AI {cls} ({conf}%) for reference", { cls: pred.category, conf: (pred.confidence * 100).toFixed(0) });
      } else {
        ai.caption = t("Rule-based signal ({code})", { code: r.issue_type });
      }
    }
  }

  const raw: PanelSpec = {
    overlays: [],
    caption: t("Zoomed crop · {w}x{h}px", { w: Math.round(crop[2] - crop[0]), h: Math.round(crop[3] - crop[1]) }),
  };
  return { crop, raw, human, ai };
}

export function DefectZoomComparison({
  frame,
  draftBoxes,
  isBusy,
  hoveredReasonIdx,
  onHoverReason,
  onSelectBoxId,
  onSmartFixReason,
}: {
  frame: FrameDetail;
  draftBoxes: BBoxAnnotation[];
  isBusy: boolean;
  hoveredReasonIdx: number | null;
  onHoverReason: (idx: number | null) => void;
  onSelectBoxId: (annId: number | null) => void;
  onSmartFixReason: (reasonIdx: number) => void;
}) {
  const { t, lang } = useI18n();
  const isDark = frame.scene_attrs.timeofday === "night" || frame.scene_attrs.brightness < 85;
  const [brightenOverride, setBrightenOverride] = useState<boolean | null>(null);
  const brighten = brightenOverride ?? isDark;

  const evidence = useMemo(
    () => frame.reasons.map((r) => ({ r, ...buildEvidence(frame, draftBoxes, r, t) })),
    [frame, draftBoxes, t]
  );

  if (frame.reasons.length === 0) return null;

  return (
    <section className="rounded-lg border border-border bg-card overflow-hidden">
      <div className="px-3 py-2.5 border-b border-border bg-muted/30 flex items-center gap-2 text-xs">
        <Crosshair className="w-3.5 h-3.5 text-muted-foreground" strokeWidth={1.75} />
        <span className="font-semibold">{t("Defect Evidence · Zoom Comparison")}</span>
        <span className="font-mono text-muted-foreground tabular-nums">{t("{n} findings", { n: frame.reasons.length })}</span>
        <div className="ml-auto flex items-center gap-3">
          <span className="hidden md:inline-flex items-center gap-3 text-[11px] text-muted-foreground">
            <Legend color={COLOR.human} label={t("Annotator")} />
            <Legend color={COLOR.ai} label={t("AI consensus")} />
            <Legend color={COLOR.alert} label={t("Missing / edge")} dashed />
            <Legend color={COLOR.neighbor} label={t("Neighbor")} dashed />
          </span>
          <ZincButton
            size="xs"
            variant={brighten ? "primary" : "outline"}
            onClick={() => setBrightenOverride(!brighten)}
            title={t("Brighten dark / night crops for inspection (display only)")}
          >
            <Sun className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Brighten")}</span>
          </ZincButton>
        </div>
      </div>

      <div className="p-3 space-y-3">
        {evidence.map(({ r, crop, raw, human, ai }, i) => (
          <article
            key={`${r.index}-${r.issue_type}-${r.annotation_id}`}
            onMouseEnter={() => onHoverReason(r.index)}
            onMouseLeave={() => onHoverReason(null)}
            className={`rounded-md border bg-background p-3 space-y-2.5 transition-colors ${
              hoveredReasonIdx === r.index ? "border-foreground/40" : "border-border"
            }`}
          >
            <header className="flex items-start gap-2">
              <span className="font-mono text-[11px] text-muted-foreground tabular-nums pt-0.5">[{i + 1}]</span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono font-semibold text-xs">{r.issue_type}</span>
                  <TierBadge tier={r.severity} score={r.risk_contribution} />
                </div>
                <p className="text-xs text-muted-foreground leading-snug mt-1">
                  {reasonText(lang, r)}
                </p>
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                {r.annotation_id !== null && (
                  <ZincButton size="xs" variant="ghost" onClick={() => onSelectBoxId(r.annotation_id)}>
                    <span>{t("Select #{id}", { id: r.annotation_id ?? "" })}</span>
                  </ZincButton>
                )}
                <ZincButton size="xs" variant="outline" disabled={isBusy} onClick={() => onSmartFixReason(r.index)}>
                  <Check className="w-3.5 h-3.5" strokeWidth={2} />
                  <span>{smartFixLabel(t, r.issue_type, r.smart_fix)}</span>
                </ZincButton>
              </div>
            </header>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
              <ZoomPanel imageUrl={frame.image_url} imgW={frame.width} imgH={frame.height} crop={crop} spec={raw} brighten={brighten} title={t("1 · Raw")} />
              <ZoomPanel imageUrl={frame.image_url} imgW={frame.width} imgH={frame.height} crop={crop} spec={human} brighten={brighten} title={t("2 · Annotator")} />
              <ZoomPanel imageUrl={frame.image_url} imgW={frame.width} imgH={frame.height} crop={crop} spec={ai} brighten={brighten} title={t("3 · AI evidence")} />
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

function Legend({ color, label, dashed }: { color: string; label: string; dashed?: boolean }) {
  return (
    <span className="inline-flex items-center gap-1">
      <svg width="14" height="8" aria-hidden>
        <line x1="0" y1="4" x2="14" y2="4" stroke={color} strokeWidth="2" strokeDasharray={dashed ? "3 2" : undefined} />
      </svg>
      {label}
    </span>
  );
}
