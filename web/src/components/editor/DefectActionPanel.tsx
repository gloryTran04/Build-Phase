import { Check, ExternalLink, ShieldCheck, ThumbsDown, ThumbsUp, Wand2 } from "lucide-react";
import type { FrameDetail } from "../../types/qc";
import { TierBadge, ZincButton } from "../ui/Primitives";
import { reasonText, smartFixLabel, useI18n } from "../../i18n";

export function DefectActionPanel({
  frame,
  isBusy,
  onHoverReason,
  onSelectBoxId,
  onSmartFixReason,
  onSmartFixAll,
  onFeedback,
}: {
  frame: FrameDetail;
  isBusy: boolean;
  onHoverReason: (idx: number | null) => void;
  onSelectBoxId: (annId: number | null) => void;
  onSmartFixReason: (reasonIdx: number) => void;
  onSmartFixAll: () => void;
  onFeedback: (verdict: string, dismissPatternKey?: string) => void;
}) {
  const { t, lang } = useI18n();
  const sa = frame.scene_attrs;

  return (
    <div className="rounded-lg border border-border bg-card flex flex-col overflow-hidden h-full">
      {/* Frame Risk Score & Metadata Header */}
      <div className="p-3 border-b border-border bg-muted/30 space-y-2">
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <div className="font-mono font-semibold text-xs truncate" title={frame.image_id}>
              #{frame.rank} · {frame.image_id}
            </div>
            <div className="text-[11px] text-muted-foreground font-mono tabular-nums mt-0.5">
              CVAT F#{frame.cvat_frame} · {sa.annotator_id} · {frame.domain}
            </div>
          </div>
          <TierBadge
            tier={frame.priority_tier}
            score={frame.risk_score}
            isCleanOverride={frame.reasons.length === 0}
          />
        </div>

        <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
          <span className="px-1.5 py-0.5 rounded border border-border bg-background font-mono">
            {sa.weather} / {sa.timeofday}
          </span>
          <span className="px-1.5 py-0.5 rounded border border-border bg-background font-mono tabular-nums">
            lum {sa.brightness}
          </span>
          <a
            href={frame.cvat_url}
            target="_blank"
            rel="noreferrer"
            className="ml-auto inline-flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
          >
            <span>{t("Open CVAT")}</span>
            <ExternalLink className="w-3 h-3" />
          </a>
        </div>
      </div>

      {/* Pinpointed Defect Findings List */}
      <div className="p-2.5 space-y-2 overflow-y-auto flex-1 max-h-[420px]">
        {frame.reasons.length === 0 ? (
          <div className="p-5 rounded-md border border-dashed border-border text-center space-y-1.5">
            <ShieldCheck className="w-6 h-6 mx-auto text-emerald-500" strokeWidth={1.75} />
            <div className="font-semibold text-xs">{t("Zero Defect Signals Remaining")}</div>
            <div className="text-xs text-muted-foreground">
              {t("All 12 defect detectors passed on this frame.")}
            </div>
          </div>
        ) : (
          frame.reasons.map((r) => (
            <div
              key={`${r.index}-${r.issue_type}-${r.annotation_id}`}
              onMouseEnter={() => onHoverReason(r.index)}
              onMouseLeave={() => onHoverReason(null)}
              onClick={() => {
                if (r.annotation_id !== null) onSelectBoxId(r.annotation_id);
              }}
              className="p-2.5 rounded-md border border-border bg-background hover:border-foreground/30 transition-colors space-y-2 cursor-pointer"
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="font-mono font-semibold text-xs">{r.issue_type}</span>
                <TierBadge tier={r.severity} score={r.risk_contribution} />
              </div>

              <p className="text-xs text-muted-foreground leading-snug">
                {reasonText(lang, r)}
              </p>

              <div className="flex items-center gap-1.5 pt-0.5">
                <ZincButton
                  size="xs"
                  variant="outline"
                  disabled={isBusy}
                  onClick={(e) => {
                    e.stopPropagation();
                    onSmartFixReason(r.index);
                  }}
                  className="flex-1"
                >
                  <Check className="w-3.5 h-3.5" strokeWidth={2} />
                  <span>{smartFixLabel(t, r.issue_type, r.smart_fix)}</span>
                </ZincButton>

                {r.pattern_key && (
                  <ZincButton
                    size="xs"
                    variant="ghost"
                    disabled={isBusy}
                    title={t("Suppress false-alarm pattern '{p}' across batch", { p: r.pattern_key })}
                    onClick={(e) => {
                      e.stopPropagation();
                      onFeedback("false_alarm", r.pattern_key);
                    }}
                  >
                    <span>{t("Mute Pattern")}</span>
                  </ZincButton>
                )}
              </div>
            </div>
          ))
        )}
      </div>

      {/* Bottom Smart-Fix All & Online Active Learning Controls */}
      <div className="p-2.5 border-t border-border bg-muted/30 space-y-2">
        {frame.reasons.length > 0 && (
          <ZincButton
            variant="primary"
            disabled={isBusy}
            onClick={onSmartFixAll}
            className="w-full"
          >
            <Wand2 className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Apply All Smart Fixes ({n})", { n: frame.reasons.length })}</span>
          </ZincButton>
        )}

        <div className="grid grid-cols-2 gap-1.5">
          <ZincButton
            size="xs"
            variant={frame.reviewer_verdict === "confirmed_bug" ? "primary" : "outline"}
            disabled={isBusy}
            onClick={() => onFeedback("confirmed_bug")}
            title={t("Online Active Learning: Boost similar defect patterns across queue")}
          >
            <ThumbsUp className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Confirm Defect")}</span>
          </ZincButton>

          <ZincButton
            size="xs"
            variant={frame.reviewer_verdict === "clean_pass" ? "primary" : "outline"}
            disabled={isBusy}
            onClick={() => onFeedback("clean_pass")}
            title={t("Online Active Learning: Mark clean / down-weight false alarm")}
          >
            <ThumbsDown className="w-3.5 h-3.5" strokeWidth={1.75} />
            <span>{t("Mark Clean Pass")}</span>
          </ZincButton>
        </div>
      </div>
    </div>
  );
}
