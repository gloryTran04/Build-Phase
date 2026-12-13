import React, { useEffect, useRef, useState } from "react";
import { Check, PlusCircle, RotateCcw } from "lucide-react";
import type { DetectorAuditRow, PriorityTier } from "../../types/qc";
import { useI18n } from "../../i18n";

export function TierBadge({
  tier,
  score,
  isCleanOverride,
}: {
  tier: PriorityTier;
  score?: number;
  isCleanOverride?: boolean;
}) {
  const effectiveLabel = isCleanOverride || (tier === "LOW" && (score ?? 0) <= 10) ? "CLEAN" : tier;
  let cls =
    "bg-emerald-500/10 text-emerald-700 border-emerald-500/30 dark:text-emerald-300 dark:border-emerald-500/30";
  if (effectiveLabel === "CRITICAL") {
    cls =
      "bg-red-500/10 text-red-700 border-red-500/30 dark:text-red-300 dark:border-red-500/30";
  } else if (effectiveLabel === "HIGH") {
    cls =
      "bg-amber-500/10 text-amber-700 border-amber-500/30 dark:text-amber-300 dark:border-amber-500/30";
  } else if (effectiveLabel === "MEDIUM") {
    cls =
      "bg-sky-500/10 text-sky-700 border-sky-500/30 dark:text-sky-300 dark:border-sky-500/30";
  }

  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded border text-xs font-mono font-semibold tabular-nums whitespace-nowrap ${cls}`}
    >
      {score !== undefined && <span>{score.toFixed(1)}</span>}
      <span>{effectiveLabel}</span>
    </span>
  );
}

export function ZincButton({
  children,
  variant = "outline",
  size = "sm",
  className = "",
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: "primary" | "outline" | "ghost" | "dashed" | "destructive";
  size?: "xs" | "sm" | "md";
}) {
  const sizeCls =
    size === "xs"
      ? "h-7 px-2 text-xs"
      : size === "md"
      ? "h-9 px-3.5 text-[13px]"
      : "h-8 px-2.5 text-xs";

  let varCls = "border border-border bg-background text-foreground hover:bg-accent";
  if (variant === "primary") {
    varCls = "border border-primary bg-primary text-primary-foreground hover:opacity-90";
  } else if (variant === "ghost") {
    varCls = "border border-transparent bg-transparent text-muted-foreground hover:text-foreground hover:bg-accent";
  } else if (variant === "dashed") {
    varCls = "border border-dashed border-border bg-background text-foreground hover:bg-accent";
  } else if (variant === "destructive") {
    varCls = "border border-red-500/40 bg-red-500/10 text-red-600 dark:text-red-300 hover:bg-red-500/20";
  }

  return (
    <button
      className={`inline-flex items-center justify-center gap-1.5 rounded-md font-medium transition-colors disabled:opacity-45 disabled:pointer-events-none whitespace-nowrap ${sizeCls} ${varCls} ${className}`}
      {...rest}
    >
      {children}
    </button>
  );
}

export function FacetedDetectorPopover({
  auditRows,
  selected,
  onChange,
}: {
  auditRows: DetectorAuditRow[];
  selected: string[];
  onChange: (codes: string[]) => void;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, []);

  const toggleCode = (code: string) => {
    if (selected.includes(code)) {
      onChange(selected.filter((c) => c !== code));
    } else {
      onChange([...selected, code]);
    }
  };

  return (
    <div ref={ref} className="relative">
      <ZincButton variant="dashed" onClick={() => setOpen((o) => !o)}>
        <PlusCircle className="w-3.5 h-3.5" strokeWidth={1.75} />
        <span>{t("Defect Detectors")}</span>
        <span className="ml-1 px-1.5 py-0.2 rounded bg-muted text-foreground font-mono text-xs tabular-nums">
          {selected.length === 0 ? t("All 12") : `${selected.length} / 12`}
        </span>
      </ZincButton>

      {open && (
        <div className="absolute left-0 top-9 z-40 w-80 rounded-lg border border-border bg-popover text-popover-foreground shadow-xl p-2">
          <div className="flex items-center justify-between px-2 py-1.5 border-b border-border text-xs">
            <span className="font-semibold">{t("12 Defect Detectors")}</span>
            {selected.length > 0 && (
              <button
                onClick={() => onChange([])}
                className="inline-flex items-center gap-1 text-muted-foreground hover:text-foreground"
              >
                <RotateCcw className="w-3 h-3" />
                {t("Clear filter")}
              </button>
            )}
          </div>
          <div className="max-h-72 overflow-y-auto py-1 space-y-0.5">
            {auditRows.map((d) => {
              const active = selected.includes(d.code);
              return (
                <button
                  key={d.code}
                  type="button"
                  onClick={() => toggleCode(d.code)}
                  className="w-full flex items-center justify-between px-2 py-1.5 rounded text-left hover:bg-accent transition-colors"
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <span
                      className={`w-4 h-4 rounded-sm border flex items-center justify-center flex-shrink-0 ${
                        active
                          ? "bg-primary border-primary text-primary-foreground"
                          : "border-border bg-background"
                      }`}
                    >
                      {active && <Check className="w-3 h-3" strokeWidth={2.5} />}
                    </span>
                    <span className="truncate">
                      <span className="font-mono text-xs block leading-tight">{d.code}</span>
                      <span className="text-[11px] text-muted-foreground block leading-tight">
                        {t(d.family)}
                      </span>
                    </span>
                  </span>
                  <span className="font-mono text-xs text-muted-foreground tabular-nums ml-2">
                    {d.flagged_frames}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
