import { useEffect, useState, type ReactNode } from "react";
import { AlertTriangle, Check, Circle, Loader2, ShieldCheck } from "lucide-react";
import { useI18n } from "../../i18n";
import { BROWSER_BACKEND, subscribeBoot } from "../../runtime/browserBackend";
import type { BootProgress } from "../../runtime/protocol";
import { ZincButton } from "../ui/Primitives";

const STEPS: { stage: BootProgress["stage"]; label: string }[] = [
  { stage: "runtime", label: "Python runtime (WebAssembly)" },
  { stage: "packages", label: "Scientific libraries (NumPy, pandas, scikit-learn)" },
  { stage: "data", label: "Annotations, ensemble predictions and ranker" },
  { stage: "dataset", label: "Loading 2,000 frames and scoring the queue" },
];
const ORDER = ["runtime", "packages", "data", "dataset", "ready"];

/** Serverless build only: hold the app until the in-browser Python backend is up. */
export function BrowserBootGate({ children }: { children: ReactNode }) {
  if (!BROWSER_BACKEND) return <>{children}</>;
  return <Gate>{children}</Gate>;
}

function Gate({ children }: { children: ReactNode }) {
  const { t } = useI18n();
  const [p, setP] = useState<BootProgress>({ stage: "runtime" });
  const [errorStage, setErrorStage] = useState<string>("runtime");
  const [elapsed, setElapsed] = useState(0);

  useEffect(
    () =>
      subscribeBoot((next) => {
        setP((prev) => {
          if (next.stage === "error") setErrorStage(prev.stage);
          return next;
        });
      }),
    []
  );
  useEffect(() => {
    if (p.stage === "ready" || p.stage === "error") return;
    const id = window.setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => window.clearInterval(id);
  }, [p.stage]);

  if (p.stage === "ready") return <>{children}</>;

  const current = ORDER.indexOf(p.stage === "error" ? errorStage : p.stage);
  return (
    <div className="min-h-screen bg-background text-foreground flex items-center justify-center p-4">
      <div className="w-full max-w-md rounded-lg border border-border bg-card p-6 space-y-5">
        <div className="space-y-1">
          <h1 className="text-base font-semibold tracking-tight">SpotlightQC</h1>
          <p className="text-xs text-muted-foreground">
            {t("Browser edition: the scoring engine runs on this device. Files you upload never leave your browser.")}
          </p>
        </div>

        <ol className="space-y-2.5">
          {STEPS.map((s, i) => {
            const done = i < current;
            const active = i === current;
            const failed = active && p.stage === "error";
            return (
              <li key={s.stage} className="flex items-start gap-2.5 text-sm">
                {failed ? (
                  <AlertTriangle className="w-4 h-4 mt-0.5 text-destructive shrink-0" strokeWidth={1.75} />
                ) : done ? (
                  <Check className="w-4 h-4 mt-0.5 text-foreground shrink-0" strokeWidth={1.75} />
                ) : active ? (
                  <Loader2 className="w-4 h-4 mt-0.5 animate-spin text-foreground shrink-0" strokeWidth={1.75} />
                ) : (
                  <Circle className="w-4 h-4 mt-0.5 text-muted-foreground/50 shrink-0" strokeWidth={1.75} />
                )}
                <div className="flex-1 min-w-0">
                  <div className={done || active ? "text-foreground" : "text-muted-foreground"}>{t(s.label)}</div>
                  {active && p.stage === "data" && p.total > 0 && (
                    <div className="mt-1.5 space-y-1">
                      <div className="h-1.5 rounded-full bg-muted overflow-hidden">
                        <div
                          className="h-full bg-foreground transition-[width]"
                          style={{ width: `${Math.min(100, (p.done / p.total) * 100)}%` }}
                        />
                      </div>
                      <div className="text-[11px] font-mono text-muted-foreground">
                        {(p.done / 1e6).toFixed(1)} / {(p.total / 1e6).toFixed(1)} MB
                      </div>
                    </div>
                  )}
                </div>
              </li>
            );
          })}
        </ol>

        {p.stage === "error" ? (
          <div className="space-y-3">
            <p className="text-xs text-destructive break-words">{p.message}</p>
            <ZincButton variant="outline" size="sm" onClick={() => window.location.reload()}>
              {t("Retry")}
            </ZincButton>
          </div>
        ) : (
          <div className="flex items-start gap-2 text-[11px] text-muted-foreground border-t border-border pt-3">
            <ShieldCheck className="w-3.5 h-3.5 mt-px shrink-0" strokeWidth={1.75} />
            <span>
              {t("First visit downloads about 90 MB and takes 40-90 s; later visits reuse the browser cache.")}{" "}
              <span className="font-mono">{elapsed}s</span>
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
