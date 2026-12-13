import React, { useEffect, useMemo, useState } from "react";
import { BookOpenCheck, FileText, RotateCcw, SlidersHorizontal, Upload } from "lucide-react";
import { qcApi, type GuidelineDocxResult, type GuidelineProfile, type GuidelineState } from "../api/client";
import { ZincButton } from "../components/ui/Primitives";
import { useI18n } from "../i18n";

const TEAM_CLASSES = ["car", "traffic sign", "traffic light", "pedestrian", "truck", "bus"];

const CHECKS: { code: string; label: string }[] = [
  { code: "MISSING_OBJECT", label: "Missing Object" },
  { code: "CLASS_CONFUSION", label: "Class Confusion" },
  { code: "BOUNDARY_MISMATCH", label: "Tight / Loose Boundary" },
  { code: "GHOST_BOX", label: "Ghost / Hallucinated Box" },
  { code: "OCCLUSION_CONFLICT", label: "Unflagged Occlusion" },
  { code: "TRUNCATION_CONFLICT", label: "Unflagged Border Truncation" },
  { code: "DUPLICATE_BOX", label: "Duplicate Overlapping Box" },
  { code: "PERSPECTIVE_OUTLIER", label: "Perspective / Aspect Outlier" },
];

type NumKey =
  | "min_box_px"
  | "good_boundary_iou"
  | "boundary_sym4_min"
  | "boundary_min_conf"
  | "duplicate_iou_threshold"
  | "occ_min_overlap_ratio"
  | "trunc_margin_px"
  | "detector_conf_floor"
  | "night_conf_shift"
  | "rain_conf_shift";

const NUM_FIELDS: { key: NumKey; label: string; hint: string; step: number; min: number; max: number }[] = [
  { key: "min_box_px", label: "Minimum object size (px)", hint: "0 = every size. Missing objects smaller than N x N px are not flagged.", step: 1, min: 0, max: 128 },
  { key: "good_boundary_iou", label: "Good boundary IoU", hint: "Box vs detector IoU below this counts as loose / tight.", step: 0.01, min: 0.3, max: 0.9 },
  { key: "boundary_sym4_min", label: "4-edge offset ratio", hint: "All 4 edges off by at least this ratio in the same direction.", step: 0.005, min: 0.02, max: 0.3 },
  { key: "boundary_min_conf", label: "Boundary min detector confidence", hint: "Only trust detector boxes above this confidence.", step: 0.01, min: 0.3, max: 0.95 },
  { key: "duplicate_iou_threshold", label: "Duplicate IoU", hint: "Same-class boxes overlapping above this IoU are duplicates.", step: 0.01, min: 0.4, max: 0.95 },
  { key: "occ_min_overlap_ratio", label: "Occlusion overlap ratio", hint: "Overlap needed before a box must be marked occluded.", step: 0.01, min: 0.05, max: 0.9 },
  { key: "trunc_margin_px", label: "Truncation border margin (px)", hint: "Boxes this close to the image border must be marked truncated.", step: 0.5, min: 0, max: 32 },
  { key: "detector_conf_floor", label: "Detector confidence floor", hint: "0.68 keeps the tuned per-class floors; lower = more alerts.", step: 0.01, min: 0.3, max: 0.95 },
  { key: "night_conf_shift", label: "Night confidence shift", hint: "Extra confidence required at night.", step: 0.01, min: 0, max: 0.4 },
  { key: "rain_conf_shift", label: "Rain confidence shift", hint: "Extra confidence required in rain.", step: 0.01, min: 0, max: 0.4 },
];

export function GuidelinePage({ onApplied }: { onApplied: (msg: string) => void }) {
  const { t } = useI18n();
  const [state, setState] = useState<GuidelineState | null>(null);
  const [draft, setDraft] = useState<GuidelineProfile | null>(null);
  const [presetKey, setPresetKey] = useState<string>("");
  const [docx, setDocx] = useState<GuidelineDocxResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");

  useEffect(() => {
    qcApi
      .getGuideline()
      .then((s) => {
        setState(s);
        setDraft(s.active);
        setPresetKey(s.is_default ? "default" : "");
      })
      .catch((err) => setStatus(t("Could not load guideline: {err}", { err: (err as Error).message })));
  }, [t]);

  const allClasses = draft ? draft.allowed_classes.length === 0 : true;

  const dirty = useMemo(
    () => !!state && !!draft && JSON.stringify(state.active) !== JSON.stringify(draft),
    [state, draft]
  );

  const update = (patch: Partial<GuidelineProfile>) => setDraft((d) => (d ? { ...d, ...patch } : d));

  const choosePreset = (key: string) => {
    setPresetKey(key);
    setDocx(null);
    if (state && state.presets[key]) setDraft({ ...state.presets[key] });
  };

  const toggleClass = (cls: string) => {
    if (!draft) return;
    const cur = draft.allowed_classes.length === 0 ? [...TEAM_CLASSES] : [...draft.allowed_classes];
    const next = cur.includes(cls) ? cur.filter((c) => c !== cls) : [...cur, cls];
    update({ allowed_classes: next.length === TEAM_CLASSES.length && TEAM_CLASSES.every((c) => next.includes(c)) ? [] : next });
  };

  const handleDocx = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setBusy(true);
    setStatus(t("Reading guideline {name}...", { name: file.name }));
    try {
      const res = await qcApi.parseGuidelineDocx(file);
      setDocx(res);
      setDraft(res.profile);
      setPresetKey("");
      setStatus(t("Extracted rules from {name}. Review them, then apply.", { name: file.name }));
    } catch (err) {
      setStatus(t("Guideline error: {err}", { err: (err as Error).message }));
    } finally {
      setBusy(false);
    }
  };

  const apply = async (profile: GuidelineProfile | null) => {
    setBusy(true);
    setStatus(t("Rescoring the active dataset with the guideline..."));
    try {
      const res = await qcApi.applyGuideline(profile);
      setState(res);
      setDraft(res.active);
      if (!profile) setPresetKey("default");
      const msg = t("Guideline '{name}' applied: {n} of {total} frames flagged ({s}s).", {
        name: res.active.name,
        n: res.flagged_frames ?? 0,
        total: res.total_frames ?? 0,
        s: res.elapsed_sec ?? 0,
      });
      setStatus(msg);
      onApplied(msg);
    } catch (err) {
      setStatus(t("Guideline error: {err}", { err: (err as Error).message }));
    } finally {
      setBusy(false);
    }
  };

  if (!draft || !state) {
    return <div className="text-xs text-muted-foreground font-mono">{status || t("Loading guideline...")}</div>;
  }

  const unmapped = docx ? docx.unmapped_fields : state.unmapped_fields;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
      {/* Left: source of the profile */}
      <div className="space-y-4">
        <div className="rounded-lg border border-border bg-card p-5 space-y-3">
          <div className="flex items-center gap-2.5">
            <BookOpenCheck className="w-5 h-5 text-muted-foreground" strokeWidth={1.75} />
            <div>
              <div className="font-semibold text-[13px]">{t("Active guideline")}</div>
              <div className="text-xs text-muted-foreground">{t(state.active.name)}</div>
            </div>
          </div>
          <label className="block space-y-1 text-xs">
            <span className="text-muted-foreground">{t("Start from preset")}</span>
            <select
              value={presetKey}
              onChange={(e) => choosePreset(e.target.value)}
              className="w-full h-8 px-2 rounded-md border border-border bg-background"
            >
              <option value="" disabled>
                {t("Custom / imported")}
              </option>
              {Object.entries(state.presets).map(([k, p]) => (
                <option key={k} value={k}>
                  {t(p.name)}
                </option>
              ))}
            </select>
          </label>
          {presetKey && state.presets[presetKey]?.description && (
            <p className="text-[11px] text-muted-foreground">{t(state.presets[presetKey].description)}</p>
          )}
        </div>

        <div className="rounded-lg border border-border bg-card p-5 space-y-3">
          <div className="flex items-center gap-2.5">
            <FileText className="w-5 h-5 text-muted-foreground" strokeWidth={1.75} />
            <div>
              <div className="font-semibold text-[13px]">{t("Import guideline (.docx)")}</div>
              <div className="text-xs text-muted-foreground">
                {t("Reads the Bounding Box section only; polygon and polyline rules are ignored.")}
              </div>
            </div>
          </div>
          <label className="flex items-center justify-center gap-2 border border-dashed border-border rounded-lg p-4 text-xs hover:bg-accent/40 cursor-pointer transition-colors">
            <Upload className="w-4 h-4 text-muted-foreground" strokeWidth={1.75} />
            <span>{t("Select .docx file")}</span>
            <input type="file" accept=".docx" className="hidden" disabled={busy} onChange={handleDocx} />
          </label>
          {docx && (
            <dl className="grid grid-cols-[auto,1fr] gap-x-3 gap-y-1 text-[11px] font-mono">
              <dt className="text-muted-foreground">{t("Classes")}</dt>
              <dd>{docx.report.detected_bbox_classes.join(", ")}</dd>
              <dt className="text-muted-foreground">occluded</dt>
              <dd>{docx.report.check_occluded ? t("required") : t("not mentioned")}</dd>
              <dt className="text-muted-foreground">truncated</dt>
              <dd>{docx.report.check_truncated ? t("required") : t("not mentioned")}</dd>
              <dt className="text-muted-foreground">{t("Min size")}</dt>
              <dd>{docx.report.min_box_px > 0 ? `${docx.report.min_box_px}px` : t("none (every size)")}</dd>
              <dt className="text-muted-foreground">{t("CVAT issues")}</dt>
              <dd>{docx.report.cvat_issue_types.join(", ") || "-"}</dd>
            </dl>
          )}
        </div>

        {unmapped.length > 0 && (
          <div className="rounded-lg border border-border bg-muted/40 p-3 text-[11px] text-muted-foreground">
            {t("These guideline fields are kept but not used by this engine yet: {f}", { f: unmapped.join(", ") })}
          </div>
        )}
      </div>

      {/* Right: editable rules */}
      <div className="xl:col-span-2 rounded-lg border border-border bg-card p-5 space-y-5">
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2.5">
            <SlidersHorizontal className="w-5 h-5 text-muted-foreground" strokeWidth={1.75} />
            <div className="font-semibold text-[13px]">{t("Guideline rules")}</div>
          </div>
          <div className="flex items-center gap-2">
            <ZincButton disabled={busy || state.is_default} onClick={() => apply(null)}>
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{t("Reset to config.yaml")}</span>
            </ZincButton>
            <ZincButton variant="primary" disabled={busy || (!dirty && !docx)} onClick={() => apply(draft)}>
              <BookOpenCheck className="w-3.5 h-3.5" />
              <span>{busy ? t("Rescoring...") : t("Apply & rescore")}</span>
            </ZincButton>
          </div>
        </div>

        <section className="space-y-2">
          <div className="text-xs font-medium">{t("Classes in scope")}</div>
          <div className="flex flex-wrap gap-2">
            {TEAM_CLASSES.map((c) => {
              const on = allClasses || draft.allowed_classes.includes(c);
              return (
                <button
                  key={c}
                  type="button"
                  onClick={() => toggleClass(c)}
                  className={`h-7 px-2.5 rounded-md border text-xs font-mono transition-colors ${
                    on ? "border-foreground/40 bg-accent text-foreground" : "border-border text-muted-foreground"
                  }`}
                >
                  {c}
                </button>
              );
            })}
          </div>
          <p className="text-[11px] text-muted-foreground">
            {allClasses
              ? t("All classes in scope.")
              : t("Missing-object and class-confusion alerts only for the selected classes.")}
          </p>
        </section>

        <section className="space-y-2">
          <div className="text-xs font-medium">{t("Detectors")}</div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
            {CHECKS.map((c) => (
              <label key={c.code} className="flex items-center gap-2 text-xs">
                <input
                  type="checkbox"
                  checked={draft.enabled_checks[c.code] !== false}
                  onChange={(e) => update({ enabled_checks: { ...draft.enabled_checks, [c.code]: e.target.checked } })}
                />
                <span className="font-mono text-[11px] text-muted-foreground w-44 truncate">{c.code}</span>
                <span>{t(c.label)}</span>
              </label>
            ))}
          </div>
          <div className="flex gap-4 text-xs pt-1">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={draft.check_occluded} onChange={(e) => update({ check_occluded: e.target.checked })} />
              <span>{t("Guideline requires the occluded attribute")}</span>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={draft.check_truncated} onChange={(e) => update({ check_truncated: e.target.checked })} />
              <span>{t("Guideline requires the truncated attribute")}</span>
            </label>
          </div>
        </section>

        <section className="grid grid-cols-1 md:grid-cols-2 gap-x-5 gap-y-3">
          {NUM_FIELDS.map((f) => (
            <label key={f.key} className="block space-y-1 text-xs">
              <div className="flex justify-between">
                <span>{t(f.label)}</span>
                <span className="font-mono tabular-nums text-muted-foreground">{draft[f.key]}</span>
              </div>
              <input
                type="range"
                min={f.min}
                max={f.max}
                step={f.step}
                value={draft[f.key]}
                onChange={(e) => update({ [f.key]: Number(e.target.value) } as Partial<GuidelineProfile>)}
                className="w-full"
              />
              <span className="block text-[11px] text-muted-foreground">{t(f.hint)}</span>
            </label>
          ))}
        </section>

        {status && <div className="p-3 rounded-md border border-border bg-muted/40 font-mono text-xs">{status}</div>}
      </div>
    </div>
  );
}
