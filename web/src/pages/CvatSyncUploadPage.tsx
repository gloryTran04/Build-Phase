import React, { useEffect, useState } from "react";
import { Cpu, CloudDownload, FileUp, Link2, Send } from "lucide-react";
import { qcApi, type InferenceStatus, type UploadJob } from "../api/client";
import { ZincButton } from "../components/ui/Primitives";
import { useI18n } from "../i18n";

export function CvatSyncUploadPage({
  budgetPct,
  onDatasetIngested,
}: {
  budgetPct: number;
  onDatasetIngested: (datasetId: string, msg: string) => void;
}) {
  const { t } = useI18n();
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");
  const [job, setJob] = useState<UploadJob | null>(null);
  const [inference, setInference] = useState<InferenceStatus | null>(null);

  useEffect(() => {
    qcApi.getInferenceStatus().then(setInference).catch(() => setInference(null));
  }, []);

  const [baseUrl, setBaseUrl] = useState("https://app.cvat.ai");
  const [apiToken, setApiToken] = useState("");
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [taskId, setTaskId] = useState("1");
  const [jobId, setJobId] = useState("1");
  const [minRiskScore, setMinRiskScore] = useState(45);
  const [cvatStatus, setCvatStatus] = useState("");
  const [tasksList, setTasksList] = useState<
    { task_id: number; name: string; size: number; job_ids: number[] }[]
  >([]);
  const [cvatBusy, setCvatBusy] = useState(false);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    setUploading(true);
    setJob(null);
    setUploadMsg(t("Ingesting & scoring '{name}' across all 12 defect detectors...", { name: file.name }));
    try {
      let cur = await qcApi.startUploadJob(file);
      setJob(cur);
      while (cur.status !== "done" && cur.status !== "error") {
        await new Promise((r) => setTimeout(r, 1200));
        cur = await qcApi.getUploadJob(cur.job_id);
        setJob(cur);
      }
      if (cur.status === "error" || !cur.dataset_id) {
        throw new Error(cur.error || "Upload failed");
      }
      const ls = cur.live_stats;
      const detail =
        ls && ls.detected > 0
          ? " " + t("Live detector scored {n} new images ({s} s/img).", { n: ls.detected, s: ls.sec_per_image ?? "-" })
          : "";
      const noImg = ls && ls.no_image > 0 ? " " + t("{n} frames had no image file: geometry checks only.", { n: ls.no_image }) : "";
      setUploadMsg(t("Loaded {n} frames from {name}.", { n: cur.total_frames, name: file.name }) + detail + noImg);
      onDatasetIngested(cur.dataset_id, t("Uploaded & scored {name} ({n} frames)", { name: file.name, n: cur.total_frames }));
    } catch (err) {
      setUploadMsg(t("Upload error: {err}", { err: (err as Error).message }));
    } finally {
      setUploading(false);
    }
  };

  const stageLabel = (j: UploadJob) => {
    if (j.status === "parsing") return t("Reading annotations...");
    if (j.status === "detecting") return t("Running detector on new images {d}/{n}", { d: j.done, n: j.total });
    if (j.status === "scoring") return t("Scoring with 12 detectors and meta-ranker...");
    return "";
  };

  const handleTestCvat = async () => {
    setCvatBusy(true);
    setCvatStatus(t("Testing CVAT API connection..."));
    try {
      const res = await qcApi.cvatConnect({
        base_url: baseUrl,
        api_token: apiToken,
        username,
        password,
      });
      setTasksList(res.tasks);
      if (res.tasks.length > 0) {
        setTaskId(String(res.tasks[0].task_id));
        if (res.tasks[0].job_ids.length > 0) {
          setJobId(String(res.tasks[0].job_ids[0]));
        }
      }
      setCvatStatus(t("Connected to {url} — found {n} accessible tasks.", { url: res.url, n: res.tasks.length }));
    } catch (err) {
      setCvatStatus(t("Connection error: {err}", { err: (err as Error).message }));
    } finally {
      setCvatBusy(false);
    }
  };

  const handlePullJob = async () => {
    setCvatBusy(true);
    setCvatStatus(t("Pulling frames & shapes from Task #{task} / Job #{job}...", { task: taskId, job: jobId }));
    try {
      const res = await qcApi.cvatPullJob({
        base_url: baseUrl,
        api_token: apiToken,
        username,
        password,
        task_id: Number(taskId),
        job_id: Number(jobId),
        download_missing_images: true,
      });
      setCvatStatus(t("Pulled {n} frames into SpotlightQC.", { n: res.total_frames }));
      onDatasetIngested(
        res.dataset_id,
        t("Synced CVAT Task #{task} / Job #{job} ({n} frames)", { task: taskId, job: jobId, n: res.total_frames })
      );
    } catch (err) {
      setCvatStatus(t("Pull error: {err}", { err: (err as Error).message }));
    } finally {
      setCvatBusy(false);
    }
  };

  const handlePushIssues = async () => {
    setCvatBusy(true);
    setCvatStatus(t("Pushing anchored defect Issue pins to CVAT Job #{job}...", { job: jobId }));
    try {
      const res = await qcApi.cvatPushIssues({
        base_url: baseUrl,
        api_token: apiToken,
        username,
        password,
        job_id: Number(jobId),
        min_risk_score: minRiskScore,
        budget_pct: budgetPct,
      });
      setCvatStatus(
        t("Created {n} CVAT Issue pins ({d} duplicates skipped).", { n: res.created_count, d: res.skipped_duplicate })
      );
    } catch (err) {
      setCvatStatus(t("Push error: {err}", { err: (err as Error).message }));
    } finally {
      setCvatBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      {/* Left Card: Upload Real Batch File (.xml / .json / .zip) */}
      <div className="rounded-lg border border-border bg-card p-5 space-y-4">
        <div className="flex items-center gap-2.5">
          <FileUp className="w-5 h-5 text-muted-foreground" strokeWidth={1.75} />
          <div>
            <div className="font-semibold text-[13px]">
              {t("Upload Real Annotation Batch (CVAT XML / BDD100K JSON / YOLO ZIP)")}
            </div>
            <div className="text-xs text-muted-foreground">
              {t("Drop any real export from CVAT or team members to audit with all 12 defect detectors and edit in-app.")}
            </div>
          </div>
        </div>

        <label className="block border border-dashed border-border rounded-lg p-8 text-center hover:bg-accent/40 cursor-pointer transition-colors">
          <FileUp className="w-7 h-7 mx-auto text-muted-foreground mb-2" strokeWidth={1.5} />
          <div className="font-medium text-xs">
            {uploading ? t("Scoring batch...") : t("Click to select .xml, .json, or .zip archive")}
          </div>
          <div className="text-[11px] text-muted-foreground mt-1 font-mono">
            {t("Supports CVAT for Images 1.1 (.xml), BDD100K (.json), or .zip (images/ + labels/)")}
          </div>
          <input
            type="file"
            accept=".xml,.json,.zip"
            disabled={uploading}
            onChange={handleFileChange}
            className="hidden"
          />
        </label>

        <div className="flex items-start gap-2 text-[11px] text-muted-foreground">
          <Cpu className="w-3.5 h-3.5 mt-px shrink-0" strokeWidth={1.75} />
          {inference?.enabled ? (
            <span>
              {t("New images without cached predictions are scored live on CPU by {model}{tta}.", {
                model: inference.model ?? "-",
                tta: inference.hflip_tta ? " + flip TTA" : "",
              })}{" "}
              {t("Max {n} new images per batch.", { n: inference.max_images_per_upload })}
            </span>
          ) : (
            <span>{t("Live detector unavailable: only images with cached predictions get model-based checks.")}</span>
          )}
        </div>

        {uploading && job && job.status !== "done" && job.status !== "error" && (
          <div className="space-y-1.5">
            <div className="flex justify-between text-[11px] font-mono text-muted-foreground">
              <span>{stageLabel(job)}</span>
              <span className="tabular-nums">{job.elapsed_sec ?? 0}s</span>
            </div>
            <div className="h-1.5 rounded-full bg-muted overflow-hidden">
              <div
                className="h-full bg-foreground/70 transition-all"
                style={{
                  width:
                    job.status === "scoring"
                      ? "100%"
                      : job.total > 0
                        ? `${Math.round((job.done / job.total) * 100)}%`
                        : "4%",
                }}
              />
            </div>
          </div>
        )}

        {uploadMsg && (
          <div className="p-3 rounded-md border border-border bg-muted/40 font-mono text-xs">
            {uploadMsg}
          </div>
        )}
      </div>

      {/* Right Card: Two-Way Live CVAT API Bridge */}
      <div className="rounded-lg border border-border bg-card p-5 space-y-3.5">
        <div className="flex items-center gap-2.5">
          <Link2 className="w-5 h-5 text-muted-foreground" strokeWidth={1.75} />
          <div>
            <div className="font-semibold text-[13px]">
              {t("Live CVAT Server Bridge (app.cvat.ai / Local CVAT)")}
            </div>
            <div className="text-xs text-muted-foreground">
              {t("Pull live Job frames & annotations into SpotlightQC or push defect pins directly onto CVAT frames.")}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
          <label className="space-y-1">
            <span className="text-muted-foreground">{t("CVAT Base URL")}</span>
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">{t("Personal Access Token")}</span>
            <input
              type="password"
              placeholder="Token..."
              value={apiToken}
              onChange={(e) => setApiToken(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">{t("Or Username")}</span>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">{t("Password")}</span>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
        </div>

        <div className="grid grid-cols-3 gap-2.5 text-xs">
          <label className="space-y-1">
            <span className="text-muted-foreground">Task ID</span>
            <input
              type="number"
              value={taskId}
              onChange={(e) => setTaskId(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">Job ID</span>
            <input
              type="number"
              value={jobId}
              onChange={(e) => setJobId(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono tabular-nums"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">{t("Min Push Risk")}</span>
            <input
              type="number"
              value={minRiskScore}
              onChange={(e) => setMinRiskScore(Number(e.target.value))}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono tabular-nums"
            />
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2 pt-1">
          <ZincButton disabled={cvatBusy} onClick={handleTestCvat}>
            <Link2 className="w-3.5 h-3.5" />
            <span>{t("Test Connection")}</span>
          </ZincButton>
          <ZincButton variant="primary" disabled={cvatBusy} onClick={handlePullJob}>
            <CloudDownload className="w-3.5 h-3.5" />
            <span>{t("Pull CVAT Job")}</span>
          </ZincButton>
          <ZincButton disabled={cvatBusy} onClick={handlePushIssues}>
            <Send className="w-3.5 h-3.5" />
            <span>{t("Push Slice Issues to CVAT")}</span>
          </ZincButton>
        </div>

        {tasksList.length > 0 && (
          <div className="max-h-28 overflow-y-auto border border-border rounded-md divide-y divide-border text-xs font-mono">
            {tasksList.map((t) => (
              <button
                key={t.task_id}
                type="button"
                onClick={() => {
                  setTaskId(String(t.task_id));
                  if (t.job_ids[0]) setJobId(String(t.job_ids[0]));
                }}
                className="w-full text-left px-2.5 py-1.5 hover:bg-accent flex justify-between"
              >
                <span className="truncate">
                  Task #{t.task_id}: {t.name}
                </span>
                <span className="text-muted-foreground">
                  {t.size}f · Jobs [{t.job_ids.join(",")}]
                </span>
              </button>
            ))}
          </div>
        )}

        {cvatStatus && (
          <div className="p-2.5 rounded-md border border-border bg-muted/40 font-mono text-xs">
            {cvatStatus}
          </div>
        )}
      </div>
    </div>
  );
}
