import React, { useState } from "react";
import { CloudDownload, FileUp, Link2, Send } from "lucide-react";
import { qcApi } from "../api/client";
import { ZincButton } from "../components/ui/Primitives";

export function CvatSyncUploadPage({
  budgetPct,
  onDatasetIngested,
}: {
  budgetPct: number;
  onDatasetIngested: (datasetId: string, msg: string) => void;
}) {
  const [uploading, setUploading] = useState(false);
  const [uploadMsg, setUploadMsg] = useState("");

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
    if (!file) return;
    setUploading(true);
    setUploadMsg(`Ingesting & scoring '${file.name}' across all 12 defect detectors...`);
    try {
      const res = await qcApi.uploadBatch(file);
      setUploadMsg(`Loaded ${res.total_frames} frames from ${file.name}.`);
      onDatasetIngested(res.dataset_id, `Uploaded & scored ${file.name} (${res.total_frames} frames)`);
    } catch (err) {
      setUploadMsg(`Upload error: ${(err as Error).message}`);
    } finally {
      setUploading(false);
    }
  };

  const handleTestCvat = async () => {
    setCvatBusy(true);
    setCvatStatus("Testing CVAT API connection...");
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
      setCvatStatus(`Connected to ${res.url} — found ${res.tasks.length} accessible tasks.`);
    } catch (err) {
      setCvatStatus(`Connection error: ${(err as Error).message}`);
    } finally {
      setCvatBusy(false);
    }
  };

  const handlePullJob = async () => {
    setCvatBusy(true);
    setCvatStatus(`Pulling frames & shapes from Task #${taskId} / Job #${jobId}...`);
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
      setCvatStatus(`Pulled ${res.total_frames} frames into SpotlightQC.`);
      onDatasetIngested(
        res.dataset_id,
        `Synced CVAT Task #${taskId} / Job #${jobId} (${res.total_frames} frames)`
      );
    } catch (err) {
      setCvatStatus(`Pull error: ${(err as Error).message}`);
    } finally {
      setCvatBusy(false);
    }
  };

  const handlePushIssues = async () => {
    setCvatBusy(true);
    setCvatStatus(`Pushing anchored defect Issue pins to CVAT Job #${jobId}...`);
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
        `Created ${res.created_count} CVAT Issue pins (${res.skipped_duplicate} duplicates skipped).`
      );
    } catch (err) {
      setCvatStatus(`Push error: ${(err as Error).message}`);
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
              Upload Real Annotation Batch (CVAT XML / BDD100K JSON / YOLO ZIP)
            </div>
            <div className="text-xs text-muted-foreground">
              Drop any real export from CVAT or team members to audit with all 12 defect detectors and edit in-app.
            </div>
          </div>
        </div>

        <label className="block border border-dashed border-border rounded-lg p-8 text-center hover:bg-accent/40 cursor-pointer transition-colors">
          <FileUp className="w-7 h-7 mx-auto text-muted-foreground mb-2" strokeWidth={1.5} />
          <div className="font-medium text-xs">
            {uploading ? "Scoring batch..." : "Click to select .xml, .json, or .zip archive"}
          </div>
          <div className="text-[11px] text-muted-foreground mt-1 font-mono">
            Supports CVAT for Images 1.1 (.xml), BDD100K (.json), or .zip (images/ + labels/)
          </div>
          <input
            type="file"
            accept=".xml,.json,.zip"
            disabled={uploading}
            onChange={handleFileChange}
            className="hidden"
          />
        </label>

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
              Live CVAT Server Bridge (app.cvat.ai / Local CVAT)
            </div>
            <div className="text-xs text-muted-foreground">
              Pull live Job frames &amp; annotations into SpotlightQC or push defect pins directly onto CVAT frames.
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
          <label className="space-y-1">
            <span className="text-muted-foreground">CVAT Base URL</span>
            <input
              type="text"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">Personal Access Token</span>
            <input
              type="password"
              placeholder="Token..."
              value={apiToken}
              onChange={(e) => setApiToken(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">Or Username</span>
            <input
              type="text"
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              className="w-full h-8 px-2.5 rounded-md border border-border bg-background font-mono"
            />
          </label>
          <label className="space-y-1">
            <span className="text-muted-foreground">Password</span>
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
            <span className="text-muted-foreground">Min Push Risk</span>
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
            <span>Test Connection</span>
          </ZincButton>
          <ZincButton variant="primary" disabled={cvatBusy} onClick={handlePullJob}>
            <CloudDownload className="w-3.5 h-3.5" />
            <span>Pull CVAT Job</span>
          </ZincButton>
          <ZincButton disabled={cvatBusy} onClick={handlePushIssues}>
            <Send className="w-3.5 h-3.5" />
            <span>Push Slice Issues to CVAT</span>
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
