// Runs the SpotlightQC Python backend (FastAPI app, unchanged) inside Pyodide.
// The page sends HTTP-like requests; they are answered in-process, nothing leaves the device.

import type { BootProgress, WorkerRequest, WorkerResponse } from "./protocol";

import pyodideConfig from "./pyodide.config.json";

const PYODIDE_URL = pyodideConfig.cdn;
const DATA_BASE = "/data"; // served by the app itself (backend bundle, bytecode, manifest)
// Demo images may live on another static host (they exceed Vercel Hobby's upload limit).
const IMAGE_BASE = (import.meta.env.VITE_IMAGE_BASE_URL || "").replace(/\/$/, "") || `${DATA_BASE}/img`;
const PACKAGES = pyodideConfig.packages;

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Py = any;
// Worker global, typed loosely so this file also compiles under the DOM lib used by the app.
const ctx = self as unknown as {
  postMessage(message: WorkerResponse, transfer?: Transferable[]): void;
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  location: { origin: string };
};

let py: Py = null;
let pyHandle: Py = null;
let pyImageSource: Py = null;
const imageCache = new Map<string, string>();

function progress(p: BootProgress) {
  ctx.postMessage({ type: "progress", progress: p } satisfies WorkerResponse);
}

function absolute(url: string): string {
  return new URL(url, ctx.location.origin).toString();
}

async function fetchBytes(url: string, onBytes?: (done: number) => void): Promise<Uint8Array> {
  const resp = await fetch(absolute(url));
  if (!resp.ok || !resp.body) throw new Error(`Download failed (${resp.status}): ${url}`);
  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let done = 0;
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    chunks.push(value);
    done += value.length;
    onBytes?.(done);
  }
  const out = new Uint8Array(done);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

type Manifest = { backend: string; backend_bytes: number; pyc?: string; pyc_bytes?: number; wheels: string[] };

async function boot(): Promise<void> {
  const t0 = performance.now();
  let stage: BootProgress["stage"] = "runtime";
  const set = (p: BootProgress) => {
    console.info(`[SpotlightQC] ${stage} done at ${((performance.now() - t0) / 1000).toFixed(1)}s -> ${p.stage}`);
    stage = p.stage;
    progress(p);
  };
  set({ stage: "runtime" });

  // Data downloads run while the Python runtime and libraries load.
  const counts = { done: 0, total: 0 };
  const onBytes = () => {
    if (stage === "data") progress({ stage: "data", done: counts.done, total: counts.total });
  };
  const filesP = fetch(absolute(`${DATA_BASE}/manifest.json`), { cache: "no-cache" })
    .then((r) => {
      if (!r.ok) throw new Error(`manifest.json: HTTP ${r.status}`);
      return r.json() as Promise<Manifest>;
    })
    .then(async (m) => {
      counts.total = m.backend_bytes + (m.pyc_bytes || 0);
      const seen = new Map<string, number>();
      const track = (key: string) => (done: number) => {
        counts.done += done - (seen.get(key) || 0);
        seen.set(key, done);
        onBytes();
      };
      const [backend, pyc, ...wheels] = await Promise.all([
        fetchBytes(`${DATA_BASE}/${m.backend}`, track("backend")),
        m.pyc ? fetchBytes(`${DATA_BASE}/${m.pyc}`, track("pyc")) : Promise.resolve(null),
        ...m.wheels.map((w) => fetchBytes(`${DATA_BASE}/${w}`)),
      ]);
      return { m, backend, pyc, wheels };
    });
  filesP.catch(() => {}); // surfaced below once awaited

  const mod = await import(/* @vite-ignore */ `${PYODIDE_URL}pyodide.mjs`);
  py = await mod.loadPyodide({ indexURL: PYODIDE_URL });
  set({ stage: "packages" });
  await py.loadPackage(PACKAGES, { messageCallback: () => {} });

  set({ stage: "data", done: counts.done, total: counts.total });
  const { m, backend, pyc, wheels } = await filesP;
  py.FS.mkdirTree("/app");
  py.unpackArchive(backend, "gztar", { extractDir: "/app" });
  if (pyc) {
    try {
      py.unpackArchive(pyc, "gztar", { extractDir: "/" });
    } catch {
      /* bytecode is only an accelerator: fall back to compiling from source */
    }
  }
  m.wheels.forEach((w, i) => py.FS.writeFile(`/tmp/${w}`, wheels[i]));
  py.globals.set("WHEELS", py.toPy(m.wheels.map((w) => `/tmp/${w}`)));
  await py.runPythonAsync(`
import os, sys, warnings, zipfile, site
for w in WHEELS:
    zipfile.ZipFile(w).extractall(site.getsitepackages()[0])
warnings.filterwarnings("ignore")
sys.path.insert(0, "/app")
os.chdir("/app")
from src.web_runtime.bridge import handle, image_source, get_app
get_app()
`);
  pyHandle = py.globals.get("handle");
  pyImageSource = py.globals.get("image_source");

  set({ stage: "dataset" });
  const health = await runRequest({ method: "GET", url: "/api/health", headers: [], body: null });
  if (health.status !== 200) throw new Error(new TextDecoder().decode(health.body));
  set({ stage: "ready", seconds: Math.round((performance.now() - t0) / 100) / 10 });
}

async function runRequest(req: { method: string; url: string; headers: [string, string][]; body: ArrayBuffer | null }) {
  const body = req.body ? new Uint8Array(req.body) : null;
  const res = await pyHandle(req.method, req.url, py.toPy(req.headers), body);
  try {
    const status: number = res.get("status");
    const headers = res.get("headers").toJs() as [string, string][];
    const pyBody = res.get("body");
    const buf = pyBody.getBuffer("u8");
    const bytes = new Uint8Array(buf.data); // copy out of the WASM heap
    buf.release();
    pyBody.destroy();
    return { status, headers, body: bytes };
  } finally {
    res.destroy();
  }
}

async function resolveImage(url: string): Promise<string> {
  const hit = imageCache.get(url);
  if (hit) return hit;
  const src = pyImageSource(url);
  const [kind, value] = src.toJs() as [string, string?];
  src.destroy();
  let out: string;
  if (kind === "static" && value) {
    out = absolute(`${IMAGE_BASE}/${value.split("/").map(encodeURIComponent).join("/")}`);
  } else if (kind === "fs" && value) {
    const data: Uint8Array = py.FS.readFile(value);
    const ext = value.toLowerCase().split(".").pop();
    const type = ext === "png" ? "image/png" : "image/jpeg";
    out = URL.createObjectURL(new Blob([data as BlobPart], { type }));
  } else {
    const r = await runRequest({ method: "GET", url, headers: [], body: null });
    const type = r.headers.find(([k]) => k.toLowerCase() === "content-type")?.[1] || "image/svg+xml";
    out = URL.createObjectURL(new Blob([r.body], { type }));
  }
  imageCache.set(url, out);
  return out;
}

// Requests run one at a time: the Python workspace is a single in-memory state.
let queue: Promise<unknown> = Promise.resolve();
const ready = boot().catch((err: unknown) => {
  progress({ stage: "error", message: err instanceof Error ? err.message : String(err) });
  throw err;
});

ctx.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  const job = queue.then(async () => {
    await ready;
    if (msg.type === "request") {
      const r = await runRequest(msg);
      ctx.postMessage(
        { type: "response", id: msg.id, status: r.status, headers: r.headers, body: r.body.buffer } satisfies WorkerResponse,
        [r.body.buffer]
      );
    } else if (msg.type === "images") {
      const urls: Record<string, string> = {};
      for (const u of msg.urls) urls[u] = await resolveImage(u);
      ctx.postMessage({ type: "images", id: msg.id, urls } satisfies WorkerResponse);
    }
  });
  queue = job.catch((err: unknown) => {
    ctx.postMessage({
      type: "failure",
      id: msg.id,
      message: err instanceof Error ? err.message : String(err),
    } satisfies WorkerResponse);
  });
};
