// Page side of the browser-only edition: routes `/api/...` calls to the Pyodide worker.
import type { BootProgress, WorkerRequest, WorkerResponse } from "./protocol";

export const BROWSER_BACKEND = import.meta.env.VITE_BROWSER_BACKEND === "1";

type WithoutId<T> = T extends unknown ? Omit<T, "id"> : never;

type Pending = { resolve: (v: WorkerResponse) => void; reject: (e: Error) => void };

let worker: Worker | null = null;
let nextId = 1;
const pending = new Map<number, Pending>();
let lastProgress: BootProgress = { stage: "runtime" };
const listeners = new Set<(p: BootProgress) => void>();

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("./pyodide.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
    const msg = ev.data;
    if (msg.type === "progress") {
      lastProgress = msg.progress;
      listeners.forEach((fn) => fn(msg.progress));
      if (msg.progress.stage === "error") {
        const err = new Error(msg.progress.message);
        pending.forEach((p) => p.reject(err));
        pending.clear();
      }
      return;
    }
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.type === "failure") p.reject(new Error(msg.message));
    else p.resolve(msg);
  };
  worker.onerror = (ev) => {
    lastProgress = { stage: "error", message: ev.message || "Worker failed to start" };
    listeners.forEach((fn) => fn(lastProgress));
  };
  return worker;
}

function call(msg: WithoutId<WorkerRequest>, transfer: Transferable[] = []): Promise<WorkerResponse> {
  const w = getWorker();
  if (lastProgress.stage === "error") return Promise.reject(new Error(lastProgress.message));
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    w.postMessage({ ...msg, id } as WorkerRequest, transfer);
  });
}

/** Start the worker (downloads Python + data) and follow its boot progress. */
export function subscribeBoot(fn: (p: BootProgress) => void): () => void {
  getWorker();
  listeners.add(fn);
  fn(lastProgress);
  return () => listeners.delete(fn);
}

/** fetch() replacement answered by the in-browser backend. */
export async function backendFetch(input: string, init?: RequestInit): Promise<Response> {
  const req = new Request(new URL(input, window.location.origin), init);
  const body = req.method === "GET" || req.method === "HEAD" ? null : await req.arrayBuffer();
  const url = new URL(req.url);
  const res = await call(
    {
      type: "request",
      method: req.method,
      url: url.pathname + url.search,
      headers: [...req.headers.entries()] as [string, string][],
      body,
    },
    body ? [body] : []
  );
  if (res.type !== "response") throw new Error("Unexpected worker reply");
  const noBody = res.status === 204 || res.status === 304;
  return new Response(noBody ? null : res.body, { status: res.status, headers: res.headers });
}

const IMAGE_PREFIX = "/api/images/";

/** Replace every `/api/images/...` string in an API payload with a URL the browser can load. */
export async function resolveImageUrls<T>(data: T): Promise<T> {
  const found = new Set<string>();
  const walk = (v: unknown) => {
    if (typeof v === "string") {
      if (v.startsWith(IMAGE_PREFIX)) found.add(v);
    } else if (Array.isArray(v)) v.forEach(walk);
    else if (v && typeof v === "object") Object.values(v).forEach(walk);
  };
  walk(data);
  if (!found.size) return data;
  const res = await call({ type: "images", urls: [...found] });
  if (res.type !== "images") return data;
  const map = res.urls;
  const swap = (v: unknown): unknown => {
    if (typeof v === "string") return map[v] ?? v;
    if (Array.isArray(v)) return v.map(swap);
    if (v && typeof v === "object") {
      return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, swap(x)]));
    }
    return v;
  };
  return swap(data) as T;
}

/** Download an export produced by the in-browser backend. */
export async function downloadFromBackend(url: string): Promise<void> {
  const resp = await backendFetch(url);
  if (!resp.ok) throw new Error(`Export failed: HTTP ${resp.status}`);
  const cd = resp.headers.get("content-disposition") || "";
  const name = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(cd)?.[1] || url.split("/").pop()!.split("?")[0];
  const href = URL.createObjectURL(await resp.blob());
  const a = document.createElement("a");
  a.href = href;
  a.download = decodeURIComponent(name);
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(href), 30_000);
}
