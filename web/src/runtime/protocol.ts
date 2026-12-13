// Messages between the page and the Pyodide backend worker.

export type BootProgress =
  | { stage: "runtime" }
  | { stage: "packages" }
  | { stage: "data"; done: number; total: number }
  | { stage: "dataset" }
  | { stage: "ready"; seconds: number }
  | { stage: "error"; message: string };

export type WorkerRequest =
  | {
      type: "request";
      id: number;
      method: string;
      url: string;
      headers: [string, string][];
      body: ArrayBuffer | null;
    }
  | { type: "images"; id: number; urls: string[] };

export type WorkerResponse =
  | { type: "progress"; progress: BootProgress }
  | { type: "response"; id: number; status: number; headers: [string, string][]; body: ArrayBuffer }
  | { type: "images"; id: number; urls: Record<string, string> }
  | { type: "failure"; id: number; message: string };
