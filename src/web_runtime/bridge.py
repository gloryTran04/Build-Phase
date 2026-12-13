"""Run the unmodified FastAPI app inside the browser (Pyodide / WebAssembly).

The React app normally talks to `uvicorn src.api.server:app` over HTTP. In the static
(Vercel) build there is no server: a Web Worker loads Pyodide, unpacks the project into
the in-memory filesystem and forwards every `/api/...` request to `handle()` below, which
drives the same ASGI app in-process. All scoring code is therefore byte-for-byte the code
the server runs.

Pyodide has no OS threads, so `anyio.to_thread.run_sync` (used by Starlette for sync
endpoints, file responses and spooled uploads) is replaced with an inline call.
"""

from __future__ import annotations

import sys
from typing import Any
from urllib.parse import urlsplit

IS_BROWSER = sys.platform == "emscripten"

_app = None


def _patch_threads() -> None:
    import anyio.to_thread

    async def _run_sync_inline(func, *args, abandon_on_cancel=False, cancellable=None, limiter=None):
        return func(*args)

    anyio.to_thread.run_sync = _run_sync_inline  # type: ignore[assignment]  # Pyodide has no threads


def get_app():
    global _app
    if _app is None:
        if IS_BROWSER:
            _patch_threads()
        from src.api.server import app

        _app = app
    return _app


def image_source(url: str) -> list[str]:
    """Where the browser should load an `/api/images/<id>?dataset_id=...` URL from.

    ["fs", path]       image bytes live in the in-memory filesystem (user uploads)
    ["static", rel]    built-in demo image, served as a static file at <data base>/img/<rel>
    ["api"]            no file known: let the API answer (neutral placeholder SVG)
    """
    from pathlib import Path
    from urllib.parse import parse_qs, unquote

    from src.config import PROJECT_ROOT
    from src.workspace import get_workspace_manager

    parts = urlsplit(url)
    image_id = unquote(parts.path.rsplit("/", 1)[-1])
    dataset_id = (parse_qs(parts.query).get("dataset_id") or [""])[0]
    mgr = get_workspace_manager()
    bundle = mgr.datasets[dataset_id] if dataset_id in mgr.datasets else mgr.active()
    frame = bundle.frame_by_id.get(image_id)
    if frame is not None and frame.image_path and Path(frame.image_path).exists():
        return ["fs", str(frame.image_path)]
    rel = _static_image_manifest(PROJECT_ROOT).get(image_id)
    return ["static", rel] if rel else ["api"]


_MANIFEST: dict[str, str] | None = None


def _static_image_manifest(root) -> dict[str, str]:
    """image_id -> path (relative to the project root) of the demo images hosted as static files."""
    global _MANIFEST
    if _MANIFEST is None:
        import json

        p = root / "web_image_manifest.json"
        _MANIFEST = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _MANIFEST


async def handle(method: str, url: str, headers: Any, body: Any) -> dict[str, Any]:
    """Run one HTTP request through the ASGI app; returns status, headers and body bytes."""
    app = get_app()
    parts = urlsplit(url)
    if hasattr(body, "to_bytes"):  # JsProxy of a Uint8Array / ArrayBuffer (Pyodide)
        body = body.to_bytes()
    if hasattr(headers, "to_py"):
        headers = headers.to_py()
    raw_headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers]
    body = bytes(body or b"")
    if body and not any(k == b"content-length" for k, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": parts.path,
        "raw_path": parts.path.encode(),
        "query_string": parts.query.encode(),
        "root_path": "",
        "headers": raw_headers,
        "client": ("127.0.0.1", 0),
        "server": ("localhost", 80),
    }
    sent_body = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    out: dict[str, Any] = {"status": 500, "headers": [], "body": bytearray()}

    async def send(message: dict[str, Any]) -> None:
        if message["type"] == "http.response.start":
            out["status"] = message["status"]
            out["headers"] = [[k.decode("latin-1"), v.decode("latin-1")] for k, v in message.get("headers", [])]
        elif message["type"] == "http.response.body":
            out["body"].extend(message.get("body", b""))

    await app(scope, receive, send)
    out["body"] = bytes(out["body"])
    return out
