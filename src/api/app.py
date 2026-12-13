"""FastAPI application factory: middleware, API routers and the compiled React UI."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src.api.routers import ALL_ROUTERS
from src.config import PROJECT_ROOT

WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"


def _cors_origins() -> list[str]:
    """Comma-separated SPOTLIGHTQC_CORS_ORIGINS; defaults to '*' for the local demo."""
    raw = os.environ.get("SPOTLIGHTQC_CORS_ORIGINS", "*")
    return [o.strip() for o in raw.split(",") if o.strip()] or ["*"]


def _mount_web_ui(app: FastAPI) -> None:
    """Serve `web/dist` (after `npm run build`) on the same port, with SPA fallback routing."""
    if (WEB_DIST_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(WEB_DIST_DIR / "assets")), name="web_assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        index_html = WEB_DIST_DIR / "index.html"
        if index_html.exists():
            cand = WEB_DIST_DIR / full_path
            if full_path and cand.is_file():
                return FileResponse(cand)
            return FileResponse(index_html)
        return Response(
            content="SpotlightQC API is running. Build `web/` (`npm run build`) to serve UI at root.",
            media_type="text/plain",
        )


def create_app() -> FastAPI:
    app = FastAPI(
        title="SpotlightQC — Dataset QA & Annotation Triage API",
        version="2.0.0",
    )
    origins = _cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    for router in ALL_ROUTERS:
        app.include_router(router)
    _mount_web_ui(app)  # last: its catch-all route must not shadow /api/*
    return app
