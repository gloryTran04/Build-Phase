"""HTTP routers, one module per product area; mounted by src/api/app.py."""

from src.api.routers import batch, cvat, datasets, export, frames, guideline, system

ALL_ROUTERS = [
    system.router,
    datasets.router,
    frames.router,
    batch.router,
    guideline.router,
    cvat.router,
    export.router,
]
