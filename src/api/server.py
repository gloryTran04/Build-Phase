"""ASGI entrypoint: `uvicorn src.api.server:app` (also imported by src/web_runtime/bridge.py)."""

from src.api.app import create_app

app = create_app()
