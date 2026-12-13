"""Server-side workspace: loaded datasets, ranked queues and reviewer edits.

Used by the FastAPI routers (src/api) and by the in-browser runtime (src/web_runtime).
"""

from src.workspace.bundle import DatasetBundle
from src.workspace.detectors import (
    ALL_12_DETECTOR_SPECS,
    DETECTOR_CODES_SET,
    TEAM_6CLASS_NAMES,
)
from src.workspace.manager import SpotlightQCWorkspaceManager, get_workspace_manager

__all__ = [
    "ALL_12_DETECTOR_SPECS",
    "DETECTOR_CODES_SET",
    "TEAM_6CLASS_NAMES",
    "DatasetBundle",
    "SpotlightQCWorkspaceManager",
    "get_workspace_manager",
]
