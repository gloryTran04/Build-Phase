"""Guideline-driven 2D BBox rule profile and .docx parser for SpotlightQC."""

from __future__ import annotations

from src.guideline.docx_parser import parse_guideline_docx
from src.guideline.profile import (
    DEFAULT_ENABLED_CHECKS,
    DEFAULT_SCORING_WEIGHTS,
    GuidelineProfile,
    apply_guideline_to_config,
    builtin_guideline_presets,
    guideline_from_config,
    unmapped_fields,
)

__all__ = [
    "DEFAULT_ENABLED_CHECKS",
    "DEFAULT_SCORING_WEIGHTS",
    "GuidelineProfile",
    "apply_guideline_to_config",
    "builtin_guideline_presets",
    "guideline_from_config",
    "parse_guideline_docx",
    "unmapped_fields",
]
