"""The React UI translates backend strings by exact key; keep both sides in step."""

from __future__ import annotations

import re

from src.config import PROJECT_ROOT
from src.workspace import ALL_12_DETECTOR_SPECS

I18N_SOURCE = (PROJECT_ROOT / "web" / "src" / "i18n.ts").read_text(encoding="utf-8")
VI_KEYS = set(re.findall(r'^\s*"((?:[^"\\]|\\.)*)":', I18N_SOURCE, flags=re.MULTILINE))


def test_detector_family_and_fix_texts_have_vietnamese_translations() -> None:
    # The detector analytics page renders both fields through t().
    missing = [
        text for spec in ALL_12_DETECTOR_SPECS for text in (spec["family"], spec["fix_summary"]) if text not in VI_KEYS
    ]
    assert missing == []
