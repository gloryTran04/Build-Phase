"""Headless automated UI test for the SpotlightQC Streamlit Web App."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


from app.streamlit_app import ALL_12_DEFECT_DETECTORS


def test_streamlit_app_renders_all_tabs_and_flexible_budget_controls() -> None:
    assert len(ALL_12_DEFECT_DETECTORS) == 12
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit UI raised exception: {at.exception}"
    assert len(at.metric) >= 4
    assert len(at.tabs) >= 6
    assert len(at.multiselect) >= 1
    assert len(at.multiselect[0].options) == 12
