"""Headless automated UI test for the SpotlightQC Streamlit Web App."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_app_renders_all_tabs_without_exception() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit UI raised exception: {at.exception}"
    assert len(at.metric) >= 4
    assert len(at.tabs) == 3
