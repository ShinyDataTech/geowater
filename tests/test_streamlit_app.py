"""Headless AppTest verification for bundled `geowater.streamlit_app` and root launcher."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from geowater._cli import get_app_path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLED_APP_PATH = str(REPO_ROOT / "geowater" / "streamlit_app" / "app.py")
ROOT_LAUNCHER_PATH = str(REPO_ROOT / "streamlit_app" / "app.py")


def test_cli_resolves_bundled_app() -> None:
    app_path = get_app_path()
    assert app_path.exists()
    assert app_path.parts[-3:] == ("geowater", "streamlit_app", "app.py")


def test_module_cli_list_chapters_and_version() -> None:
    res_ver = subprocess.run([sys.executable, "-m", "geowater", "--version"], capture_output=True, text=True, check=True)
    assert "geowater 0.1.0" in res_ver.stdout
    res_ls = subprocess.run([sys.executable, "-m", "geowater", "--list-chapters"], capture_output=True, text=True, check=True)
    assert "Ch  1 |" in res_ls.stdout
    assert "Ch 14 |" in res_ls.stdout


def test_bundled_app_landing_page() -> None:
    at = AppTest.from_file(BUNDLED_APP_PATH, default_timeout=20).run()
    assert not at.exception, f"Bundled landing page raised exception: {at.exception}"
    assert len(at.sidebar.radio) == 1
    assert len(at.sidebar.radio[0].options) == 15


def test_root_launcher_landing_and_ch14() -> None:
    at = AppTest.from_file(ROOT_LAUNCHER_PATH, default_timeout=25).run()
    assert not at.exception, f"Root launcher landing page raised exception: {at.exception}"
    opt = at.sidebar.radio[0].options[14]
    at.sidebar.radio[0].set_value(opt).run()
    assert not at.exception, f"Root launcher Ch 14 raised exception: {at.exception}"


@pytest.mark.parametrize("chapter_index", list(range(1, 15)))
def test_bundled_app_all_14_chapters_render_without_error(chapter_index: int) -> None:
    at = AppTest.from_file(BUNDLED_APP_PATH, default_timeout=30).run()
    opt = at.sidebar.radio[0].options[chapter_index]
    at.sidebar.radio[0].set_value(opt).run()
    assert not at.exception, f"Chapter {chapter_index} ({opt}) raised exception: {at.exception}"
