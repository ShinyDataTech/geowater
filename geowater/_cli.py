"""CLI launcher helper for the bundled companion Streamlit application."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Sequence


def get_app_path() -> Path:
    """Return the path to the bundled Streamlit entrypoint inside `geowater`."""
    return Path(__file__).resolve().parent / "streamlit_app" / "app.py"


def launch_streamlit_app(extra_args: Sequence[str] | None = None) -> None:
    """Launch the bundled companion Streamlit app from any working directory."""
    app_path = get_app_path()
    if not app_path.exists():
        raise FileNotFoundError(f"Bundled Streamlit app not found at {app_path}")
    args = list(extra_args) if extra_args is not None else sys.argv[1:]
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path), *args]
    raise SystemExit(subprocess.call(cmd))
