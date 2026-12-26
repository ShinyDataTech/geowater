"""Command-line interface for `python -m geowater`."""

from __future__ import annotations

import argparse
import sys

from geowater import CHAPTER_REGISTRY, __version__
from geowater._cli import launch_streamlit_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="geowater",
        description="GeoAI Cookbook for Water and Wastewater Engineering companion package & Streamlit app.",
    )
    parser.add_argument("--version", action="store_true", help="Print geowater version and exit.")
    parser.add_argument("--list-chapters", action="store_true", help="List all 14 chapter modules and recipes.")
    args, streamlit_args = parser.parse_known_args(argv)

    if args.version:
        print(f"geowater {__version__}")
        return 0

    if args.list_chapters:
        print(f"geowater v{__version__} — 14-Chapter Registry")
        print("-" * 72)
        for ch, meta in CHAPTER_REGISTRY.items():
            print(f"Ch {ch:2d} | {meta['module']:<32} | {meta['title']}")
        return 0

    launch_streamlit_app(streamlit_args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
