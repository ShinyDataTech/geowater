"""Shared UI components for the GeoAI Cookbook companion Streamlit app."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_white"

NAVY = "#0B3C5D"
TEAL = "#1D8A99"
AMBER = "#E69F00"
CRIMSON = "#C0392B"
FOREST = "#2E7D32"


def inject_custom_css() -> None:
    """Apply clean hydro-engineering visual styling."""
    st.markdown(
        """
        <style>
        .gw-banner {
            background: linear-gradient(120deg, #0B3C5D 0%, #1D8A99 100%);
            color: white;
            padding: 1.15rem 1.4rem;
            border-radius: 10px;
            margin-bottom: 1.0rem;
        }
        .gw-banner h1 { color: white !important; margin: 0.1rem 0 0.25rem 0; font-size: 1.65rem; }
        .gw-banner p { color: #E6F2F8; margin: 0; font-size: 0.96rem; }
        .gw-part-badge {
            display: inline-block;
            background: rgba(255,255,255,0.18);
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            font-size: 0.78rem;
            letter-spacing: 0.02em;
            font-weight: 600;
        }
        .gw-story {
            background: #F4F7FA;
            border-left: 4px solid #1D8A99;
            padding: 0.75rem 1.0rem;
            border-radius: 0 8px 8px 0;
            margin: 0.5rem 0 1.0rem 0;
            font-size: 0.93rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_chapter_banner(chapter_num: int, part: str, title: str, subtitle: str, story: str) -> None:
    """Render standardized banner + RRWWA narrative context box."""
    st.markdown(
        f"""
        <div class="gw-banner">
            <span class="gw-part-badge">{part} &bull; Chapter {chapter_num}</span>
            <h1>Chapter {chapter_num}. {title}</h1>
            <p>{subtitle}</p>
        </div>
        <div class="gw-story"><strong>RRWWA Operational Context:</strong> {story}</div>
        """,
        unsafe_allow_html=True,
    )


def render_formula_box(title: str, latex_expr: str, explanation: str = "") -> None:
    """Render a highlighted LaTeX equation block."""
    with st.container(border=True):
        st.caption(title)
        st.latex(latex_expr)
        if explanation:
            st.markdown(f"<span style='font-size:0.86rem;color:#475569;'>{explanation}</span>", unsafe_allow_html=True)


def render_code_alignment(module_name: str, snippet: str, key: str) -> None:
    """Show the exact geowater code aligned with the book manuscript."""
    with st.expander(f"Companion Python Code (`{module_name}` — matches Book Manuscript)", expanded=False):
        st.code(snippet.strip(), language="python")
        st.download_button(
            "Download Recipe Script (.py)",
            data=snippet.strip().encode("utf-8"),
            file_name=f"{key}.py",
            mime="text/x-python",
            key=f"dl_py_{key}",
        )


def render_df_download(df: pd.DataFrame, filename: str, label: str = "Download Results (CSV)", key: str | None = None) -> None:
    """Render a clean CSV download button."""
    st.download_button(
        label=label,
        data=df.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key or f"dl_csv_{filename}",
    )


def render_geojson_download(geojson_obj: dict[str, Any] | str, filename: str, label: str = "Download GeoJSON", key: str | None = None) -> None:
    """Render a clean GeoJSON download button."""
    payload = geojson_obj if isinstance(geojson_obj, str) else json.dumps(geojson_obj, indent=2)
    st.download_button(
        label=label,
        data=payload.encode("utf-8"),
        file_name=filename,
        mime="application/geo+json",
        key=key or f"dl_gj_{filename}",
    )
