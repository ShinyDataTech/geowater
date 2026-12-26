"""Companion Streamlit application for GeoAI Cookbook for Water and Wastewater Engineering.

Launch from any directory after installing `geowater`:
    geowater-app
or:
    python -m geowater
or from a repository checkout:
    streamlit run streamlit_app/app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

import geowater
from geowater import CHAPTER_REGISTRY
from geowater.streamlit_app.components import inject_custom_css
from geowater.streamlit_app.pages_chapters import part1, part2, part3, part4, part5

CHAPTER_DISPATCH = {
    1: part1.render_ch01,
    2: part1.render_ch02,
    3: part1.render_ch03,
    4: part2.render_ch04,
    5: part2.render_ch05,
    6: part2.render_ch06,
    7: part3.render_ch07,
    8: part3.render_ch08,
    9: part3.render_ch09,
    10: part4.render_ch10,
    11: part4.render_ch11,
    12: part5.render_ch12,
    13: part5.render_ch13,
    14: part5.render_ch14,
}


def render_overview() -> None:
    """Render the interactive book overview landing page."""
    st.markdown(
        """
        <div class="gw-banner">
            <span class="gw-part-badge">Companion Interactive Workbench &bull; OpenGeos &amp; geowater</span>
            <h1>GeoAI Cookbook for Water &amp; Wastewater Engineering</h1>
            <p>Interactive Python workbench aligned 1-to-1 with all 14 book chapters, 42 end-to-end recipes, and the Riverbend Regional Water &amp; Wastewater Authority (RRWWA) case study.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chapters", "14", "5 Parts")
    c2.metric("Hands-On Recipes", "42", "3 per chapter")
    c3.metric("geowater Package", f"v{geowater.__version__}", "Offline + OpenGeos")
    c4.metric("RRWWA Basin", "1,850 km²", "~420k residents")

    st.markdown("### How to Use This Companion App")
    st.markdown(
        """
        Use the **sidebar selector** to jump directly to any chapter in Parts I–V. Every chapter module:
        - Imports live engineering functions directly from the **`geowater`** Python package (identical to the `.md` and `.docx` chapters).
        - Displays the chapter's **LaTeX governing equations** alongside interactive controls to stress-test thresholds, weights, budgets, and storm forcings.
        - Visualizes outputs with **Plotly** charts, **Folium / OpenGeos** maps, and downloadable **CSV / GeoJSON** deliverables.
        - Runs **100% offline** using deterministic RRWWA datasets, while exposing drop-in hooks for live **STAC, Google Earth Engine (`geemap`), `WhiteboxTools`, `samgeo`, `HyperCoast`, `XGBoost`/`SHAP`, and `PostGIS`**.
        """
    )

    st.markdown("### Complete 14-Chapter Roadmap")
    rows = []
    for ch, meta in CHAPTER_REGISTRY.items():
        rows.append(
            {
                "Ch": ch,
                "Part": str(meta["part"]).split(":")[0],
                "Chapter Title": meta["title"],
                "Python Module": meta["module"],
                "Recipes": len(meta["recipes"]),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.info(
        "Tip: Launch this app anytime after installing `geowater` via `geowater-app` or `python -m geowater`, and run `pytest` in the repo to verify all 14 chapter modules and Streamlit views."
    )


def main() -> None:
    st.sidebar.markdown("## 💧 GeoAI Water Cookbook")
    st.sidebar.caption(f"geowater v{geowater.__version__}  •  RRWWA Edition")

    options: list[str] = ["0. Book Overview & Roadmap"]
    for ch in range(1, 15):
        meta = CHAPTER_REGISTRY[ch]
        options.append(f"Ch {ch}: {meta['title']}")

    selected = st.sidebar.radio("Navigate Chapters", options, index=0, key="chapter_nav")
    st.sidebar.divider()
    st.sidebar.markdown("**Meet the RRWWA Team**")
    st.sidebar.caption(
        "• **Elena Vasquez, PE** — Hydraulics & QA\n"
        "• **Marcus Chen** — GeoAI & Digital Twins\n"
        "• **Priya Nair** — Remote Sensing & Quality\n"
        "• **David Okafor** — Asset Planning & Equity"
    )

    if selected.startswith("0."):
        render_overview()
    else:
        ch_num = int(selected.split(":")[0].replace("Ch ", "").strip())
        CHAPTER_DISPATCH[ch_num]()


def run_app() -> None:
    """Configure page once and execute the companion Streamlit workbench."""
    st.set_page_config(
        page_title="GeoAI Water & Wastewater Cookbook",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    main()


if __name__ == "__main__":
    run_app()
