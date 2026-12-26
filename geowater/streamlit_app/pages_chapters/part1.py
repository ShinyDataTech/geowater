"""Part I Streamlit chapter runners: Chapters 1, 2, and 3."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from geowater.ch01_utilities import (
    compute_tam_readiness_scorecard,
    create_utility_split_map,
    match_sensor_resolution,
    summarize_flood_exposure,
)
from geowater.ch02_opengeos import (
    build_stac_search_spec,
    generate_repro_manifest,
    simulate_cog_vs_legacy_io,
)
from geowater.ch03_data_essentials import (
    analyze_storm_cube,
    audit_crs_distortion,
    generate_overlapping_chips,
    pipe_tract_exposure_duckdb,
)
from geowater.datasets import make_synthetic_storm_cube
from geowater.streamlit_app.components import (
    AMBER,
    CRIMSON,
    FOREST,
    NAVY,
    TEAL,
    render_chapter_banner,
    render_code_alignment,
    render_df_download,
    render_formula_box,
    render_geojson_download,
)


@st.cache_data(show_spinner=False)
def _cached_repro_manifest() -> dict:
    return generate_repro_manifest()


def render_ch01() -> None:
    """Chapter 1: GeoAI for Water & Wastewater Utilities."""
    render_chapter_banner(
        chapter_num=1,
        part="Part I: Foundations & Open-Source GeoAI Stack",
        title="GeoAI for Water & Wastewater Utilities",
        subtitle="Open-sensor matching, flood exposure reconnaissance, and TAM readiness prioritization.",
        story=(
            "Elena Vasquez and David Okafor must brief the RRWWA board on which GeoAI pilots "
            "deliver the fastest flood-resilience ROI across 12 pump stations without locking the "
            "utility into proprietary GIS licenses."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 1.1: Split/Asset Map",
            "Recipe 1.2: Sensor Resolution Matching",
            "Recipe 1.3: TAM Readiness Scorecard",
        ]
    )

    with tab1:
        st.subheader("Interactive Utility Asset & Flood Exposure Map")
        stations_gdf, kpis = summarize_flood_exposure()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Pump Stations", f"{kpis['total_stations']}", f"{kpis['critical_exposure_count']} critical")
        c2.metric("FEMA 100-yr Assets", f"{kpis['fema_100yr_count']}", f"{kpis['backup_power_gap']} no backup")
        c3.metric("Customers Exposed", f"{kpis['customers_exposed']:,}")
        c4.metric("Exposed Capacity", f"{kpis['total_mgd_exposed']} MGD", f"{kpis['pct_mgd_exposed']}% of fleet")

        col_ctrl, col_map = st.columns([1, 3])
        with col_ctrl:
            tier_filter = st.multiselect(
                "Filter Risk Tiers",
                options=["Critical Exposure", "Moderate", "Low"],
                default=["Critical Exposure", "Moderate", "Low"],
                key="ch01_tier_filter",
            )
            zoom_level = st.slider("Map Zoom", min_value=10, max_value=14, value=12, key="ch01_map_zoom")
            st.caption("Toggle between OpenStreetMap and Esri WorldImagery in the top-right layer switcher.")

        filtered_gdf = stations_gdf[stations_gdf["risk_tier"].isin(tier_filter)].copy()
        if filtered_gdf.empty:
            filtered_gdf = stations_gdf.copy()
            st.info("No stations match the empty tier filter; displaying all RRWWA stations.")

        with col_map:
            fmap = create_utility_split_map(filtered_gdf, zoom=zoom_level)
            st.components.v1.html(fmap._repr_html_(), height=430)

        display_df = filtered_gdf.drop(columns=["geometry"]).sort_values(
            ["risk_tier", "capacity_mgd"], ascending=[True, False]
        )
        st.dataframe(display_df, hide_index=True, width="stretch")

        dl1, dl2 = st.columns(2)
        with dl1:
            render_df_download(display_df, "rrwwa_pump_station_exposure.csv", key="ch01_r1_csv")
        with dl2:
            render_geojson_download(filtered_gdf.to_json(), "rrwwa_pump_stations.geojson", key="ch01_r1_gj")

        render_code_alignment(
            "geowater.ch01_utilities",
            """from geowater.ch01_utilities import create_utility_split_map, summarize_flood_exposure

stations_gdf, kpis = summarize_flood_exposure()
fmap = create_utility_split_map(stations_gdf, zoom=12)
fmap.save("rrwwa_flood_exposure_map.html")
print(kpis)""",
            key="ch01_r1",
        )

    with tab2:
        st.subheader("Nyquist Open-Sensor Spatial & Temporal Matching")
        render_formula_box(
            "Spatial Nyquist Sampling & Cadence Constraints",
            r"\Delta x_{\text{pixel}} \le \frac{L_{\text{feature}}}{2} \qquad \text{and} \qquad \Delta t_{\text{revisit}} \le \Delta t_{\text{req}}",
            "A sensor must provide at least two pixels across the smallest target hydro-feature and revisit frequently enough for operational decisions.",
        )

        s1, s2 = st.columns(2)
        feature_scale_m = s1.slider(
            "Target Feature Scale (m)",
            min_value=0.3,
            max_value=200.0,
            value=20.0,
            step=0.5,
            key="ch01_feat_scale",
        )
        revisit_req_hours = s2.slider(
            "Max Acceptable Revisit (hours)",
            min_value=12.0,
            max_value=720.0,
            value=168.0,
            step=12.0,
            key="ch01_revisit_hr",
        )

        sensor_df = match_sensor_resolution(feature_scale_m=feature_scale_m, revisit_req_hours=revisit_req_hours)
        rec_count = int(sensor_df["recommended"].sum())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Required Pixel ≤", f"{feature_scale_m / 2.0:.2f} m")
        m2.metric("Recommended Sensors", f"{rec_count} / {len(sensor_df)}")
        m3.metric("Spatially Suitable", f"{int(sensor_df['spatially_suitable'].sum())}")
        m4.metric("Temporally Suitable", f"{int(sensor_df['temporally_suitable'].sum())}")

        plot_df = sensor_df.copy()
        plot_df["status"] = np.where(
            plot_df["recommended"],
            "Recommended",
            np.where(
                plot_df["spatially_suitable"],
                "Spatial Only",
                np.where(plot_df["temporally_suitable"], "Temporal Only", "Unsuitable"),
            ),
        )
        fig = px.scatter(
            plot_df,
            x="spatial_res_m",
            y="revisit_hours",
            color="status",
            text="sensor",
            hover_data=["provider", "modality", "primary_water_use"],
            log_x=True,
            log_y=True,
            color_discrete_map={
                "Recommended": FOREST,
                "Spatial Only": AMBER,
                "Temporal Only": TEAL,
                "Unsuitable": CRIMSON,
            },
            title="Open Earth-Observation Sensors vs. Utility Requirement Envelope",
        )
        fig.update_traces(marker=dict(size=13, line=dict(width=1, color="#1f2937")), textposition="top center")
        fig.add_vline(x=feature_scale_m / 2.0, line_dash="dash", line_color=NAVY, annotation_text="Nyquist limit")
        fig.add_hline(y=revisit_req_hours, line_dash="dash", line_color=TEAL, annotation_text="Max revisit")
        fig.update_layout(height=420, xaxis_title="Spatial Resolution (m, log)", yaxis_title="Revisit Interval (hr, log)")
        st.plotly_chart(fig, width="stretch")

        st.dataframe(sensor_df, hide_index=True, width="stretch")
        render_df_download(sensor_df, "rrwwa_sensor_match.csv", key="ch01_r2_csv")

        render_code_alignment(
            "geowater.ch01_utilities",
            """from geowater.ch01_utilities import match_sensor_resolution

df_sensors = match_sensor_resolution(feature_scale_m=20.0, revisit_req_hours=168.0)
print(df_sensors[["sensor", "spatial_res_m", "revisit_hours", "recommended"]])""",
            key="ch01_r2",
        )

    with tab3:
        st.subheader("Utility GeoAI Readiness & TAM Scorecard")
        render_formula_box(
            "Normalized Weighted TAM Composite Index (0–100)",
            r"S_i = 100 \times \frac{\sum_{k=1}^{6} \tilde{w}_k \, x_{ik}}{5}, \qquad \tilde{w}_k = \frac{w_k}{\sum_{j=1}^{6} w_j}",
            "Use cases scoring ≥ 82 enter Wave 1 Quick Wins; 72–82 enter Wave 2 Strategic; < 72 enter Wave 3 Foundation.",
        )

        st.markdown("**Adjust Governance Dimension Weights**")
        wc1, wc2, wc3 = st.columns(3)
        w_use = wc1.slider("Perceived Usefulness", 0.05, 0.50, 0.25, 0.05, key="ch01_w_use")
        w_ease = wc2.slider("Ease of Use", 0.05, 0.50, 0.15, 0.05, key="ch01_w_ease")
        w_data = wc3.slider("Data Readiness", 0.05, 0.50, 0.20, 0.05, key="ch01_w_data")
        wc4, wc5, wc6 = st.columns(3)
        w_pe = wc4.slider("PE Interpretability", 0.05, 0.50, 0.15, 0.05, key="ch01_w_pe")
        w_lic = wc5.slider("Licensing Savings", 0.05, 0.50, 0.10, 0.05, key="ch01_w_lic")
        w_sec = wc6.slider("Cybersecurity Posture", 0.05, 0.50, 0.15, 0.05, key="ch01_w_sec")

        weights = {
            "perceived_usefulness": w_use,
            "perceived_ease_of_use": w_ease,
            "data_readiness": w_data,
            "pe_interpretability": w_pe,
            "licensing_savings": w_lic,
            "cybersecurity_posture": w_sec,
        }
        score_df = compute_tam_readiness_scorecard(weights=weights)

        top_row = score_df.iloc[0]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Rank #1 Use Case", str(top_row["use_case"]))
        k2.metric("Top Score", f"{top_row['composite_score']:.1f} / 100")
        k3.metric("Wave 1 Quick Wins", f"{int((score_df['priority_tier'] == 'Wave 1 Quick Win').sum())}")
        k4.metric("Total Est. Annual Benefit", f"${score_df['est_annual_benefit_usd'].sum():,.0f}")

        fig_tam = px.bar(
            score_df.sort_values("composite_score", ascending=True),
            x="composite_score",
            y="use_case",
            orientation="h",
            color="priority_tier",
            text="composite_score",
            color_discrete_map={
                "Wave 1 Quick Win": FOREST,
                "Wave 2 Strategic": TEAL,
                "Wave 3 Foundation": AMBER,
            },
            title="RRWWA GeoAI Use-Case Readiness Ranking",
        )
        fig_tam.add_vline(x=82, line_dash="dash", line_color=FOREST, annotation_text="Wave 1 (82)")
        fig_tam.add_vline(x=72, line_dash="dot", line_color=TEAL, annotation_text="Wave 2 (72)")
        fig_tam.update_layout(height=400, xaxis_range=[0, 105], xaxis_title="Composite Score (0–100)", yaxis_title="")
        st.plotly_chart(fig_tam, width="stretch")

        st.dataframe(score_df, hide_index=True, width="stretch")
        render_df_download(score_df, "rrwwa_tam_scorecard.csv", key="ch01_r3_csv")

        render_code_alignment(
            "geowater.ch01_utilities",
            """from geowater.ch01_utilities import compute_tam_readiness_scorecard

scorecard = compute_tam_readiness_scorecard(
    weights={
        "perceived_usefulness": 0.25,
        "perceived_ease_of_use": 0.15,
        "data_readiness": 0.20,
        "pe_interpretability": 0.15,
        "licensing_savings": 0.10,
        "cybersecurity_posture": 0.15,
    }
)
print(scorecard[["rank", "use_case", "composite_score", "priority_tier"]])""",
            key="ch01_r3",
        )


def render_ch02() -> None:
    """Chapter 2: Reproducible Environments & the OpenGeos Ecosystem."""
    render_chapter_banner(
        chapter_num=2,
        part="Part I: Foundations & Open-Source GeoAI Stack",
        title="Reproducible Environments & the OpenGeos Ecosystem",
        subtitle="Standardized STAC search APIs, COG range-request I/O economics, and immutable runtime manifests.",
        story=(
            "Marcus Chen is replacing ad-hoc 480 MB desktop GeoTIFF downloads with cloud-native STAC, "
            "COG, and GeoParquet pipelines so RRWWA flood analyses remain auditable across engineering "
            "consultants and regulatory reviews."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 2.1: STAC Search Spec Builder",
            "Recipe 2.2: COG vs. Legacy I/O Scaling",
            "Recipe 2.3: Reproducibility Manifest",
        ]
    )

    with tab1:
        st.subheader("Standardized STAC Item Search POST Builder")
        render_formula_box(
            "STAC Spatiotemporal Filter Predicate",
            r"\mathcal{I} = \{ s \in \mathcal{C} \mid \text{BBox}(s) \cap B_{\text{AOI}} \neq \emptyset,\; t_s \in [t_0, t_1],\; c_s \le c_{\max} \}",
            "Cloud-cover filtering is automatically injected for optical collections and omitted for cloud-penetrating SAR or DEM catalogs.",
        )

        c1, c2 = st.columns(2)
        collection = c1.selectbox(
            "STAC Collection",
            options=["sentinel-2-l2a", "sentinel-1-rtc", "landsat-c2-l2", "cop-dem-glo-30", "naip"],
            index=0,
            key="ch02_collection",
        )
        max_cloud_pct = c2.slider(
            "Max Cloud Cover (%)",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
            step=5.0,
            key="ch02_cloud",
        )

        d1, d2 = st.columns(2)
        start_date = d1.text_input("Start Date (ISO)", value="2025-04-01", key="ch02_start")
        end_date = d2.text_input("End Date (ISO)", value="2025-05-15", key="ch02_end")

        b1, b2, b3, b4 = st.columns(4)
        west = b1.number_input("West Lon", value=-90.29, step=0.01, format="%.3f", key="ch02_w")
        south = b2.number_input("South Lat", value=38.56, step=0.01, format="%.3f", key="ch02_s")
        east = b3.number_input("East Lon", value=-90.11, step=0.01, format="%.3f", key="ch02_e")
        north = b4.number_input("North Lat", value=38.68, step=0.01, format="%.3f", key="ch02_n")

        try:
            spec = build_stac_search_spec(
                bbox=(west, south, east, north),
                date_range=(start_date, end_date),
                collection=collection,
                max_cloud_pct=max_cloud_pct,
            )
            k1, k2, k3 = st.columns(3)
            k1.metric("Collection", spec["collection"])
            k2.metric("Sensor Type", "Optical" if spec["is_optical"] else "SAR / Elevation")
            k3.metric("Mapped Band Aliases", str(len(spec["band_aliases"])))

            st.caption(spec["collection_notes"])
            st.json(spec)

            if spec["band_aliases"]:
                alias_df = pd.DataFrame(
                    [{"logical_name": k, "asset_band": v} for k, v in spec["band_aliases"].items()]
                )
                st.dataframe(alias_df, hide_index=True, width="stretch")

            st.download_button(
                "Download STAC Search Spec (JSON)",
                data=json.dumps(spec, indent=2).encode("utf-8"),
                file_name=f"stac_search_{collection}.json",
                mime="application/json",
                key="ch02_r1_json",
            )
        except ValueError as exc:
            st.error(f"Invalid STAC parameters: {exc}")

        render_code_alignment(
            "geowater.ch02_opengeos",
            """from geowater.ch02_opengeos import build_stac_search_spec

spec = build_stac_search_spec(
    bbox=(-90.29, 38.56, -90.11, 38.68),
    date_range=("2025-04-01", "2025-05-15"),
    collection="sentinel-2-l2a",
    max_cloud_pct=20.0,
)
print(spec["endpoint_url"], spec["payload"])""",
            key="ch02_r1",
        )

    with tab2:
        st.subheader("Cloud-Optimized GeoTIFF (COG) vs. Legacy GeoTIFF I/O")
        render_formula_box(
            "COG HTTP Range-Request Transfer Volume",
            r"B_{\text{COG}}(f) = B_{\text{hdr}} + N_{\text{tiles}}(f) \cdot \left(\frac{B_{\text{scene}}}{N_{\text{total}}} + B_{\text{oh}}\right)",
            "Fetching only intersecting 512×512 internal tiles eliminates transferring >90% of a Sentinel-2 granule for typical utility AOIs.",
        )

        s1, s2 = st.columns(2)
        scene_size_mb = s1.slider(
            "Full Scene Size (MiB)",
            min_value=100,
            max_value=1200,
            value=480,
            step=20,
            key="ch02_scene_mb",
        )
        tile_overhead_kb = s2.slider(
            "Per-Tile Overhead (KiB)",
            min_value=32,
            max_value=512,
            value=180,
            step=16,
            key="ch02_tile_oh",
        )

        io_df = simulate_cog_vs_legacy_io(
            scene_size_mb=float(scene_size_mb), tile_overhead_kb=float(tile_overhead_kb)
        )
        row_1pct = io_df.loc[io_df["aoi_pct"] == 1.0].iloc[0]
        row_5pct = io_df.loc[io_df["aoi_pct"] == 5.0].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("1% AOI COG Transfer", f"{row_1pct['cog_mb']} MiB", f"-{row_1pct['bytes_saved_pct']}%")
        m2.metric("1% AOI Speedup", f"{row_1pct['speedup_factor']}×")
        m3.metric("5% AOI COG Transfer", f"{row_5pct['cog_mb']} MiB", f"-{row_5pct['bytes_saved_pct']}%")
        m4.metric("5% AOI Speedup", f"{row_5pct['speedup_factor']}×")

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=io_df["aoi_pct"],
                y=io_df["legacy_mb"],
                mode="lines+markers",
                name="Legacy Full-Scene GeoTIFF (MiB)",
                line=dict(color=CRIMSON, width=2.5, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=io_df["aoi_pct"],
                y=io_df["cog_mb"],
                mode="lines+markers",
                name="Cloud-Optimized GeoTIFF (MiB)",
                line=dict(color=TEAL, width=3),
            )
        )
        fig.update_layout(
            title="Bytes Transferred vs. Requested AOI Fraction",
            xaxis_title="AOI Footprint (% of Full Scene)",
            yaxis_title="Transfer Volume (MiB)",
            height=380,
        )
        st.plotly_chart(fig, width="stretch")

        st.dataframe(io_df, hide_index=True, width="stretch")
        render_df_download(io_df, "rrwwa_cog_vs_legacy_io.csv", key="ch02_r2_csv")

        render_code_alignment(
            "geowater.ch02_opengeos",
            """from geowater.ch02_opengeos import simulate_cog_vs_legacy_io

io_df = simulate_cog_vs_legacy_io(scene_size_mb=480.0, tile_overhead_kb=180.0)
print(io_df[["aoi_pct", "cog_mb", "legacy_mb", "bytes_saved_pct", "speedup_factor"]])""",
            key="ch02_r2",
        )

    with tab3:
        st.subheader("Live Runtime Reproducibility Manifest")
        if st.button("Refresh Environment Manifest", key="ch02_refresh_manifest"):
            _cached_repro_manifest.clear()
        manifest = _cached_repro_manifest()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Python", manifest["python_version"])
        m2.metric("Core Packages Installed", str(len(manifest["packages"])))
        m3.metric("Optional Missing", str(len(manifest["optional_missing"])))
        m4.metric("SHA-256 Digest", manifest["manifest_sha256"][:12] + "…")

        pkg_df = pd.DataFrame(
            [{"package": k, "version": v} for k, v in sorted(manifest["packages"].items())]
        )
        st.dataframe(pkg_df, hide_index=True, width="stretch")

        if manifest["optional_missing"]:
            st.caption(f"Optional packages not installed in this environment: {', '.join(manifest['optional_missing'])}")

        c1, c2 = st.columns(2)
        with c1:
            render_df_download(pkg_df, "geowater_package_versions.csv", key="ch02_r3_csv")
        with c2:
            st.download_button(
                "Download Full Manifest (JSON)",
                data=json.dumps(manifest, indent=2).encode("utf-8"),
                file_name="repro_manifest.json",
                mime="application/json",
                key="ch02_r3_json",
            )

        render_code_alignment(
            "geowater.ch02_opengeos",
            """from geowater.ch02_opengeos import (
    convert_raster_to_cog,
    export_geoparquet_with_metadata,
    generate_repro_manifest,
)
from geowater.datasets import make_rrwwa_pump_stations, make_synthetic_dem

dem, _ = make_synthetic_dem()
cog_meta = convert_raster_to_cog(dem, "artifacts/rrwwa_dem_cog.tif", crs="EPSG:5070")
pq_meta = export_geoparquet_with_metadata(make_rrwwa_pump_stations(), "artifacts/pump_stations.parquet")
manifest = generate_repro_manifest()
print(manifest["manifest_sha256"])""",
            key="ch02_r3",
        )


def render_ch03() -> None:
    """Chapter 3: Geospatial Data Essentials for Hydro-Infrastructure."""
    render_chapter_banner(
        chapter_num=3,
        part="Part I: Foundations & Open-Source GeoAI Stack",
        title="Geospatial Data Essentials for Hydro-Infrastructure",
        subtitle="DuckDB SQL pipe-equity joins, 3D storm rainfall cubes, CRS distortion audits, and GeoAI chip tiling.",
        story=(
            "Before training a single model, Priya Nair and Elena Vasquez audit projection distortion, "
            "intersect aging mains against CDC-style Social Vulnerability Index (SVI) tracts in DuckDB, "
            "and prepare padded training chips from convective storm cubes."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 3.1: Pipe-Tract Exposure (DuckDB)",
            "Recipe 3.2: Storm Rainfall Cube",
            "Recipe 3.3: CRS Audit & Chip Tiling",
        ]
    )

    with tab1:
        st.subheader("Pipe-Network Exposure Across Census Tracts via DuckDB SQL")
        target_crs = st.selectbox(
            "Projected Metric CRS",
            options=["EPSG:5070", "EPSG:3857", "EPSG:32615"],
            index=0,
            key="ch03_target_crs",
        )
        summary_df, audit = pipe_tract_exposure_duckdb(target_crs=target_crs)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Pipe Length", f"{audit['total_pipe_length_km']} km", f"{audit['n_intersections']} intersections")
        k2.metric("Pre-1970 Mains", f"{audit['pre1970_length_km']} km", f"{audit['pct_pre1970_overall']}%")
        k3.metric("EJ Priority Tracts", f"{audit['ej_tract_count']}")
        k4.metric("EJ Pre-1970 Length", f"{audit['ej_pre1970_length_km']} km")

        fig = px.bar(
            summary_df.sort_values("total_length_m", ascending=False),
            x="tract_id",
            y=["pre1970_length_m", "total_length_m"],
            barmode="group",
            color_discrete_map={"pre1970_length_m": CRIMSON, "total_length_m": NAVY},
            hover_data=["svi", "ej_priority", "mean_pacp_score", "rehab_exposure_usd"],
            title=f"Total vs. Pre-1970 Pipe Exposure by Tract ({target_crs})",
        )
        fig.update_layout(height=380, xaxis_title="Census Tract ID", yaxis_title="Length (m)")
        st.plotly_chart(fig, width="stretch")

        with st.expander("Auditable DuckDB SQL Query Executed", expanded=False):
            st.caption(f"DuckDB v{audit['duckdb_version']} • Target CRS: {audit['target_crs']}")
            st.code(audit["sql_executed"], language="sql")

        st.dataframe(summary_df, hide_index=True, width="stretch")
        render_df_download(summary_df, "rrwwa_pipe_tract_exposure.csv", key="ch03_r1_csv")

        render_code_alignment(
            "geowater.ch03_data_essentials",
            """from geowater.ch03_data_essentials import pipe_tract_exposure_duckdb

summary_df, audit = pipe_tract_exposure_duckdb(target_crs="EPSG:5070")
print(audit["sql_executed"])
print(summary_df.head())""",
            key="ch03_r1",
        )

    with tab2:
        st.subheader("3D Spatiotemporal Storm Rainfall Cube Analyzer")
        render_formula_box(
            "Convective Exceedance & Storm Centroid Trajectory",
            r"f_{\text{cell}}(\tau) = \frac{1}{N_x N_y} \sum_{y,x} \mathbb{I}\!\left[\max_t R(t,y,x) \ge \tau\right], \qquad \mathbf{c}_t = \frac{\sum_{y,x} R(t,y,x)\,(y,x)}{\sum_{y,x} R(t,y,x)}",
            "Tracking intensity-weighted storm centroids alongside rolling 6-hour depths flags flash-flood corridors before gauges peak.",
        )

        threshold_mm_hr = st.slider(
            "Intensity Exceedance Threshold (mm/hr)",
            min_value=5.0,
            max_value=40.0,
            value=20.0,
            step=1.0,
            key="ch03_storm_thresh",
        )
        cube_res = analyze_storm_cube(threshold_mm_hr=threshold_mm_hr)
        s = cube_res["summary"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Peak 1-hr Basin Mean", f"{s['peak_1hr_mm']} mm", f"Hour {s['peak_1hr_hour']:.0f}")
        m2.metric("Peak 6-hr Accumulation", f"{s['peak_6hr_mm']} mm")
        m3.metric("Basin Total Depth", f"{s['basin_total_depth_mm']} mm", f"Max cell {s['max_cell_total_depth_mm']} mm")
        m4.metric("Cell Exceedance", f"{s['exceedance_cell_fraction'] * 100:.1f}%")

        c1, c2 = st.columns(2)
        with c1:
            fig_hy = go.Figure()
            fig_hy.add_trace(
                go.Bar(
                    x=cube_res["t_hrs"],
                    y=cube_res["basin_mean_mm_hr"],
                    name="Basin Mean (mm/hr)",
                    marker_color=TEAL,
                )
            )
            fig_hy.add_trace(
                go.Scatter(
                    x=cube_res["t_hrs"],
                    y=cube_res["basin_max_mm_hr"],
                    mode="lines+markers",
                    name="Basin Max Cell (mm/hr)",
                    line=dict(color=CRIMSON, width=2.2),
                )
            )
            fig_hy.add_hline(y=threshold_mm_hr, line_dash="dash", line_color=AMBER, annotation_text=f"{threshold_mm_hr} mm/hr")
            fig_hy.update_layout(
                title="Storm Hyetograph (Basin Mean vs. Peak Cell)",
                xaxis_title="Hour",
                yaxis_title="Rainfall Rate (mm/hr)",
                height=380,
            )
            st.plotly_chart(fig_hy, width="stretch")

        with c2:
            fig_map = px.imshow(
                cube_res["cumulative_depth_mm"],
                origin="lower",
                color_continuous_scale="Blues",
                labels=dict(color="Depth (mm)"),
                title="Cumulative Rainfall Depth & Storm Centroid Track",
            )
            cent = cube_res["centroid_yx"]
            valid = np.isfinite(cent[:, 0]) & np.isfinite(cent[:, 1])
            if valid.any():
                fig_map.add_trace(
                    go.Scatter(
                        x=cent[valid, 1],
                        y=cent[valid, 0],
                        mode="lines+markers",
                        name="Storm Centroid",
                        line=dict(color=CRIMSON, width=2),
                        marker=dict(size=6, color=AMBER),
                    )
                )
            fig_map.update_layout(height=380, xaxis_title="Grid X", yaxis_title="Grid Y")
            st.plotly_chart(fig_map, width="stretch")

        hyeto_df = pd.DataFrame(
            {
                "hour": cube_res["t_hrs"],
                "basin_mean_mm_hr": np.round(cube_res["basin_mean_mm_hr"], 3),
                "basin_max_mm_hr": np.round(cube_res["basin_max_mm_hr"], 3),
            }
        )
        render_df_download(hyeto_df, "rrwwa_storm_hyetograph.csv", key="ch03_r2_csv")

        render_code_alignment(
            "geowater.ch03_data_essentials",
            """from geowater.ch03_data_essentials import analyze_storm_cube

res = analyze_storm_cube(threshold_mm_hr=20.0)
print(res["summary"])""",
            key="ch03_r2",
        )

    with tab3:
        st.subheader("CRS Distortion Audit & GeoAI Overlapping Chip Tiling")
        render_formula_box(
            "Planar vs. Ellipsoidal Distortion Error",
            r"\varepsilon_A = 100 \times \frac{A_{\text{planar}} - A_{\text{geodesic}}}{A_{\text{geodesic}}}, \qquad \text{Overlap} = \frac{S - \text{stride}}{S}",
            "EPSG:5070 (Albers Equal Area) preserves watershed area within <0.1% across CONUS, whereas EPSG:3857 inflates area dramatically with latitude.",
        )

        pipe_length_m = st.slider(
            "Test Geodesic Square Side Length (m)",
            min_value=100,
            max_value=5000,
            value=1000,
            step=100,
            key="ch03_pipe_len",
        )
        crs_df = audit_crs_distortion(pipe_length_m=float(pipe_length_m))

        fig_crs = px.line(
            crs_df,
            x="latitude_deg",
            y="area_error_pct",
            color="crs",
            markers=True,
            color_discrete_map={"EPSG:4326": CRIMSON, "EPSG:3857": AMBER, "EPSG:5070": FOREST},
            title="Planar Area Distortion (%) vs. Latitude",
        )
        fig_crs.update_layout(height=360, xaxis_title="Latitude (°N)", yaxis_title="Area Error (%)")
        st.plotly_chart(fig_crs, width="stretch")

        st.dataframe(crs_df, hide_index=True, width="stretch")
        render_df_download(crs_df, "rrwwa_crs_distortion_audit.csv", key="ch03_r3_crs_csv")

        st.divider()
        st.markdown("#### Overlapping Image/Mask Chip Tiling Calculator")
        t1, t2 = st.columns(2)
        chip_size = t1.selectbox("Chip Size (px)", options=[16, 32, 64], index=1, key="ch03_chip_size")
        stride = t2.slider(
            "Stride (px)",
            min_value=max(4, chip_size // 4),
            max_value=chip_size,
            value=max(4, (chip_size * 3) // 4),
            step=4,
            key="ch03_chip_stride",
        )

        cube, _, _ = make_synthetic_storm_cube()
        cum_depth = cube.sum(axis=0)
        exceed_mask = (cube.max(axis=0) >= 20.0).astype(np.uint8)
        chip_res = generate_overlapping_chips(cum_depth, mask=exceed_mask, chip_size=chip_size, stride=stride)
        cs = chip_res["summary"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Chips", str(cs["n_chips"]))
        c2.metric("Overlap", f"{cs['overlap_pct']}%", f"{cs['overlap_px']} px")
        c3.metric("Padded Shape", f"{cs['padded_shape'][0]}×{cs['padded_shape'][1]}")
        c4.metric("Positive Chips", str(cs["chips_with_positive"]))

        st.dataframe(chip_res["metadata"].head(25), hide_index=True, width="stretch")
        render_df_download(chip_res["metadata"], "rrwwa_chip_tiling_metadata.csv", key="ch03_r3_chip_csv")

        render_code_alignment(
            "geowater.ch03_data_essentials",
            """from geowater.ch03_data_essentials import audit_crs_distortion, generate_overlapping_chips
from geowater.datasets import make_synthetic_storm_cube

crs_df = audit_crs_distortion(pipe_length_m=1000.0)
cube, _, _ = make_synthetic_storm_cube()
chips = generate_overlapping_chips(cube.sum(axis=0), mask=(cube.max(axis=0) >= 20.0), chip_size=32, stride=24)
print(chips["summary"])""",
            key="ch03_r3",
        )
