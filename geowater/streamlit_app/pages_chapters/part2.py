"""Part II Streamlit chapter runners: Chapters 4, 5, and 6."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium

from geowater.ch04_watershed import (
    classify_lidar_surfaces,
    compute_depression_ponding_volumes,
    delineate_watershed_pipeline,
)
from geowater.ch05_flood import (
    detect_sar_flood_extent,
    fuse_optical_sar_flood,
    score_lift_station_exposure,
)
from geowater.ch06_segmentation import (
    clean_water_polygons,
    evaluate_segmentation_masks,
    make_synthetic_aerial_water_scene,
    prompted_water_segmentation,
)
from geowater.datasets import RRWWA_CENTER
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
def _cached_watershed(cell_size_m: float, stream_threshold: int) -> dict:
    return delineate_watershed_pipeline(cell_size_m=cell_size_m, stream_threshold=stream_threshold)


@st.cache_data(show_spinner=False)
def _cached_lidar(seed: int) -> dict:
    return classify_lidar_surfaces(seed=seed)


@st.cache_data(show_spinner=False)
def _cached_sar(delta_db_thresh: float, slope_max_deg: float, hand_max_m: float, speckle_kernel: int) -> dict:
    return detect_sar_flood_extent(
        delta_db_thresh=delta_db_thresh,
        slope_max_deg=slope_max_deg,
        hand_max_m=hand_max_m,
        speckle_kernel=speckle_kernel,
    )


@st.cache_data(show_spinner=False)
def _cached_aerial_scene(seed: int = 42) -> dict:
    return make_synthetic_aerial_water_scene(seed=seed)


def render_ch04() -> None:
    """Chapter 4: Watershed Delineation & LiDAR Processing with WhiteboxTools."""
    render_chapter_banner(
        chapter_num=4,
        part="Part II: Terrain, Hydrology & Flood Intelligence",
        title="Watershed Delineation & LiDAR Processing with WhiteboxTools",
        subtitle="Hydrologic DEM conditioning, road-berm breaching, LiDAR CHM filtering, and urban depression storage.",
        story=(
            "A raised arterial road embankment artificially blocks flow in RRWWA's Mill Creek DEM. "
            "Elena Vasquez runs least-cost culvert breaching, filters noisy airborne LiDAR returns, "
            "and ranks stormwater ponding depressions for green-infrastructure retrofits."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 4.1: Watershed Delineation",
            "Recipe 4.2: LiDAR DEM/DSM/CHM",
            "Recipe 4.3: Depression Ponding Volumes",
        ]
    )

    with tab1:
        st.subheader("Hydrologically Conditioned D8 Watershed Pipeline")
        render_formula_box(
            "Drainage Density & D8 Contributing Area",
            r"D_d = \frac{\sum L_{\text{stream}}}{A_{\text{basin}}}, \qquad A_{\text{cell}}(i,j) = \Delta x^2 \cdot \left(1 + \sum_{u \to (i,j)} C_u\right)",
            "Priority-flood filling plus least-cost road-berm breaching guarantees a cycle-free drainage network without artificial impoundments.",
        )

        c1, c2 = st.columns(2)
        stream_threshold = c1.slider(
            "Stream Extraction Threshold (cells)",
            min_value=15,
            max_value=120,
            value=45,
            step=5,
            key="ch04_stream_thresh",
        )
        cell_size_m = c2.selectbox(
            "DEM Cell Size (m)",
            options=[10.0, 30.0, 60.0],
            index=1,
            key="ch04_cell_size",
        )

        ws_res = _cached_watershed(cell_size_m=float(cell_size_m), stream_threshold=int(stream_threshold))
        m = ws_res["metrics"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Watershed Area", f"{m['area_km2']} km²", f"{m['area_ha']} ha")
        k2.metric("Stream Length", f"{m['stream_length_km']} km", f"D_d={m['drainage_density']} km/km²")
        k3.metric("Road Berm Breach", f"{m['road_berm_breach_m']} m", f"Max fill {m['max_fill_depth_m']} m")
        k4.metric("Pour-Point Snap", f"{m['snap_distance_m']} m", f"{m['max_accum_cells']} cells")

        h1, h2, h3 = st.columns(3)
        with h1:
            fig_dem = px.imshow(
                ws_res["dem_breached"],
                origin="lower",
                color_continuous_scale="Earth",
                labels=dict(color="Elev (m)"),
                title="Breached DEM (m)",
            )
            fig_dem.update_layout(height=320)
            st.plotly_chart(fig_dem, width="stretch")

        with h2:
            fig_acc = px.imshow(
                np.log10(np.maximum(ws_res["flow_accum"], 1)),
                origin="lower",
                color_continuous_scale="Blues",
                labels=dict(color="log10 cells"),
                title="D8 Flow Accumulation (log10)",
            )
            fig_acc.update_layout(height=320)
            st.plotly_chart(fig_acc, width="stretch")

        with h3:
            overlay = ws_res["watershed"].astype(int) + (ws_res["streams"] & ws_res["watershed"]).astype(int)
            fig_ws = px.imshow(
                overlay,
                origin="lower",
                color_continuous_scale=[[0.0, "#eef2f6"], [0.5, TEAL], [1.0, NAVY]],
                labels=dict(color="Class"),
                title="Watershed Mask (1) + Streams (2)",
            )
            sr, sc = m["snapped_rc"]
            fig_ws.add_trace(
                go.Scatter(
                    x=[sc],
                    y=[sr],
                    mode="markers",
                    name="Outlet",
                    marker=dict(size=10, color=CRIMSON, symbol="star"),
                )
            )
            fig_ws.update_layout(height=320, coloraxis_showscale=False)
            st.plotly_chart(fig_ws, width="stretch")

        metrics_df = pd.DataFrame([{"metric": k, "value": str(v)} for k, v in m.items()])
        render_df_download(metrics_df, "rrwwa_watershed_metrics.csv", key="ch04_r1_csv")

        render_code_alignment(
            "geowater.ch04_watershed",
            """from geowater.ch04_watershed import delineate_watershed_pipeline

res = delineate_watershed_pipeline(cell_size_m=30.0, stream_threshold=45)
print(res["metrics"])""",
            key="ch04_r1",
        )

    with tab2:
        st.subheader("Airborne LiDAR DEM, DSM & Canopy Height Model (CHM)")
        render_formula_box(
            "Canopy Height Model & Robust MAD Outlier Filter",
            r"\text{CHM} = \max\!\left(0,\; \text{DSM}_{\text{clean}} - \text{DEM}_{\text{bare}}\right), \qquad z_r = \frac{|r_{ij}|}{1.4826 \cdot \text{MAD}(r)}",
            "A local-median MAD filter suppresses bird and multipath elevation spikes before extracting buildings, canopy, and bridge decks.",
        )

        lidar_seed = st.slider("Synthetic LiDAR Tile Seed", min_value=1, max_value=99, value=42, key="ch04_lidar_seed")
        lidar = _cached_lidar(seed=lidar_seed)
        ls = lidar["summary"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mean Canopy Height", f"{ls['mean_canopy_height_m']} m", f"Max {ls['max_canopy_height_m']} m")
        k2.metric("Outliers Removed", f"{ls['outlier_count_removed']} / {ls['outlier_count_injected']}")
        k3.metric("Building Fraction", f"{ls['building_area_fraction'] * 100:.1f}%")
        k4.metric("Vegetation Fraction", f"{ls['vegetation_area_fraction'] * 100:.1f}%")

        c1, c2, c3 = st.columns(3)
        with c1:
            fig_bare = px.imshow(
                lidar["dem_bare"], origin="lower", color_continuous_scale="Earth", title="Bare-Earth DEM (m)"
            )
            fig_bare.update_layout(height=300)
            st.plotly_chart(fig_bare, width="stretch")
        with c2:
            fig_chm = px.imshow(
                lidar["chm"], origin="lower", color_continuous_scale="Viridis", title="Canopy Height Model (m)"
            )
            fig_chm.update_layout(height=300)
            st.plotly_chart(fig_chm, width="stretch")
        with c3:
            fig_cls = px.imshow(
                lidar["classification"],
                origin="lower",
                color_continuous_scale=[
                    [0.0, "#cbd5e1"],
                    [0.25, FOREST],
                    [0.50, NAVY],
                    [0.75, AMBER],
                    [1.0, CRIMSON],
                ],
                zmin=0,
                zmax=4,
                title="LiDAR Class (0=Gnd,1=Veg,2=Bldg,3=Brg,4=Out)",
            )
            fig_cls.update_layout(height=300, coloraxis_showscale=False)
            st.plotly_chart(fig_cls, width="stretch")

        cls_counts = pd.DataFrame(
            [
                {
                    "class_id": cid,
                    "label": label,
                    "pixels": int((lidar["classification"] == cid).sum()),
                    "area_pct": round(100.0 * float((lidar["classification"] == cid).mean()), 2),
                }
                for cid, label in lidar["class_labels"].items()
            ]
        )
        fig_bar = px.bar(cls_counts, x="label", y="area_pct", color="label", title="Classified Surface Share (%)")
        fig_bar.update_layout(height=300, showlegend=False, xaxis_title="", yaxis_title="Area (%)")
        st.plotly_chart(fig_bar, width="stretch")
        render_df_download(cls_counts, "rrwwa_lidar_class_summary.csv", key="ch04_r2_csv")

        render_code_alignment(
            "geowater.ch04_watershed",
            """from geowater.ch04_watershed import classify_lidar_surfaces

lidar = classify_lidar_surfaces(nx=100, ny=60, seed=42)
print(lidar["summary"])""",
            key="ch04_r2",
        )

    with tab3:
        st.subheader("Urban Depression Ponding Volume & Culvert Screening")
        render_formula_box(
            "Connected Depression Storage Volume",
            r"V_k = \Delta x^2 \sum_{(i,j)\in D_k} \max\!\left(0,\; z^{\text{fill}}_{ij} - z^{\text{raw}}_{ij}\right)",
            "Depressions exceeding 50,000 m³ or 1.5 m depth are flagged as High risk for priority culvert inspection and detention retrofits.",
        )

        min_depth_m = st.slider(
            "Minimum Ponding Depth Threshold (m)",
            min_value=0.05,
            max_value=1.50,
            value=0.15,
            step=0.05,
            key="ch04_min_depth",
        )
        ws_base = _cached_watershed(cell_size_m=30.0, stream_threshold=45)
        depth_grid, dep_df = compute_depression_ponding_volumes(
            dem_raw=ws_base["dem_raw"],
            dem_filled=ws_base["dem_filled"],
            cell_size_m=30.0,
            min_depth_m=min_depth_m,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Depressions Found", str(len(dep_df)))
        k2.metric("Total Storage", f"{dep_df['storage_volume_m3'].sum():,.0f} m³" if not dep_df.empty else "0 m³")
        k3.metric("Max Ponding Depth", f"{float(depth_grid.max()):.2f} m")
        k4.metric("High-Risk Pockets", str(int((dep_df["risk_tier"] == "High").sum())) if not dep_df.empty else "0")

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            fig_dep = px.imshow(
                depth_grid,
                origin="lower",
                color_continuous_scale="YlGnBu",
                labels=dict(color="Depth (m)"),
                title="Stormwater Depression Ponding Depth (m)",
            )
            fig_dep.update_layout(height=360)
            st.plotly_chart(fig_dep, width="stretch")

        with c2:
            if not dep_df.empty:
                fig_vol = px.bar(
                    dep_df.head(12),
                    x="depression_id",
                    y="storage_volume_m3",
                    color="risk_tier",
                    color_discrete_map={"High": CRIMSON, "Moderate": AMBER, "Low": TEAL},
                    title="Top Depressions by Storage Volume (m³)",
                )
                fig_vol.update_layout(height=360, xaxis_title="Depression ID", yaxis_title="Volume (m³)")
                st.plotly_chart(fig_vol, width="stretch")
            else:
                st.info("No depressions exceed the selected minimum depth threshold.")

        st.dataframe(dep_df, hide_index=True, width="stretch")
        render_df_download(dep_df, "rrwwa_depression_ponding_volumes.csv", key="ch04_r3_csv")

        render_code_alignment(
            "geowater.ch04_watershed",
            """from geowater.ch04_watershed import compute_depression_ponding_volumes, delineate_watershed_pipeline

ws = delineate_watershed_pipeline(cell_size_m=30.0, stream_threshold=45)
depth_grid, dep_df = compute_depression_ponding_volumes(
    ws["dem_raw"], ws["dem_filled"], cell_size_m=30.0, min_depth_m=0.15
)
print(dep_df.head(10))""",
            key="ch04_r3",
        )


def render_ch05() -> None:
    """Chapter 5: Multi-Sensor Flood Mapping & Change Detection."""
    render_chapter_banner(
        chapter_num=5,
        part="Part II: Terrain, Hydrology & Flood Intelligence",
        title="Multi-Sensor Flood Mapping & Change Detection",
        subtitle="Sentinel-1 SAR flood detection, optical-SAR cloud-gap provenance fusion, and HAND/TWI station scoring.",
        story=(
            "During a cloudy spring river crest, optical satellites are partially occluded. "
            "Priya Nair fuses Sentinel-1 C-band SAR backscatter drops with clear-sky Sentinel-2 MNDWI "
            "and scores all 12 RRWWA lift stations by HAND and Topographic Wetness Index."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 5.1: SAR Flood Detection",
            "Recipe 5.2: Optical-SAR Fusion",
            "Recipe 5.3: Lift-Station Exposure",
        ]
    )

    with tab1:
        st.subheader("Sentinel-1 C-Band SAR Flood-Extent & Look-Alike Masking")
        render_formula_box(
            "SAR Backscatter Drop & Hydro-Geomorphic Masking",
            r"\Delta \sigma^0_{\text{VV}} = \sigma^0_{\text{post}} - \sigma^0_{\text{pre}} < \tau_{\Delta}, \qquad \beta \le \beta_{\max}, \qquad \text{HAND} \le H_{\max}",
            "Progressive masking strips permanent water, steep radar-shadow slopes, and smooth high-elevation urban parking lots.",
        )

        s1, s2, s3, s4 = st.columns(4)
        delta_db_thresh = s1.slider("ΔdB Threshold", -6.0, -1.0, -3.0, 0.25, key="ch05_delta_db")
        slope_max_deg = s2.slider("Max Slope (°)", 2.0, 15.0, 5.0, 0.5, key="ch05_slope_max")
        hand_max_m = s3.slider("Max HAND (m)", 4.0, 25.0, 12.0, 0.5, key="ch05_hand_max")
        speckle_kernel = s4.selectbox("Speckle Kernel", options=[1, 3, 5], index=1, key="ch05_kernel")

        sar_res = _cached_sar(delta_db_thresh, slope_max_deg, hand_max_m, int(speckle_kernel))
        k = sar_res["kpis"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Raw Flood Area", f"{k['raw_km2']} km²")
        m2.metric("Filtered Flood Area", f"{k['filtered_km2']} km²", f"-{k['false_positives_removed_pct']}% FP")
        m3.metric("Otsu Post Threshold", f"{k['otsu_thresh_db']} dB")
        m4.metric("IoU vs. Ground Truth", f"{k['iou_vs_truth']:.3f}")

        p1, p2, p3 = st.columns(3)
        with p1:
            fig_pre = px.imshow(
                sar_res["pre_db_filt"], origin="lower", zmin=-24, zmax=-6, color_continuous_scale="Gray", title="Pre-Event VV (dB)"
            )
            fig_pre.update_layout(height=300)
            st.plotly_chart(fig_pre, width="stretch")
        with p2:
            fig_post = px.imshow(
                sar_res["post_db_filt"], origin="lower", zmin=-24, zmax=-6, color_continuous_scale="Gray", title="Post-Event VV (dB)"
            )
            fig_post.update_layout(height=300)
            st.plotly_chart(fig_post, width="stretch")
        with p3:
            cls_map = sar_res["filtered_flood_mask"].astype(int) + sar_res["look_alikes_removed"].astype(int) * 2
            fig_filt = px.imshow(
                cls_map,
                origin="lower",
                zmin=0,
                zmax=2,
                color_continuous_scale=[[0.0, "#eef2f6"], [0.5, TEAL], [1.0, CRIMSON]],
                title="Filtered Flood (1) vs. Removed Look-Alikes (2)",
            )
            fig_filt.update_layout(height=300, coloraxis_showscale=False)
            st.plotly_chart(fig_filt, width="stretch")

        edges = sar_res["histograms"]["post_db_edges"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Bar(x=centers, y=sar_res["histograms"]["post_db_counts"], name="Post-Event VV", marker_color=NAVY)
        )
        fig_hist.add_vline(x=k["otsu_thresh_db"], line_dash="dash", line_color=CRIMSON, annotation_text="Otsu")
        fig_hist.update_layout(
            title="Post-Event Sentinel-1 VV Backscatter Histogram",
            xaxis_title="Backscatter (dB)",
            yaxis_title="Pixel Count",
            height=290,
        )
        st.plotly_chart(fig_hist, width="stretch")

        sar_kpi_df = pd.DataFrame([{"metric": mk, "value": mv} for mk, mv in k.items()])
        render_df_download(sar_kpi_df, "rrwwa_sar_flood_kpis.csv", key="ch05_r1_csv")

        render_code_alignment(
            "geowater.ch05_flood",
            """from geowater.ch05_flood import detect_sar_flood_extent

sar = detect_sar_flood_extent(
    delta_db_thresh=-3.0,
    slope_max_deg=5.0,
    hand_max_m=12.0,
    speckle_kernel=3,
)
print(sar["kpis"])""",
            key="ch05_r1",
        )

    with tab2:
        st.subheader("Cloud-Aware Optical-SAR Provenance Fusion")
        render_formula_box(
            "Clear-Sky Agreement (Cohen's κ)",
            r"\kappa = \frac{p_o - p_e}{1 - p_e}, \qquad \text{MNDWI} = \frac{\rho_{\text{Green}} - \rho_{\text{SWIR1}}}{\rho_{\text{Green}} + \rho_{\text{SWIR1}}}",
            "Every flooded pixel retains its observation provenance: Dry (0), SAR-only under clouds (1), Optical-only (2), or Both Confirmed (3).",
        )

        mndwi_thresh = st.slider("MNDWI Water Threshold", -0.20, 0.40, 0.05, 0.02, key="ch05_mndwi")
        sar_base = _cached_sar(delta_db_thresh, slope_max_deg, hand_max_m, int(speckle_kernel))
        fus = fuse_optical_sar_flood(sar_base["filtered_flood_mask"], mndwi_thresh=mndwi_thresh)
        fm = fus["metrics"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Clear-Sky IoU", f"{fm['iou']:.3f}")
        m2.metric("F1 / Dice", f"{fm['f1_dice']:.3f}")
        m3.metric("Cohen's κ", f"{fm['cohen_kappa']:.3f}")
        m4.metric("Cloud-Gap Recovered", f"{fm['cloud_gap_coverage_recovered_pct']:.1f}%")

        c1, c2 = st.columns([1.25, 1.0])
        with c1:
            fig_prov = px.imshow(
                fus["provenance"],
                origin="lower",
                zmin=0,
                zmax=3,
                color_continuous_scale=[
                    [0.0, "#eef2f6"],
                    [0.33, AMBER],
                    [0.66, TEAL],
                    [1.0, NAVY],
                ],
                title="Fusion Provenance (0=Dry, 1=SAR, 2=Opt, 3=Both)",
            )
            fig_prov.update_layout(height=360, coloraxis_showscale=False)
            st.plotly_chart(fig_prov, width="stretch")

        with c2:
            prov_df = pd.DataFrame(
                [
                    {"provenance": "Dry", "pixels": fm["count_dry"]},
                    {"provenance": "SAR_only", "pixels": fm["count_sar_only"]},
                    {"provenance": "Optical_only", "pixels": fm["count_optical_only"]},
                    {"provenance": "Both_confirmed", "pixels": fm["count_both_confirmed"]},
                ]
            )
            fig_pbar = px.bar(
                prov_df,
                x="provenance",
                y="pixels",
                color="provenance",
                color_discrete_map={
                    "Dry": "#94a3b8",
                    "SAR_only": AMBER,
                    "Optical_only": TEAL,
                    "Both_confirmed": NAVY,
                },
                title="Pixel Count by Sensor Provenance",
            )
            fig_pbar.update_layout(height=360, showlegend=False, xaxis_title="", yaxis_title="Pixels")
            st.plotly_chart(fig_pbar, width="stretch")

        fus_df = pd.DataFrame([{"metric": mk, "value": mv} for mk, mv in fm.items()])
        render_df_download(fus_df, "rrwwa_optical_sar_fusion.csv", key="ch05_r2_csv")

        render_code_alignment(
            "geowater.ch05_flood",
            """from geowater.ch05_flood import detect_sar_flood_extent, fuse_optical_sar_flood

sar = detect_sar_flood_extent()
fusion = fuse_optical_sar_flood(sar["filtered_flood_mask"], mndwi_thresh=0.05)
print(fusion["metrics"])""",
            key="ch05_r2",
        )

    with tab3:
        st.subheader("Lift-Station Flood Exposure Overlay (HAND & TWI)")
        render_formula_box(
            "Topographic Wetness Index (TWI) Proxy",
            r"\text{TWI} = \ln\!\left(\frac{a}{\tan \beta}\right)",
            "Low HAND combined with high TWI identifies both direct inundation and access-road washout risk around RRWWA lift stations.",
        )

        hand_cutoff_m = st.slider("HAND Watch Cutoff (m)", 1.5, 12.0, 4.5, 0.5, key="ch05_hand_cutoff")
        st_gdf, st_kpis = score_lift_station_exposure(hand_cutoff_m=hand_cutoff_m)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Inundated / Critical", str(st_kpis["inundated_critical_count"]))
        k2.metric("Watch / Near-Channel", str(st_kpis["watch_near_channel_count"]))
        k3.metric("Customers Affected", f"{st_kpis['customers_affected']:,}")
        k4.metric("MGD at Risk", f"{st_kpis['mgd_at_risk']} MGD", f"{st_kpis['access_road_risk_count']} road risk")

        c1, c2 = st.columns([1.2, 1.0])
        with c1:
            tier_colors = {
                "Inundated / Critical": CRIMSON,
                "Watch / Near-Channel": AMBER,
                "Safe": FOREST,
            }
            m = folium.Map(location=list(RRWWA_CENTER), zoom_start=12, tiles="OpenStreetMap", control_scale=True)
            for _, row in st_gdf.iterrows():
                col = tier_colors.get(str(row["exposure_tier"]), NAVY)
                folium.CircleMarker(
                    location=[float(row.geometry.y), float(row.geometry.x)],
                    radius=float(np.clip(6 + row["capacity_mgd"] * 0.2, 6, 15)),
                    color="#1f2937",
                    weight=1.2,
                    fill=True,
                    fill_color=col,
                    fill_opacity=0.88,
                    tooltip=f"{row['station_id']}: {row['name']} ({row['exposure_tier']})",
                    popup=(
                        f"<b>{row['name']}</b><br>Tier: {row['exposure_tier']}<br>"
                        f"HAND: {row['hand_m']} m | Depth: {row['flood_depth_m']} m<br>"
                        f"TWI: {row['twi_proxy']} | Score: {row['exposure_score']}"
                    ),
                ).add_to(m)
            st.components.v1.html(m._repr_html_(), height=400)

        with c2:
            fig_sc = px.scatter(
                st_gdf.drop(columns=["geometry"]),
                x="hand_m",
                y="twi_proxy",
                size="capacity_mgd",
                color="exposure_tier",
                hover_name="name",
                color_discrete_map=tier_colors,
                title="Station HAND vs. TWI Exposure Space",
            )
            fig_sc.add_vline(x=hand_cutoff_m, line_dash="dash", line_color=NAVY, annotation_text="HAND cutoff")
            fig_sc.update_layout(height=400, xaxis_title="HAND (m)", yaxis_title="TWI Proxy")
            st.plotly_chart(fig_sc, width="stretch")

        st_tab = st_gdf.drop(columns=["geometry"])
        st.dataframe(st_tab, hide_index=True, width="stretch")
        dl1, dl2 = st.columns(2)
        with dl1:
            render_df_download(st_tab, "rrwwa_lift_station_exposure.csv", key="ch05_r3_csv")
        with dl2:
            render_geojson_download(st_gdf.to_json(), "rrwwa_lift_station_exposure.geojson", key="ch05_r3_gj")

        render_code_alignment(
            "geowater.ch05_flood",
            """from geowater.ch05_flood import score_lift_station_exposure

stations_scored, kpis = score_lift_station_exposure(hand_cutoff_m=4.5)
print(kpis)""",
            key="ch05_r3",
        )


def render_ch06() -> None:
    """Chapter 6: Foundation Models & Segmentation for Water Features."""
    render_chapter_banner(
        chapter_num=6,
        part="Part II: Terrain, Hydrology & Flood Intelligence",
        title="Foundation Models & Segmentation for Water Features",
        subtitle="Prompted aerial water extraction, GIS topology cleaning, and pixel + boundary QA/QC auditing.",
        story=(
            "Stormwater engineers need clean, valid detention-pond polygons—not noisy raster blobs "
            "or building shadows. Marcus Chen configures prompted segmentation (with optional samgeo LangSAM), "
            "cleans polygon slivers, and verifies zero missed ponds before importing into SWMM."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 6.1: Prompted Segmentation",
            "Recipe 6.2: Polygon Topology Cleaning",
            "Recipe 6.3: Mask QA/QC & Audit",
        ]
    )

    scene = _cached_aerial_scene(seed=42)

    with tab1:
        st.subheader("Prompt-Conditioned Water-Feature Extraction")
        render_formula_box(
            "McFeeters Normalized Difference Water Index (NDWI)",
            r"\text{NDWI} = \frac{\rho_{\text{Green}} - \rho_{\text{NIR}}}{\rho_{\text{Green}} + \rho_{\text{NIR}} + \epsilon}",
            "Combining positive NDWI with blue/red contrast rejects dark asphalt lots and building shadows that fool RGB-only detectors.",
        )

        c1, c2, c3 = st.columns(3)
        prompt = c1.selectbox(
            "Text Prompt",
            options=["detention pond", "open channel", "reservoir", "all water features"],
            index=0,
            key="ch06_prompt",
        )
        box_threshold = c2.slider("Box / Confidence Threshold", 0.10, 0.85, 0.35, 0.05, key="ch06_box_thresh")
        min_area_px = c3.slider("Min Component Area (px)", 10, 200, 25, 5, key="ch06_min_px")

        seg = prompted_water_segmentation(
            prompt=prompt,
            scene=scene,
            box_threshold=box_threshold,
            min_area_px=int(min_area_px),
        )
        water_px = int(seg["mask"].sum())
        water_area_m2 = water_px * (scene["pixel_size_m"] ** 2)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Execution Mode", seg["mode"])
        k2.metric("Objects Detected", str(seg["object_count"]))
        k3.metric("Predicted Water Pixels", f"{water_px:,}")
        k4.metric("Surface Area", f"{water_area_m2:,.1f} m²")

        v1, v2, v3 = st.columns(3)
        with v1:
            fig_rgb = px.imshow(scene["rgb"], title="Synthetic Aerial RGB Composite")
            fig_rgb.update_layout(height=320)
            st.plotly_chart(fig_rgb, width="stretch")
        with v2:
            fig_ndwi = px.imshow(
                scene["ndwi"], zmin=-0.6, zmax=0.6, color_continuous_scale="RdBu", title="McFeeters NDWI"
            )
            fig_ndwi.update_layout(height=320)
            st.plotly_chart(fig_ndwi, width="stretch")
        with v3:
            fig_msk = px.imshow(
                seg["confidence"],
                zmin=0,
                zmax=1,
                color_continuous_scale="Blues",
                title=f"Confidence & Mask ('{prompt}')",
            )
            fig_msk.update_layout(height=320)
            st.plotly_chart(fig_msk, width="stretch")

        render_code_alignment(
            "geowater.ch06_segmentation",
            """from geowater.ch06_segmentation import make_synthetic_aerial_water_scene, prompted_water_segmentation

scene = make_synthetic_aerial_water_scene(nx=128, ny=128, seed=42)
seg = prompted_water_segmentation(prompt="detention pond", scene=scene, box_threshold=0.35)
print(seg["mode"], seg["object_count"])""",
            key="ch06_r1",
        )

    with tab2:
        st.subheader("GIS Vectorization & Topology Cleaning")
        render_formula_box(
            "Isoperimetric Compactness Ratio",
            r"C = \frac{4\pi A}{P^2} \in (0, 1]",
            "Compactness distinguishes detention ponds (higher C) from sinuous open channels (lower C) after Douglas-Peucker simplification.",
        )

        p1, p2 = st.columns(2)
        min_area_m2 = p1.slider("Min Polygon Area (m²)", 10.0, 250.0, 50.0, 5.0, key="ch06_min_area_m2")
        simplify_tol_m = p2.slider("Simplify Tolerance (m)", 0.0, 4.0, 1.0, 0.25, key="ch06_simplify")

        cleaned_gdf, qa_stats = clean_water_polygons(
            mask=seg["mask"],
            pixel_size_m=scene["pixel_size_m"],
            min_area_m2=min_area_m2,
            simplify_tol_m=simplify_tol_m,
            crs=scene["crs"],
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Polygons (Raw → Clean)", f"{qa_stats['raw_polygon_count']} → {qa_stats['cleaned_polygon_count']}")
        k2.metric("Slivers / Holes Fixed", f"{qa_stats['removed_slivers']} / {qa_stats['holes_filled']}")
        k3.metric("Vertex Reduction", f"{qa_stats['vertex_reduction_pct']}%")
        k4.metric("All Valid Geometries", "Yes" if qa_stats["all_valid"] else "No")

        if not cleaned_gdf.empty:
            fig_poly = go.Figure()
            for _, row in cleaned_gdf.iterrows():
                geom = row.geometry
                polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
                for poly in polys:
                    xs, ys = poly.exterior.xy
                    fig_poly.add_trace(
                        go.Scatter(
                            x=list(xs),
                            y=list(ys),
                            fill="toself",
                            fillcolor="rgba(29, 138, 153, 0.35)",
                            line=dict(color=NAVY, width=2),
                            name=f"Feature {row['feature_id']} ({row['area_m2']:.0f} m²)",
                        )
                    )
            fig_poly.update_layout(
                title="Cleaned Water Polygons (EPSG:5070)",
                xaxis_title="Easting (m)",
                yaxis_title="Northing (m)",
                yaxis_scaleanchor="x",
                height=380,
            )
            st.plotly_chart(fig_poly, width="stretch")

            clean_tab = cleaned_gdf.drop(columns=["geometry"])
            st.dataframe(clean_tab, hide_index=True, width="stretch")
            dl1, dl2 = st.columns(2)
            with dl1:
                render_df_download(clean_tab, "rrwwa_cleaned_water_polygons.csv", key="ch06_r2_csv")
            with dl2:
                render_geojson_download(
                    cleaned_gdf.to_crs("EPSG:4326").to_json(),
                    "rrwwa_cleaned_water_polygons.geojson",
                    key="ch06_r2_gj",
                )
        else:
            st.warning("No polygons survived the area threshold. Lower `min_area_m2` or `box_threshold`.")

        render_code_alignment(
            "geowater.ch06_segmentation",
            """from geowater.ch06_segmentation import clean_water_polygons

cleaned_gdf, qa_stats = clean_water_polygons(
    seg["mask"], pixel_size_m=0.5, min_area_m2=50.0, simplify_tol_m=1.0, crs="EPSG:5070"
)
print(qa_stats)""",
            key="ch06_r2",
        )

    with tab3:
        st.subheader("Hydraulic-Model QA/QC Audit & IoU/Dice Validation")
        render_formula_box(
            "Overlap & Boundary Accuracy Metrics",
            r"\text{IoU} = \frac{TP}{TP + FP + FN}, \qquad \text{Dice / F1} = \frac{2TP}{2TP + FP + FN}",
            "Pixel accuracy alone can hide a missed small detention pond; object-level recall flags any pond below the audit threshold.",
        )

        a1, a2, a3 = st.columns(3)
        gt_choice = a1.selectbox(
            "Ground-Truth Reference",
            options=["Auto-Match Prompt", "Detention Ponds Only", "Open Channel Only", "All Water Features"],
            index=0,
            key="ch06_gt_ref",
        )
        pond_recall_thresh = a2.slider("Object Recall Audit Threshold", 0.10, 0.95, 0.50, 0.05, key="ch06_rec_thresh")
        boundary_tol_px = a3.slider("Boundary-F1 Tolerance (px)", 0, 4, 1, 1, key="ch06_btol")

        if gt_choice == "Auto-Match Prompt":
            if "pond" in prompt:
                gt_mask = scene["gt_ponds_mask"]
                f_ids = np.where(scene["gt_ponds_mask"], scene["feature_ids"], 0)
            elif "channel" in prompt:
                gt_mask = scene["gt_channel_mask"]
                f_ids = np.where(scene["gt_channel_mask"], scene["feature_ids"], 0)
            else:
                gt_mask = scene["gt_mask"]
                f_ids = scene["feature_ids"]
        elif gt_choice == "Detention Ponds Only":
            gt_mask = scene["gt_ponds_mask"]
            f_ids = np.where(scene["gt_ponds_mask"], scene["feature_ids"], 0)
        elif gt_choice == "Open Channel Only":
            gt_mask = scene["gt_channel_mask"]
            f_ids = np.where(scene["gt_channel_mask"], scene["feature_ids"], 0)
        else:
            gt_mask = scene["gt_mask"]
            f_ids = scene["feature_ids"]

        ev = evaluate_segmentation_masks(
            pred_mask=seg["mask"],
            gt_mask=gt_mask,
            feature_ids=f_ids,
            pond_recall_threshold=pond_recall_thresh,
            boundary_tol_px=boundary_tol_px,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Precision", f"{ev['precision']:.3f}")
        m2.metric("Recall", f"{ev['recall']:.3f}")
        m3.metric("Dice / F1", f"{ev['f1_dice']:.3f}")
        m4.metric("IoU (Jaccard)", f"{ev['iou_jaccard']:.3f}")
        m5.metric("Boundary-F1", f"{ev['boundary_f1']:.3f}")

        if ev["missed_pond_audit_flag"]:
            st.warning(f"AUDIT FLAG: Missed or under-segmented feature IDs: {ev['missed_feature_ids']}")
        else:
            st.success("QA/QC PASS: All reference water features meet the object recall threshold.")

        metrics_bar = pd.DataFrame(
            [
                {"metric": "Precision", "score": ev["precision"]},
                {"metric": "Recall", "score": ev["recall"]},
                {"metric": "Dice / F1", "score": ev["f1_dice"]},
                {"metric": "IoU", "score": ev["iou_jaccard"]},
                {"metric": "Boundary-F1", "score": ev["boundary_f1"]},
            ]
        )
        c1, c2 = st.columns(2)
        with c1:
            fig_m = px.bar(
                metrics_bar, x="metric", y="score", color="metric", text="score", title="Segmentation Accuracy Summary"
            )
            fig_m.update_layout(height=320, yaxis_range=[0, 1.1], showlegend=False, xaxis_title="", yaxis_title="Score")
            st.plotly_chart(fig_m, width="stretch")
        with c2:
            obj_df = pd.DataFrame(
                [{"feature_id": f"ID-{fid}", "recall": rec} for fid, rec in ev["per_object_recall"].items()]
            )
            fig_obj = px.bar(obj_df, x="feature_id", y="recall", title="Per-Object Recall Audit")
            fig_obj.add_hline(y=pond_recall_thresh, line_dash="dash", line_color=CRIMSON, annotation_text="Audit min")
            fig_obj.update_layout(height=320, yaxis_range=[0, 1.1], xaxis_title="Feature", yaxis_title="Recall")
            st.plotly_chart(fig_obj, width="stretch")

        cm_df = pd.DataFrame(
            [{"TP": ev["tp"], "FP": ev["fp"], "FN": ev["fn"], "TN": ev["tn"], "audit_flag": ev["missed_pond_audit_flag"]}]
        )
        st.dataframe(cm_df, hide_index=True, width="stretch")
        render_df_download(metrics_bar, "rrwwa_segmentation_qa_metrics.csv", key="ch06_r3_csv")

        render_code_alignment(
            "geowater.ch06_segmentation",
            """from geowater.ch06_segmentation import evaluate_segmentation_masks

metrics = evaluate_segmentation_masks(
    pred_mask=seg["mask"],
    gt_mask=scene["gt_ponds_mask"],
    feature_ids=scene["feature_ids"],
    pond_recall_threshold=0.50,
    boundary_tol_px=1,
)
print(metrics)""",
            key="ch06_r3",
        )
