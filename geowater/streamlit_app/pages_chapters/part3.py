"""Part III Streamlit chapter runners: Chapters 7, 8, and 9."""

from __future__ import annotations

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from geowater.ch07_impervious_ii import (
    compute_sewershed_isa_change,
    decompose_rdii_hydrograph,
    make_dynamic_world_trajectory,
    reconcile_building_imperviousness,
)
from geowater.ch08_subsurface import (
    compute_bre_and_optimize_corridors,
    enrich_pipe_covariates,
    train_pipe_break_model,
)
from geowater.ch09_siting import (
    compute_ahp_weights,
    model_outfall_plume_decay,
    screen_biosolids_sites_part503,
    site_pump_station_mcda,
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
def _cached_pipe_model(split_year: int) -> dict:
    return train_pipe_break_model(split_year=split_year)


def render_ch07() -> None:
    """Chapter 7: Imperviousness, Land-Use Change & Inflow/Infiltration (I&I)."""
    render_chapter_banner(
        chapter_num=7,
        part="Part III: Stormwater, Collection Systems & Wastewater Engineering",
        title="Imperviousness, Land-Use Change & Inflow/Infiltration (I&I)",
        subtitle="Multi-year Dynamic World ISA expansion, DuckDB parcel fee reconciliation, and RDII hydrograph decomposition.",
        story=(
            "Wet-weather sanitary sewer overflows keep surging in RRWWA's northern suburban sewersheds. "
            "Elena Vasquez links 7-year satellite impervious expansion to peaking factors, uncovers "
            "unpermitted commercial paving in DuckDB, and decomposes storm RDII into Inflow vs. Infiltration."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 7.1: ISA Change & OLS",
            "Recipe 7.2: Parcel ERU Reconciliation",
            "Recipe 7.3: RDII Hydrograph Decomposition",
        ]
    )

    with tab1:
        st.subheader("Multi-Year Impervious Surface Expansion by Sewershed")
        render_formula_box(
            "Sewershed Peaking-Factor Regression Model",
            r"\widehat{\text{PF}} = \beta_0 + \beta_1 \,\Delta\text{ISA}_{2018\to 2025} + \beta_2 \,\text{Age}_{\text{pipe}}",
            "Separating land-use growth (ΔISA) from aging pipe stock pinpoints whether wet-weather peaks stem from inflow or structural infiltration.",
        )

        change_thresh_pct = st.slider(
            "High-Growth ISA Flag Threshold (pp)",
            min_value=2.0,
            max_value=20.0,
            value=10.0,
            step=0.5,
            key="ch07_isa_thresh",
        )
        traj_df = make_dynamic_world_trajectory()
        ranked_df, summary = compute_sewershed_isa_change(change_thresh_pct=change_thresh_pct)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("High-Growth Basins", f"{summary['high_growth_count']} / {summary['n_sewersheds']}")
        k2.metric("Mean ΔISA", f"+{summary['mean_isa_delta_pct']} pp", f"Max +{summary['max_isa_delta_pct']} pp")
        k3.metric("OLS R² / Adj. R²", f"{summary['r2']:.3f} / {summary['adj_r2']:.3f}")
        k4.metric("OLS RMSE", f"{summary['rmse']:.3f}")

        c1, c2 = st.columns(2)
        with c1:
            fig_traj = px.line(
                traj_df,
                x="year",
                y="isa_est_pct",
                color="sewershed_id",
                markers=True,
                title="Annual Dynamic World ISA Trajectory (2018–2025)",
            )
            fig_traj.update_layout(height=360, xaxis_title="Year", yaxis_title="Impervious Surface (%)")
            st.plotly_chart(fig_traj, width="stretch")

        with c2:
            fig_ols = go.Figure()
            fig_ols.add_trace(
                go.Scatter(
                    x=ranked_df["isa_delta_pct"],
                    y=ranked_df["peaking_factor"],
                    mode="markers+text",
                    text=ranked_df["sewershed_id"],
                    textposition="top center",
                    name="Observed PF",
                    marker=dict(size=12, color=NAVY),
                )
            )
            fig_ols.add_trace(
                go.Scatter(
                    x=ranked_df["isa_delta_pct"],
                    y=ranked_df["pred_peaking_factor"],
                    mode="markers",
                    name="OLS Predicted PF",
                    marker=dict(size=9, color=CRIMSON, symbol="diamond"),
                )
            )
            fig_ols.update_layout(
                title=f"ΔISA vs. Wet-Weather Peaking Factor (r = {summary['pearson_r_isa']:.2f})",
                xaxis_title="ISA Change 2018–2025 (pp)",
                yaxis_title="Peaking Factor",
                height=360,
            )
            st.plotly_chart(fig_ols, width="stretch")

        st.dataframe(ranked_df, hide_index=True, width="stretch")
        render_df_download(ranked_df, "rrwwa_sewershed_isa_change.csv", key="ch07_r1_csv")

        render_code_alignment(
            "geowater.ch07_impervious_ii",
            """from geowater.ch07_impervious_ii import compute_sewershed_isa_change, make_dynamic_world_trajectory

traj = make_dynamic_world_trajectory()
ranked, summary = compute_sewershed_isa_change(change_thresh_pct=10.0)
print(summary)""",
            key="ch07_r1",
        )

    with tab2:
        st.subheader("DuckDB Tax-Assessor vs. Satellite Imperviousness Reconciliation")
        render_formula_box(
            "Unbilled Equivalent Residential Units (ERU)",
            r"\Delta \text{ERU} = \frac{\max\!\left(0,\; A_{\text{sat}} - A_{\text{tax}}\right)}{250\,\text{m}^2}, \qquad \text{Recovery} = \Delta \text{ERU} \times \$114/\text{yr}",
            "Parcels with ≥ 75 m² and ≥ 12% growth over tax-assessor records are flagged as unpermitted expansions.",
        )

        reconciled_df, rec_summary = reconcile_building_imperviousness()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Parcels Audited", str(rec_summary["n_parcels"]))
        k2.metric("Unpermitted Flagged", f"{rec_summary['flagged_unpermitted_count']}", f"{rec_summary['flagged_pct']}%")
        k3.metric("Unbilled Expansion", f"{rec_summary['total_unbilled_expansion_m2']:,.0f} m²")
        k4.metric("Est. Annual Fee Recovery", f"${rec_summary['flagged_fee_recovery_usd']:,.0f}/yr")

        by_lu_df = pd.DataFrame(rec_summary["by_land_use"])
        fig_lu = px.bar(
            by_lu_df,
            x="land_use",
            y="fee_recovery_usd",
            color="land_use",
            text="flagged_parcels",
            color_discrete_map={"Commercial": NAVY, "Industrial": TEAL, "Residential": AMBER},
            title="Recoverable Annual Stormwater Fee by Land Use (labels = flagged parcels)",
        )
        fig_lu.update_layout(height=340, showlegend=False, xaxis_title="", yaxis_title="USD / yr")
        st.plotly_chart(fig_lu, width="stretch")

        only_flagged = st.checkbox("Show Flagged Unpermitted Expansions Only", value=False, key="ch07_only_flagged")
        view_df = reconciled_df[reconciled_df["unpermitted_expansion"]] if only_flagged else reconciled_df
        st.dataframe(view_df, hide_index=True, width="stretch")
        render_df_download(view_df, "rrwwa_parcel_eru_reconciliation.csv", key="ch07_r2_csv")

        render_code_alignment(
            "geowater.ch07_impervious_ii",
            """from geowater.ch07_impervious_ii import reconcile_building_imperviousness

reconciled_df, summary = reconcile_building_imperviousness(seed=42)
print(summary["flagged_fee_recovery_usd"])""",
            key="ch07_r2",
        )

    with tab3:
        st.subheader("48-Hour Wet-Weather RDII Hydrograph Decomposition")
        render_formula_box(
            "RDII Mass-Balance R-Value",
            r"Q_{\text{total}}(t) = Q_{\text{DWF}}(t) + Q_{\text{inflow}}(t) + Q_{\text{infil}}(t), \qquad R = 100 \times \frac{V_{\text{inflow}} + V_{\text{infil}}}{V_{\text{rain}}}",
            "Direct inflow responds rapidly to imperviousness (short τ), whereas groundwater infiltration exhibits a delayed tail governed by pipe age.",
        )

        c1, c2 = st.columns(2)
        isa_pct = c1.slider("Sewershed ISA (%)", 10.0, 90.0, 42.0, 2.0, key="ch07_rdii_isa")
        pipe_age_yr = c2.slider("Mean Pipe Age (years)", 10.0, 100.0, 45.0, 5.0, key="ch07_rdii_age")

        rdii = decompose_rdii_hydrograph(isa_pct=isa_pct, pipe_age_yr=pipe_age_yr)
        hdf = rdii["hydrograph_df"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Peaking Factor", f"{rdii['peaking_factor']:.2f}", f"Peak {rdii['q_peak_mgd']:.2f} MGD")
        m2.metric("R-Value", f"{rdii['r_value_pct']:.2f}%")
        m3.metric("Total RDII Volume", f"{rdii['total_rdii_mg']:.2f} MG", f"Rain {rdii['total_rain_mm']} mm")
        m4.metric("Inflow / Infiltration", f"{rdii['inflow_volume_mg']:.2f} / {rdii['infiltration_volume_mg']:.2f} MG")

        if rdii["sses_priority"].startswith("High"):
            st.warning(f"SSES Priority: {rdii['sses_priority']}")
        elif rdii["sses_priority"].startswith("Moderate"):
            st.info(f"SSES Priority: {rdii['sses_priority']}")
        else:
            st.success(f"SSES Priority: {rdii['sses_priority']}")

        fig_h = make_subplots(specs=[[{"secondary_y": True}]])
        fig_h.add_trace(
            go.Scatter(x=hdf["hour"], y=hdf["dwf_mgd"], name="DWF (MGD)", stackgroup="one", line=dict(color=NAVY)),
            secondary_y=False,
        )
        fig_h.add_trace(
            go.Scatter(x=hdf["hour"], y=hdf["infiltration_mgd"], name="Infiltration (MGD)", stackgroup="one", line=dict(color=TEAL)),
            secondary_y=False,
        )
        fig_h.add_trace(
            go.Scatter(x=hdf["hour"], y=hdf["inflow_mgd"], name="Direct Inflow (MGD)", stackgroup="one", line=dict(color=AMBER)),
            secondary_y=False,
        )
        fig_h.add_trace(
            go.Bar(x=hdf["hour"], y=hdf["rain_mm_hr"], name="Rainfall (mm/hr)", marker_color="rgba(59,130,246,0.35)"),
            secondary_y=True,
        )
        fig_h.update_layout(
            title="48-Hour Sanitary Sewer RDII Decomposition & Rainfall Hyetograph",
            xaxis_title="Hour",
            height=420,
        )
        fig_h.update_yaxes(title_text="Flow (MGD)", secondary_y=False)
        fig_h.update_yaxes(title_text="Rainfall (mm/hr)", autorange="reversed", range=[0, 35], secondary_y=True)
        st.plotly_chart(fig_h, width="stretch")

        render_df_download(hdf, "rrwwa_rdii_hydrograph.csv", key="ch07_r3_csv")

        render_code_alignment(
            "geowater.ch07_impervious_ii",
            """from geowater.ch07_impervious_ii import decompose_rdii_hydrograph

rdii = decompose_rdii_hydrograph(isa_pct=42.0, pipe_age_yr=45.0)
print(rdii["peaking_factor"], rdii["r_value_pct"], rdii["sses_priority"])""",
            key="ch07_r3",
        )


def render_ch08() -> None:
    """Chapter 8: Subsurface Asset Intelligence & Condition Assessment."""
    render_chapter_banner(
        chapter_num=8,
        part="Part III: Stormwater, Collection Systems & Wastewater Engineering",
        title="Subsurface Asset Intelligence & Condition Assessment",
        subtitle="Walk-forward pipe-break risk modeling, spatial covariates in DuckDB, and dig-once corridor CIP optimization.",
        story=(
            "David Okafor manages a constrained annual capital rehabilitation budget. Using walk-forward "
            "validation and SHAP/permutation attributions, RRWWA prioritizes Cast Iron corridors delivering "
            "the highest Business Risk Exposure (BRE) reduction per dollar spent."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 8.1: Pipe-Break Risk Model",
            "Recipe 8.2: Spatial Covariates",
            "Recipe 8.3: Corridor CIP Optimization",
        ]
    )

    with tab1:
        st.subheader("Walk-Forward Pipe-Break Risk Model & Explainability")
        render_formula_box(
            "Business Risk Exposure (BRE)",
            r"\text{BRE}_i = \underbrace{P(\text{break}_i \mid \mathbf{x}_i)}_{\text{LoF}} \times \underbrace{\text{CoF}_i}_{\in [1, 5]}",
            "Training strictly on years ≤ split_year prevents future data leakage when forecasting upcoming main-break risk.",
        )

        split_year = st.selectbox("Walk-Forward Train Cutoff Year", options=[2019, 2020, 2021, 2022, 2023], index=3, key="ch08_split_yr")
        model_res = _cached_pipe_model(int(split_year))
        mm = model_res["metrics"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PR-AUC", f"{mm['pr_auc']:.3f}", model_res["model_backend"])
        k2.metric("ROC-AUC", f"{mm['roc_auc']:.3f}", f"Train {model_res['train_size']} / Test {model_res['test_size']}")
        k3.metric("Brier Score", f"{mm['brier_score']:.3f}")
        k4.metric("Top-10% Break Capture", f"{mm['top_10_capture_rate'] * 100:.1f}%")

        c1, c2 = st.columns(2)
        with c1:
            fi_df = model_res["feature_importances_df"].sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                title=f"Global Feature Importances ({model_res['explain_method']})",
                color_discrete_sequence=[NAVY],
            )
            fig_fi.update_layout(height=380, xaxis_title="Importance", yaxis_title="")
            st.plotly_chart(fig_fi, width="stretch")

        with c2:
            hp = model_res["highest_risk_pipe"]
            loc_df = model_res["local_attribution_df"].head(10).sort_values("contribution", ascending=True)
            fig_loc = px.bar(
                loc_df,
                x="contribution",
                y="feature",
                orientation="h",
                color=np.where(loc_df["contribution"] >= 0, "Increases Risk", "Lowers Risk"),
                color_discrete_map={"Increases Risk": CRIMSON, "Lowers Risk": TEAL},
                title=f"Local Attribution: {hp['pipe_id']} ({hp['material']}, LoF={hp['lof_prob']:.2f})",
            )
            fig_loc.update_layout(height=380, xaxis_title="Probability Contribution", yaxis_title="", legend_title="")
            st.plotly_chart(fig_loc, width="stretch")

        scored_tab = model_res["scored_df"].drop(columns=["geometry"], errors="ignore")
        render_df_download(scored_tab, "rrwwa_pipe_break_predictions.csv", key="ch08_r1_csv")

        render_code_alignment(
            "geowater.ch08_subsurface",
            """from geowater.ch08_subsurface import train_pipe_break_model

res = train_pipe_break_model(split_year=2022, seed=42)
print(res["model_backend"], res["metrics"])
print(res["highest_risk_pipe"])""",
            key="ch08_r1",
        )

    with tab2:
        st.subheader("Spatial Covariate Enrichment & Material Breakdown")
        render_formula_box(
            "Consequence of Failure (CoF) Index",
            r"\text{CoF} = \text{clip}\!\left(1.0 + 1.8\,\tilde{D} + 1.15\,I_{\text{crit}} + 0.70\,\tilde{T} + w_{\text{asset}},\; 1,\; 5\right)",
            "Combines pipe diameter, proximity to critical facilities, traffic load (AADT), and asset type in EPSG:5070.",
        )

        enriched_gdf, cov_summary = enrich_pipe_covariates()
        mat_df = cov_summary["material_summary_df"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Pipes", str(cov_summary["n_pipes"]))
        k2.metric("Network Length", f"{cov_summary['total_length_km']} km")
        k3.metric("Overall Break Rate", f"{cov_summary['overall_break_rate_pct']}%")
        k4.metric("Full Rehab Cost", f"${cov_summary['total_rehab_cost_usd'] / 1e6:.1f}M")

        st.dataframe(mat_df, hide_index=True, width="stretch")

        fig_sc = px.scatter(
            enriched_gdf.drop(columns=["geometry"]),
            x="age_years",
            y="soil_corrosivity",
            color="material",
            size="diameter_mm",
            hover_data=["pipe_id", "prior_breaks", "cof_score", "failed"],
            title="Pipe Age vs. Soil Corrosivity (Sized by Diameter)",
        )
        fig_sc.update_layout(height=390, xaxis_title="Pipe Age (years)", yaxis_title="Soil Corrosivity Index")
        st.plotly_chart(fig_sc, width="stretch")
        render_df_download(mat_df, "rrwwa_pipe_material_summary.csv", key="ch08_r2_csv")

        render_code_alignment(
            "geowater.ch08_subsurface",
            """from geowater.ch08_subsurface import enrich_pipe_covariates

enriched_gdf, summary = enrich_pipe_covariates()
print(summary["material_summary_df"])""",
            key="ch08_r2",
        )

    with tab3:
        st.subheader("Budget-Constrained Dig-Once Corridor Optimization")
        c1, c2 = st.columns(2)
        annual_budget_musd = c1.slider(
            "Annual CIP Budget ($M)",
            min_value=0.5,
            max_value=6.0,
            value=2.5,
            step=0.25,
            key="ch08_budget",
        )
        rehab_scope_pct = c2.slider(
            "Targeted Dig-Once Scope (% of Corridor Length)",
            min_value=2,
            max_value=15,
            value=6,
            step=1,
            key="ch08_scope",
        )

        corridors_df, curve_df, opt_summary = compute_bre_and_optimize_corridors(
            model_res["scored_df"],
            annual_budget_usd=annual_budget_musd * 1_000_000.0,
            rehab_scope_fraction=rehab_scope_pct / 100.0,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Selected Corridors", f"{opt_summary['selected_corridors']} / {opt_summary['total_corridors']}")
        k2.metric("Budget Spent", f"${opt_summary['budget_spent_usd'] / 1e6:.2f}M", f"Rem ${opt_summary['budget_remaining_usd'] / 1e6:.2f}M")
        k3.metric("BRE Reduced", f"{opt_summary['bre_reduced']:.1f}")
        k4.metric("System Risk Reduced", f"{opt_summary['pct_system_bre_reduced']:.1f}%")

        fig_pf = go.Figure()
        fig_pf.add_trace(
            go.Scatter(
                x=curve_df["budget_musd"],
                y=curve_df["pct_system_bre_reduced"],
                mode="lines+markers",
                name="BRE Reduction (%)",
                line=dict(color=TEAL, width=3),
                marker=dict(size=8),
            )
        )
        fig_pf.add_vline(x=annual_budget_musd, line_dash="dash", line_color=CRIMSON, annotation_text=f"${annual_budget_musd:.2f}M")
        fig_pf.update_layout(
            title="Pareto Frontier: Annual Capital Budget vs. System BRE Reduction",
            xaxis_title="Annual Budget ($M)",
            yaxis_title="System BRE Reduced (%)",
            height=360,
        )
        st.plotly_chart(fig_pf, width="stretch")

        st.dataframe(corridors_df, hide_index=True, width="stretch")
        render_df_download(corridors_df, "rrwwa_optimized_corridors.csv", key="ch08_r3_csv")

        render_code_alignment(
            "geowater.ch08_subsurface",
            """from geowater.ch08_subsurface import compute_bre_and_optimize_corridors, train_pipe_break_model

model_res = train_pipe_break_model(split_year=2022)
corridors_df, curve_df, summary = compute_bre_and_optimize_corridors(
    model_res["scored_df"], annual_budget_usd=2_500_000.0, rehab_scope_fraction=0.06
)
print(summary)""",
            key="ch08_r3",
        )


def render_ch09() -> None:
    """Chapter 9: Wastewater Treatment Plants, Outfalls & Biosolids Siting."""
    render_chapter_banner(
        chapter_num=9,
        part="Part III: Stormwater, Collection Systems & Wastewater Engineering",
        title="Wastewater Treatment Plants, Outfalls & Biosolids Siting",
        subtitle="AHP/MCDA pump-station siting with sensitivity tornadoes, outfall plume decay, and EPA Part 503 haul routing.",
        story=(
            "As RRWWA expands its Southbend interceptor, the utility must site a new regional pump station, "
            "verify receiving-river thermal/turbidity mixing-zone compliance, and screen agricultural "
            "biosolids application parcels under EPA Part 503 rules."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 9.1: MCDA/AHP Pump Station Siting",
            "Recipe 9.2: Outfall Plume Decay",
            "Recipe 9.3: Part 503 Biosolids Routing",
        ]
    )

    with tab1:
        st.subheader("Two-Stage Exclusion + AHP/MCDA Pump Station Siting")
        render_formula_box(
            "Saaty AHP Consistency Ratio (CR)",
            r"\text{CI} = \frac{\lambda_{\max} - n}{n - 1}, \qquad \text{CR} = \frac{\text{CI}}{\text{RI}_n} < 0.10",
            "Pairwise stakeholder judgments are mathematically acceptable only when CR < 0.10 (for n = 5 criteria, RI = 1.12).",
        )

        s1, s2, s3 = st.columns(3)
        odor_buffer_m = s1.slider("Residential Odor Buffer (m)", 100.0, 500.0, 250.0, 25.0, key="ch09_odor")
        wetland_buffer_m = s2.slider("Wetland/Floodway Buffer (m)", 20.0, 150.0, 50.0, 10.0, key="ch09_wetland")
        hyd_vs_cost = s3.slider("Hydraulics vs. Cost Preference (1–7)", 1.0, 7.0, 2.0, 0.5, key="ch09_ahp_pref")

        pairwise = np.array(
            [
                [1.0, 1.5, hyd_vs_cost, 2.5, 3.0],
                [1.0 / 1.5, 1.0, 1.3, 1.8, 2.5],
                [1.0 / hyd_vs_cost, 1.0 / 1.3, 1.0, 1.3, 1.8],
                [1.0 / 2.5, 1.0 / 1.8, 1.0 / 1.3, 1.0, 1.4],
                [1.0 / 3.0, 1.0 / 2.5, 1.0 / 1.8, 1.0 / 1.4, 1.0],
            ],
            dtype=float,
        )
        ahp = compute_ahp_weights(pairwise)
        cand_gdf, sens_df, sit_summary = site_pump_station_mcda(
            weights=ahp["weights"],
            odor_buffer_m=odor_buffer_m,
            wetland_buffer_m=wetland_buffer_m,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("AHP CR", f"{ahp['cr']:.4f}", "Consistent" if ahp["is_consistent"] else "Revise Matrix")
        k2.metric("Eligible Sites", f"{sit_summary['eligible_count']} / {sit_summary['n_candidates']}")
        k3.metric("Top Site", str(sit_summary["best_site_id"] or "None"))
        k4.metric("Top Suitability", f"{sit_summary['best_site_score']:.3f}" if sit_summary["best_site_score"] is not None else "—")

        c1, c2 = st.columns([1.15, 1.0])
        with c1:
            m = folium.Map(location=list(RRWWA_CENTER), zoom_start=12, tiles="OpenStreetMap", control_scale=True)
            for _, row in cand_gdf.iterrows():
                if row["excluded"]:
                    color = CRIMSON
                elif row["site_id"] == sit_summary["best_site_id"]:
                    color = FOREST
                else:
                    color = TEAL
                folium.CircleMarker(
                    location=[float(row["lat"]), float(row["lon"])],
                    radius=9 if row["site_id"] == sit_summary["best_site_id"] else 7,
                    color="#1f2937",
                    weight=1.2,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.9,
                    tooltip=f"{row['site_id']} ({row['exclusion_reason']}) | Score {row['suitability_score']:.3f}",
                    popup=(
                        f"<b>{row['site_id']}</b><br>Status: {row['exclusion_reason']}<br>"
                        f"Score: {row['suitability_score']:.3f}<br>"
                        f"Land Cost: ${row['land_cost_usd']:,.0f}"
                    ),
                ).add_to(m)
            st.components.v1.html(m._repr_html_(), height=390)

        with c2:
            if not sens_df.empty:
                fig_tor = px.bar(
                    sens_df,
                    x="score_delta",
                    y="criterion",
                    color="perturbation",
                    orientation="h",
                    barmode="overlay",
                    color_discrete_map={"-20%": AMBER, "+20%": TEAL},
                    title="±20% Weight Sensitivity Tornado (Top Site)",
                )
                fig_tor.update_layout(height=390, xaxis_title="Score Delta", yaxis_title="")
                st.plotly_chart(fig_tor, width="stretch")
            else:
                st.warning("No eligible sites survive the current exclusion buffers.")

        cand_tab = cand_gdf.drop(columns=["geometry"])
        st.dataframe(cand_tab, hide_index=True, width="stretch")
        dl1, dl2 = st.columns(2)
        with dl1:
            render_df_download(cand_tab, "rrwwa_pump_station_siting.csv", key="ch09_r1_csv")
        with dl2:
            render_geojson_download(cand_gdf.to_crs("EPSG:4326").to_json(), "rrwwa_pump_station_siting.geojson", key="ch09_r1_gj")

        render_code_alignment(
            "geowater.ch09_siting",
            """from geowater.ch09_siting import compute_ahp_weights, site_pump_station_mcda

ahp = compute_ahp_weights(pairwise_matrix)
candidates_gdf, sensitivity_df, summary = site_pump_station_mcda(
    weights=ahp["weights"], odor_buffer_m=250.0, wetland_buffer_m=50.0
)
print(ahp["cr"], summary["best_site_id"])""",
            key="ch09_r1",
        )

    with tab2:
        st.subheader("Receiving-Water Outfall Plume & Mixing-Zone Decay")
        render_formula_box(
            "1D Advection–Dispersion Centerline Thermal Decay",
            r"\Delta T(x) = \Delta T_0 \frac{e^{-k_{\text{eff}}\, x}}{\sqrt{1 + 0.012\, x}}, \qquad \sigma_y(x) = \sqrt{4 + 2 D_y \frac{x}{u}}",
            "Mixing-zone compliance requires both ΔT ≤ 2.8 °C and excess turbidity ≤ 5.0 NTU.",
        )

        p1, p2, p3, p4 = st.columns(4)
        eff_temp = p1.slider("Effluent ΔT (°C)", 1.0, 15.0, 6.5, 0.5, key="ch09_temp")
        eff_turb = p2.slider("Effluent Turbidity (NTU)", 5.0, 40.0, 18.0, 1.0, key="ch09_turb")
        river_vel = p3.slider("River Velocity (m/s)", 0.1, 1.5, 0.45, 0.05, key="ch09_vel")
        disp_coeff = p4.slider("Dispersion Coeff (1/m)", 0.002, 0.020, 0.0085, 0.0005, format="%.4f", key="ch09_disp")

        plume_df = model_outfall_plume_decay(
            effluent_temp_excess_c=eff_temp,
            effluent_turbidity_ntu=eff_turb,
            dispersion_coeff=disp_coeff,
            river_velocity_ms=river_vel,
        )
        comp_rows = plume_df[plume_df["mixing_zone_compliant"]]
        first_comp_m = float(comp_rows["distance_m"].iloc[0]) if not comp_rows.empty else None
        at_100 = plume_df.loc[(plume_df["distance_m"] - 100.0).abs().idxmin()]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Compliance Distance", f"{first_comp_m:.0f} m" if first_comp_m is not None else "> 500 m")
        k2.metric("ΔT at 100 m", f"{at_100['delta_T_c']:.2f} °C")
        k3.metric("Turbidity at 100 m", f"{at_100['turbidity_ntu']:.2f} NTU")
        k4.metric("Half-Width at 500 m", f"{plume_df['plume_half_width_m'].iloc[-1]:.1f} m")

        fig_pl = make_subplots(specs=[[{"secondary_y": True}]])
        fig_pl.add_trace(
            go.Scatter(x=plume_df["distance_m"], y=plume_df["delta_T_c"], name="Centerline ΔT (°C)", line=dict(color=CRIMSON, width=2.5)),
            secondary_y=False,
        )
        fig_pl.add_trace(
            go.Scatter(x=plume_df["distance_m"], y=plume_df["edge_delta_T_c"], name="Edge ΔT (°C)", line=dict(color=AMBER, dash="dot")),
            secondary_y=False,
        )
        fig_pl.add_trace(
            go.Scatter(x=plume_df["distance_m"], y=plume_df["turbidity_ntu"], name="Turbidity (NTU)", line=dict(color=TEAL, width=2.5)),
            secondary_y=True,
        )
        fig_pl.add_hline(y=2.8, line_dash="dash", line_color=CRIMSON, annotation_text="ΔT limit 2.8°C", secondary_y=False)
        fig_pl.update_layout(title="Downstream Centerline Plume Decay", xaxis_title="Distance from Diffuser (m)", height=390)
        fig_pl.update_yaxes(title_text="Temperature Excess (°C)", secondary_y=False)
        fig_pl.update_yaxes(title_text="Turbidity Excess (NTU)", secondary_y=True)
        st.plotly_chart(fig_pl, width="stretch")

        st.dataframe(plume_df, hide_index=True, width="stretch")
        render_df_download(plume_df, "rrwwa_outfall_plume_decay.csv", key="ch09_r2_csv")

        render_code_alignment(
            "geowater.ch09_siting",
            """from geowater.ch09_siting import model_outfall_plume_decay

plume_df = model_outfall_plume_decay(
    effluent_temp_excess_c=6.5,
    effluent_turbidity_ntu=18.0,
    river_velocity_ms=0.45,
)
print(plume_df.head(10))""",
            key="ch09_r2",
        )

    with tab3:
        st.subheader("EPA Part 503 Biosolids Screening & Least-Cost Haul Routing")
        b1, b2 = st.columns(2)
        max_slope_pct = b1.slider("Max Allowable Slope (%)", 2.0, 14.0, 8.0, 0.5, key="ch09_slope")
        stream_setback_m = b2.slider("Min Stream Setback (m)", 20.0, 150.0, 60.0, 5.0, key="ch09_setback")

        bio = screen_biosolids_sites_part503(max_slope_pct=max_slope_pct, stream_setback_m=stream_setback_m)
        bs = bio["summary"]
        best = bio["best_site"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Eligible Parcels", f"{bio['eligible_count']} / {bio['eligible_count'] + bio['excluded_count']}")
        k2.metric("Eligible Area", f"{bs['total_eligible_area_ha']:.1f} ha")
        k3.metric("Mean Haul (One-Way)", f"{bs['mean_eligible_haul_km']:.1f} km" if bs["mean_eligible_haul_km"] else "—")
        k4.metric("Best Site", str(best["site_id"]) if best else "None", f"${best['haul_cost_usd_per_load']:.0f}/load" if best else "")

        sites_df = bio["sites_df"]
        fig_cost = px.bar(
            sites_df.sort_values("haul_cost_usd_per_load"),
            x="site_id",
            y="haul_cost_usd_per_load",
            color="part503_eligible",
            color_discrete_map={True: FOREST, False: "#94a3b8"},
            hover_data=["area_ha", "slope_pct", "stream_setback_m", "co2_kg_round_trip", "route"],
            title="Round-Trip Haul Cost per Load (USD) & Part 503 Eligibility",
        )
        fig_cost.update_layout(height=360, xaxis_title="Agricultural Parcel", yaxis_title="USD / Load")
        st.plotly_chart(fig_cost, width="stretch")

        st.dataframe(sites_df, hide_index=True, width="stretch")
        render_df_download(sites_df, "rrwwa_biosolids_part503_screening.csv", key="ch09_r3_csv")

        render_code_alignment(
            "geowater.ch09_siting",
            """from geowater.ch09_siting import screen_biosolids_sites_part503

bio = screen_biosolids_sites_part503(max_slope_pct=8.0, stream_setback_m=60.0)
print(bio["eligible_count"], bio["best_site"])""",
            key="ch09_r3",
        )
