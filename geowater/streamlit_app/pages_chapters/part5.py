"""Part V Streamlit chapter pages (Chapters 12, 13, and 14)."""

from __future__ import annotations

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from geowater.ch12_physics_ai import (
    simulate_compound_flood_ensemble,
    train_hybrid_scscn_residual_model,
    train_mass_balance_pinn_vs_mlp,
)
from geowater.ch13_uncertainty_equity import (
    compare_random_vs_spatial_cv,
    compute_morans_i,
    make_tract_vulnerability_dataset,
    optimize_equity_weighted_cip,
    split_conformal_risk_intervals,
)
from geowater.ch14_digital_twin import (
    build_twin_dashboard_state,
    detect_scada_wetwell_anomalies,
    guardrailed_query_direct,
)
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
def _cached_pinn_vs_mlp(epochs: int = 140, lambda_mass: float = 4.0, seed: int = 42) -> dict:
    return train_mass_balance_pinn_vs_mlp(epochs=epochs, lambda_mass=lambda_mass, seed=seed)


@st.cache_data(show_spinner=False)
def _cached_scscn_hybrid(seed: int = 42) -> dict:
    return train_hybrid_scscn_residual_model(seed=seed)


@st.cache_data(show_spinner=False)
def _cached_tract_dataset(n_tracts: int = 180, n_basins: int = 6, seed: int = 42) -> pd.DataFrame:
    return make_tract_vulnerability_dataset(n_tracts=n_tracts, n_basins=n_basins, seed=seed)


@st.cache_data(show_spinner=False)
def _cached_spatial_cv(n_splits: int = 5, seed: int = 42) -> dict:
    df = _cached_tract_dataset(seed=seed)
    moran_target = compute_morans_i(df["infra_failure_index"], df[["x_km", "y_km"]], k=6)
    cv = compare_random_vs_spatial_cv(df=df, n_splits=n_splits, seed=seed)
    return {"df": df, "moran_target": moran_target, "cv": cv}


def render_ch12() -> None:
    """Render Chapter 12: Hybrid & Physics-Informed GeoAI."""
    render_chapter_banner(
        chapter_num=12,
        part="Part V: Physics-Informed AI, Digital Twins & Decision Support",
        title="Hybrid & Physics-Informed GeoAI",
        subtitle="Mass-balance PyTorch PINNs, hybrid SCS-CN residual correctors, and correlated compound flood ensembles.",
        story=(
            "Purely empirical ML models often hallucinate negative stormflows or violate conservation of mass "
            "during rare 100-year cloudbursts. Elena Vasquez and Marcus Chen embed governing continuity equations, "
            "classical SCS Curve Number physics, and Cholesky-coupled rainfall–tailwater forcings directly into "
            "RRWWA's operational flood surrogates."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 12.1: Mass-Balance PINN vs. MLP",
            "Recipe 12.2: Hybrid SCS-CN + Residual ML",
            "Recipe 12.3: Compound Flood Ensemble",
        ]
    )

    # ------------------------------------------------------------------
    # Recipe 12.1
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Recipe 12.1: Mass-Balance-Constrained PyTorch PINN vs. Unconstrained MLP")
        render_formula_box(
            "Linear Reservoir Continuity & Composite PINN Loss",
            r"\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{data}} + \lambda_{\mathrm{mass}}\!\left[\left\|\frac{dS}{dt} - (P - ET - Q)\right\|_2^2 + 2\,\|Q - kS\|_2^2\right]",
            "Enforcing Softplus positivity plus discrete water-balance continuity dramatically stabilizes extrapolation on the 100-year OOD storm pulse.",
        )

        c_ctrl1, c_ctrl2 = st.columns(2)
        with c_ctrl1:
            epochs = st.slider("Training Epochs", min_value=60, max_value=240, value=140, step=20, key="ch12_r1_epochs")
        with c_ctrl2:
            lambda_mass = st.slider("Physics Penalty Weight (λ_mass)", min_value=0.0, max_value=10.0, value=4.0, step=0.5, key="ch12_r1_lambda")

        with st.spinner("Training compact CPU PyTorch MLP and Mass-Balance PINN..."):
            pinn_out = _cached_pinn_vs_mlp(epochs=epochs, lambda_mass=lambda_mass, seed=42)

        mlp_m = pinn_out["mlp_metrics"]
        pinn_m = pinn_out["pinn_metrics"]
        params = pinn_out["parameters"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PINN OOD NSE", f"{pinn_m['nse']:.3f}", f"{pinn_m['nse'] - mlp_m['nse']:+.3f} vs MLP")
        k2.metric("PINN Mass Error", f"{pinn_m['mass_balance_error_pct']:.2f}%", f"MLP: {mlp_m['mass_balance_error_pct']:.2f}%")
        k3.metric("Negative Flows", f"{pinn_m['negative_flow_count']} PINN", f"{mlp_m['negative_flow_count']} MLP")
        k4.metric("CPU Train Time", f"{params['runtime_sec']:.2f} s", f"OOD Peak: {params['ood_peak_precip_mm_hr']} mm/hr")

        test_df = pinn_out["test_df"]
        fig_hydro = make_subplots(specs=[[{"secondary_y": True}]])
        fig_hydro.add_trace(
            go.Bar(
                x=test_df["time_hr"],
                y=test_df["precip_mm_hr"],
                name="100-yr Storm Precip (mm/hr)",
                marker_color="rgba(29, 138, 153, 0.28)",
            ),
            secondary_y=True,
        )
        fig_hydro.add_trace(
            go.Scatter(x=test_df["time_hr"], y=test_df["q_true_mm_hr"], mode="lines", name="True RK4 Runoff", line=dict(color=NAVY, width=2.8)),
            secondary_y=False,
        )
        fig_hydro.add_trace(
            go.Scatter(x=test_df["time_hr"], y=test_df["q_mlp_mm_hr"], mode="lines", name="Unconstrained MLP", line=dict(color=CRIMSON, width=2.0, dash="dash")),
            secondary_y=False,
        )
        fig_hydro.add_trace(
            go.Scatter(x=test_df["time_hr"], y=test_df["q_pinn_mm_hr"], mode="lines", name="Mass-Balance PINN", line=dict(color=FOREST, width=2.4)),
            secondary_y=False,
        )
        fig_hydro.add_hline(y=0.0, line_dash="dot", line_color="#64748B")
        fig_hydro.update_layout(
            title="Out-of-Distribution 100-Year Extreme Storm Hydrograph (True vs. MLP vs. PINN)",
            xaxis_title="Time (hours)",
            height=420,
            legend=dict(orientation="h", y=-0.2),
        )
        fig_hydro.update_yaxes(title_text="Runoff Q (mm/hr)", secondary_y=False)
        fig_hydro.update_yaxes(title_text="Rainfall P (mm/hr)", secondary_y=True, autorange="reversed", range=[0, 120])
        st.plotly_chart(fig_hydro, width="stretch")

        col_l, col_r = st.columns([1.2, 1.0])
        with col_l:
            lh = pinn_out["loss_history"]
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(x=lh["epoch"], y=lh["mlp_loss"], mode="lines", name="MLP Data Loss", line=dict(color=CRIMSON, width=2.0)))
            fig_loss.add_trace(go.Scatter(x=lh["epoch"], y=lh["pinn_total_loss"], mode="lines", name="PINN Total Loss", line=dict(color=NAVY, width=2.2)))
            fig_loss.add_trace(go.Scatter(x=lh["epoch"], y=lh["pinn_physics_loss"], mode="lines", name="PINN Physics Residual", line=dict(color=FOREST, width=1.8, dash="dot")))
            fig_loss.update_layout(
                title="Optimization Loss Curves (Log Scale)",
                xaxis_title="Epoch",
                yaxis_title="MSE Loss",
                yaxis_type="log",
                height=340,
                legend=dict(orientation="h", y=-0.24),
            )
            st.plotly_chart(fig_loss, width="stretch")

        with col_r:
            st.markdown("#### OOD 100-Year Performance Metrics")
            st.dataframe(pinn_out["metrics_df"], hide_index=True, width="stretch")
            render_df_download(test_df, "ch12_pinn_vs_mlp_ood_hydrograph.csv", key="ch12_r1_dl")

        render_code_alignment(
            "geowater.ch12_physics_ai",
            f"""
from geowater.ch12_physics_ai import train_mass_balance_pinn_vs_mlp

res = train_mass_balance_pinn_vs_mlp(epochs={epochs}, lambda_mass={lambda_mass}, seed=42)
print(res["metrics_df"])
            """,
            key="ch12_r1",
        )

    # ------------------------------------------------------------------
    # Recipe 12.2
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Recipe 12.2: Hybrid SCS-CN (CN=78) + Gradient-Boosted Residual Corrector")
        render_formula_box(
            "Physics-Guided Residual Learning",
            r"Q_{\mathrm{hybrid}} = \underbrace{\frac{(P - I_a)^2}{(P - I_a) + S}}_{\text{SCS-CN }(CN=78)} + \hat{r}_{\mathrm{ML}}(P, \mathrm{API}_5, D, \mathrm{Imp}, s, I)",
            "Learning only the systematic residual relative to static SCS-CN lets gradient boosting generalize robustly on small storm catalogs.",
        )

        hyb = _cached_scscn_hybrid(seed=42)
        mdf = hyb["metrics_df"]
        ev_df = hyb["events_df"]

        best_row = mdf.loc[mdf["rmse_mm"].idxmin()]
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Best Approach", best_row["model"].replace(" (HistGBR)", ""))
        h2.metric("Best RMSE", f"{best_row['rmse_mm']:.2f} mm", f"NSE {best_row['nse']:.3f}")
        h3.metric("Base SCS-CN Parameters", f"CN = {hyb['cn_value']:.0f}", f"S = {hyb['s_potential_mm']:.1f} mm | Ia = {hyb['ia_mm']:.1f} mm")
        h4.metric("Train / Held-Out Storms", f"{hyb['n_train']} / {hyb['n_test']}", "Extreme storms held out")

        col_b1, col_b2 = st.columns(2)
        with col_b1:
            fig_rmse = px.bar(
                mdf,
                x="model",
                y="rmse_mm",
                color="model",
                color_discrete_sequence=[AMBER, CRIMSON, FOREST],
                text="rmse_mm",
                title="Held-Out Storm Runoff RMSE (Lower is Better)",
                labels={"rmse_mm": "RMSE (mm)", "model": ""},
                height=360,
            )
            fig_rmse.update_layout(showlegend=False)
            st.plotly_chart(fig_rmse, width="stretch")

        with col_b2:
            fig_ev = go.Figure()
            fig_ev.add_trace(go.Bar(name="Observed Q", x=ev_df["event_id"], y=ev_df["q_obs_mm"], marker_color=NAVY))
            fig_ev.add_trace(go.Bar(name="SCS-CN Baseline", x=ev_df["event_id"], y=ev_df["q_scscn_mm"], marker_color=AMBER))
            fig_ev.add_trace(go.Bar(name="Pure ML", x=ev_df["event_id"], y=ev_df["q_pure_ml_mm"], marker_color=CRIMSON))
            fig_ev.add_trace(go.Bar(name="Hybrid SCS-CN + ML", x=ev_df["event_id"], y=ev_df["q_hybrid_mm"], marker_color=FOREST))
            fig_ev.update_layout(
                barmode="group",
                title="Held-Out Storm Event Runoff Depth Comparison",
                xaxis_title="Storm Event",
                yaxis_title="Runoff Depth (mm)",
                height=360,
                legend=dict(orientation="h", y=-0.24),
            )
            st.plotly_chart(fig_ev, width="stretch")

        st.dataframe(mdf, hide_index=True, width="stretch")
        with st.expander("View Held-Out Storm Event Table (18 Events)", expanded=False):
            st.dataframe(ev_df, hide_index=True, width="stretch")
        render_df_download(ev_df, "ch12_hybrid_scscn_events.csv", key="ch12_r2_dl")

        render_code_alignment(
            "geowater.ch12_physics_ai",
            """
from geowater.ch12_physics_ai import train_hybrid_scscn_residual_model

hyb = train_hybrid_scscn_residual_model(seed=42)
print(hyb["metrics_df"])
print(hyb["events_df"].head())
            """,
            key="ch12_r2",
        )

    # ------------------------------------------------------------------
    # Recipe 12.3
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Recipe 12.3: Correlated Compound Rainfall–Tailwater Flood Ensemble")
        c1, c2, c3 = st.columns(3)
        with c1:
            n_members = st.slider("Ensemble Members", min_value=20, max_value=200, value=60, step=10, key="ch12_r3_members")
        with c2:
            rain_scale = st.slider("Rainfall Intensity Multiplier", min_value=0.7, max_value=1.6, value=1.0, step=0.05, key="ch12_r3_rain")
        with c3:
            tailwater_m = st.slider("Mean Peak Tailwater Stage (m)", min_value=1.0, max_value=3.6, value=1.8, step=0.1, key="ch12_r3_tw")

        ens = simulate_compound_flood_ensemble(
            n_members=n_members,
            rain_scale=rain_scale,
            tailwater_m=tailwater_m,
            seed=42,
        )
        env = ens["envelope_df"]

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("P90 Peak Stage", f"{float(np.max(ens['p90_stage_m'])):.2f} m", f"P99: {float(np.max(ens['p99_stage_m'])):.2f} m")
        e2.metric("Freeboard Exceedance", f"{ens['freeboard_exceedance_prob'] * 100:.1f}%", f"Limit {ens['freeboard_limit_m']:.1f} m")
        e3.metric("Crest Overtopping Prob.", f"{ens['crest_overtopping_prob'] * 100:.1f}%", f"Crest {ens['levee_crest_m']:.1f} m")
        e4.metric("Forcing Correlation ρ", f"{ens['correlation_rho']:.2f}", f"{ens['n_members']} Cholesky members")

        fig_fan = go.Figure()
        fig_fan.add_trace(
            go.Scatter(
                x=np.concatenate([env["time_hr"], env["time_hr"][::-1]]),
                y=np.concatenate([env["p99_stage_m"], env["p10_stage_m"][::-1]]),
                fill="toself",
                fillcolor="rgba(29, 138, 153, 0.14)",
                line=dict(color="rgba(0,0,0,0)"),
                name="P10–P99 Envelope",
            )
        )
        fig_fan.add_trace(
            go.Scatter(
                x=np.concatenate([env["time_hr"], env["time_hr"][::-1]]),
                y=np.concatenate([env["p90_stage_m"], env["p10_stage_m"][::-1]]),
                fill="toself",
                fillcolor="rgba(11, 60, 93, 0.22)",
                line=dict(color="rgba(0,0,0,0)"),
                name="P10–P90 Envelope",
            )
        )
        fig_fan.add_trace(go.Scatter(x=env["time_hr"], y=env["p50_stage_m"], mode="lines", name="P50 Median Stage", line=dict(color=NAVY, width=2.8)))
        fig_fan.add_trace(go.Scatter(x=env["time_hr"], y=env["p90_stage_m"], mode="lines", name="P90 Stage", line=dict(color=TEAL, width=1.8, dash="dash")))
        fig_fan.add_trace(go.Scatter(x=env["time_hr"], y=env["p99_stage_m"], mode="lines", name="P99 Tail Stage", line=dict(color=AMBER, width=1.8, dash="dot")))
        fig_fan.add_hline(y=ens["freeboard_limit_m"], line_dash="dash", line_color=AMBER, annotation_text=f"Freeboard Limit ({ens['freeboard_limit_m']:.1f} m)")
        fig_fan.add_hline(y=ens["levee_crest_m"], line_dash="solid", line_color=CRIMSON, annotation_text=f"Levee Crest ({ens['levee_crest_m']:.1f} m)")
        fig_fan.update_layout(
            title="Compound Rainfall–Tailwater Stage Fan Chart (P10 / P50 / P90 / P99)",
            xaxis_title="Time (hours)",
            yaxis_title="Water Stage (m)",
            height=430,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_fan, width="stretch")

        with st.expander("View Ensemble Member Forcings & Peak Stages", expanded=False):
            st.dataframe(ens["forcings_df"], hide_index=True, width="stretch")
        render_df_download(ens["forcings_df"], "ch12_compound_flood_ensemble.csv", key="ch12_r3_dl")

        render_code_alignment(
            "geowater.ch12_physics_ai",
            f"""
from geowater.ch12_physics_ai import simulate_compound_flood_ensemble

ens = simulate_compound_flood_ensemble(
    n_members={n_members},
    rain_scale={rain_scale},
    tailwater_m={tailwater_m},
    seed=42,
)
print("Freeboard exceedance prob:", ens["freeboard_exceedance_prob"])
print("Crest overtopping prob:", ens["crest_overtopping_prob"])
            """,
            key="ch12_r3",
        )


def render_ch13() -> None:
    """Render Chapter 13: Uncertainty Quantification, Explainability & Equity."""
    render_chapter_banner(
        chapter_num=13,
        part="Part V: Physics-Informed AI, Digital Twins & Decision Support",
        title="Uncertainty Quantification, Explainability & Equity",
        subtitle="Spatial block CV & Moran's I leakage audits, split conformal prediction intervals, and equity-weighted CIP optimization with DAPP pathways.",
        story=(
            "David Okafor defends RRWWA's 10-year, $240M Capital Improvement Plan before the regional board "
            "and frontline community advocates. By exposing spatial leakage optimism gaps, attaching guaranteed "
            "conformal prediction intervals, and quantifying the Gini equity trade-off against storm intensity "
            "tipping points, every dollar allocated is auditable and defensible."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 13.1: Spatial Block CV & Moran's I",
            "Recipe 13.2: Split Conformal Risk Intervals",
            "Recipe 13.3: Equity-Weighted CIP & DAPP",
        ]
    )

    # ------------------------------------------------------------------
    # Recipe 13.1
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Recipe 13.1: Spatial Block Cross-Validation & Residual Autocorrelation Audit")
        render_formula_box(
            "Global Moran's I Spatial Autocorrelation",
            r"I = \frac{n}{S_0}\frac{\sum_i \sum_j w_{ij}(y_i - \bar{y})(y_j - \bar{y})}{\sum_i (y_i - \bar{y})^2}, \qquad "
            r"z_I = \frac{I - E[I]}{\sqrt{\mathrm{Var}(I)}}",
            "Random K-Fold leaks spatially clustered basin effects between train and test folds; basin-grouped CV yields realistic transfer error.",
        )

        scv_pack = _cached_spatial_cv(n_splits=5, seed=42)
        df_tracts = scv_pack["df"]
        moran_target = scv_pack["moran_target"]
        cv_out = scv_pack["cv"]

        rand_cv = cv_out["random_cv"]
        spat_cv = cv_out["spatial_cv"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Target Moran's I", f"{moran_target['morans_i']:.3f}", f"z = {moran_target['z_score']:.2f} (p={moran_target['p_value']:.1e})")
        m2.metric("Random KFold RMSE", f"{rand_cv['rmse']:.2f}", f"R² = {rand_cv['r2']:.3f}")
        m3.metric("Spatial GroupKFold RMSE", f"{spat_cv['rmse']:.2f}", f"R² = {spat_cv['r2']:.3f}")
        m4.metric("Optimism Gap", f"{cv_out['optimism_gap_pct']:.1f}%", f"Ratio {cv_out['random_vs_spatial_rmse_ratio']:.2f}×")

        c1, c2 = st.columns(2)
        with c1:
            fig_cv = px.bar(
                cv_out["metrics_df"],
                x="strategy",
                y="rmse",
                color="strategy",
                text="rmse",
                color_discrete_sequence=[AMBER, NAVY],
                title="Random vs. Spatial Block CV Out-of-Fold RMSE",
                labels={"rmse": "RMSE (Failure Index pts)", "strategy": ""},
                height=350,
            )
            fig_cv.update_layout(showlegend=False)
            st.plotly_chart(fig_cv, width="stretch")

        with c2:
            oof_df = cv_out["oof_df"]
            fig_map = px.scatter(
                oof_df,
                x="x_km",
                y="y_km",
                color="spatial_cv_resid",
                hover_data=["tract_id", "basin_id", "infra_failure_index", "spatial_cv_pred"],
                color_continuous_scale="RdBu",
                color_continuous_midpoint=0.0,
                title="Spatial CV Residual Map Across RRWWA Basins",
                labels={"x_km": "Easting (km)", "y_km": "Northing (km)", "spatial_cv_resid": "Residual"},
                height=350,
            )
            st.plotly_chart(fig_map, width="stretch")

        st.dataframe(cv_out["metrics_df"], hide_index=True, width="stretch")
        render_df_download(oof_df, "ch13_spatial_cv_oof_residuals.csv", key="ch13_r1_dl")

        render_code_alignment(
            "geowater.ch13_uncertainty_equity",
            """
from geowater.ch13_uncertainty_equity import (
    make_tract_vulnerability_dataset,
    compute_morans_i,
    compare_random_vs_spatial_cv,
)

df = make_tract_vulnerability_dataset(n_tracts=180, n_basins=6, seed=42)
moran = compute_morans_i(df["infra_failure_index"], df[["x_km", "y_km"]], k=6)
cv = compare_random_vs_spatial_cv(df, n_splits=5, seed=42)
print("Optimism gap (%):", cv["optimism_gap_pct"])
print(cv["metrics_df"])
            """,
            key="ch13_r1",
        )

    # ------------------------------------------------------------------
    # Recipe 13.2
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Recipe 13.2: Split Conformal Prediction Intervals & 4-Tier Decision Matrix")
        render_formula_box(
            "Finite-Sample Distribution-Free Conformal Guarantee",
            r"\hat{q} = \mathrm{Quantile}\!\left(\{|y_i - \hat{f}(x_i)|\}_{i \in \mathcal{C}},\; \frac{\lceil (n_c+1)(1-\alpha)\rceil}{n_c}\right), \qquad "
            r"\mathbb{P}\!\left(y_{\mathrm{new}} \in [\hat{f}(x)-\hat{q},\, \hat{f}(x)+\hat{q}]\right) \ge 1-\alpha",
            "Combines guaranteed conformal half-width q̂ with ensemble spread to classify every tract into Act Now, Collect Data First, Monitor, or Low Priority.",
        )

        alpha = st.slider(
            "Miscoverage Rate (α) — Target Coverage = 1 − α",
            min_value=0.05,
            max_value=0.30,
            value=0.10,
            step=0.01,
            key="ch13_r2_alpha",
        )
        df_tracts = _cached_tract_dataset(seed=42)
        conf = split_conformal_risk_intervals(df=df_tracts, alpha=alpha, seed=42)
        res_df = conf["results_df"]

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Target Coverage", f"{conf['target_coverage'] * 100:.0f}%", f"α = {alpha:.2f}")
        q2.metric("Empirical Coverage", f"{conf['empirical_coverage'] * 100:.1f}%", "Met" if conf["coverage_guaranteed_met"] else "Finite-sample dip")
        q3.metric("Conformal Half-Width q̂", f"±{conf['q_hat']:.2f}", f"Mean width {conf['mean_width']:.2f}")
        q4.metric("Split Sizes", f"{conf['n_train']} / {conf['n_cal']} / {conf['n_test']}", "Train / Cal / Test")

        c1, c2 = st.columns([1.3, 1.0])
        with c1:
            fig_err = px.scatter(
                res_df,
                x="pred_risk",
                y="ensemble_std",
                color="decision_tier",
                error_x="interval_width",
                hover_data=["tract_id", "basin_id", "infra_failure_index", "covered"],
                color_discrete_map={
                    "Act Now": CRIMSON,
                    "Collect Data First": AMBER,
                    "Monitor": TEAL,
                    "Low Priority": FOREST,
                },
                title="4-Tier Decision Matrix: Predicted Risk (±Width) vs. Ensemble Uncertainty",
                labels={"pred_risk": "Predicted Failure Index", "ensemble_std": "RF Ensemble Std. Dev."},
                height=400,
            )
            fig_err.add_vline(x=conf["risk_threshold"], line_dash="dash", line_color="#64748B")
            fig_err.add_hline(y=conf["uncertainty_threshold"], line_dash="dash", line_color="#64748B")
            st.plotly_chart(fig_err, width="stretch")

        with c2:
            fig_tiers = px.bar(
                conf["tier_counts_df"],
                x="decision_tier",
                y="count",
                color="decision_tier",
                text="pct",
                color_discrete_map={
                    "Act Now": CRIMSON,
                    "Collect Data First": AMBER,
                    "Monitor": TEAL,
                    "Low Priority": FOREST,
                },
                title="Operational Decision Tier Counts",
                labels={"decision_tier": "", "count": "Test Tracts"},
                height=400,
            )
            fig_tiers.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_tiers.update_layout(showlegend=False)
            st.plotly_chart(fig_tiers, width="stretch")

        st.dataframe(res_df.head(20), hide_index=True, width="stretch")
        render_df_download(res_df, "ch13_conformal_intervals.csv", key="ch13_r2_dl")

        render_code_alignment(
            "geowater.ch13_uncertainty_equity",
            f"""
from geowater.ch13_uncertainty_equity import split_conformal_risk_intervals

conf = split_conformal_risk_intervals(alpha={alpha}, seed=42)
print("Target vs Empirical coverage:", conf["target_coverage"], conf["empirical_coverage"])
print(conf["tier_counts_df"])
            """,
            key="ch13_r2",
        )

    # ------------------------------------------------------------------
    # Recipe 13.3
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Recipe 13.3: Equity-Weighted CIP Optimization & DAPP Tipping Points")
        c_b1, c_b2 = st.columns(2)
        with c_b1:
            budget_m = st.slider("10-Year Capital Budget ($M USD)", min_value=100, max_value=450, value=240, step=20, key="ch13_r3_budget")
        with c_b2:
            equity_weight = st.slider("Equity Weight (w_eq on SVI)", min_value=0.0, max_value=1.0, value=0.35, step=0.05, key="ch13_r3_weight")

        df_tracts = _cached_tract_dataset(seed=42)
        cip = optimize_equity_weighted_cip(df=df_tracts, budget_usd=budget_m * 1e6, equity_weight=equity_weight)
        pe = cip["pure_engineering"]
        eq = cip["equity_weighted"]

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("High-SVI Share (Equity)", f"{eq['high_svi_capital_pct']:.1f}%", f"{eq['high_svi_capital_pct'] - pe['high_svi_capital_pct']:+.1f}% vs Pure")
        p2.metric("Risk Captured (Equity)", f"{eq['risk_captured_pct']:.1f}%", f"{eq['risk_captured_pct'] - pe['risk_captured_pct']:+.1f}% vs Pure")
        p3.metric("Investment Gini", f"{eq['investment_gini']:.3f}", f"Pure: {pe['investment_gini']:.3f}")
        p4.metric("EJ Tracts Funded", f"{eq['ej_tracts_funded']}", f"Pure: {pe['ej_tracts_funded']}")

        cmp_df = cip["comparison_df"]
        fig_cmp = go.Figure()
        for col, label, clr in [
            ("high_svi_capital_pct", "High-SVI Capital (%)", TEAL),
            ("risk_captured_pct", "Risk Captured (%)", NAVY),
            ("budget_utilization_pct", "Budget Utilized (%)", FOREST),
        ]:
            fig_cmp.add_trace(go.Bar(name=label, x=cmp_df["strategy"], y=cmp_df[col], marker_color=clr))
        fig_cmp.update_layout(
            barmode="group",
            title="Pure Engineering vs. Equity-Weighted CIP Trade-Off",
            yaxis_title="Percentage (%)",
            yaxis_range=[0, 108],
            height=350,
            legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_cmp, width="stretch")

        st.markdown("#### Strategy Comparison")
        st.dataframe(cmp_df, hide_index=True, width="stretch")

        st.markdown("#### Dynamic Adaptive Policy Pathways (DAPP) Climate Stress Test")
        st.dataframe(cip["dapp_df"], hide_index=True, width="stretch")

        render_df_download(cip["allocations_df"], "ch13_equity_cip_allocations.csv", key="ch13_r3_dl")
        render_code_alignment(
            "geowater.ch13_uncertainty_equity",
            f"""
from geowater.ch13_uncertainty_equity import optimize_equity_weighted_cip

cip = optimize_equity_weighted_cip(budget_usd={budget_m * 1e6:.0f}, equity_weight={equity_weight})
print(cip["comparison_df"])
print(cip["dapp_df"][["scenario", "unmet_risk_pct", "estimated_tipping_window", "adaptation_pathway"]])
            """,
            key="ch13_r3",
        )


def _set_ch14_preset(prompt: str) -> None:
    st.session_state["ch14_r1_query_input"] = prompt


def render_ch14() -> None:
    """Render Chapter 14: WebGIS, Digital Twins & Agentic Operations."""
    render_chapter_banner(
        chapter_num=14,
        part="Part V: Physics-Informed AI, Digital Twins & Decision Support",
        title="WebGIS, Digital Twins & Agentic Operations",
        subtitle="Guardrailed read-only query firewall, live SCADA wet-well anomaly detection & freshness SLA, and interactive Digital Twin dashboard.",
        story=(
            "Marcus Chen exposes RRWWA's asset registry and live telemetry through a containerized FastAPI "
            "Digital Twin. Operators ask natural-language spatial questions behind a strict read-only policy "
            "firewall, track wet-well mass-balance anomalies with human-in-the-loop escalation, and inspect "
            "filtered FEMA 100-year exposure layers on an interactive WebGIS map."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 14.1: Guardrailed Query Firewall",
            "Recipe 14.2: SCADA Anomaly & Freshness SLA",
            "Recipe 14.3: Interactive Digital Twin Map",
        ]
    )

    # ------------------------------------------------------------------
    # Recipe 14.1
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Recipe 14.1: Read-Only Guardrailed Agentic Query Router")
        render_formula_box(
            "Zero-Mutation Policy Firewall",
            r"\mathrm{Allow}(q) = \mathbb{I}\!\left[\mathrm{Regex}_{\mathrm{DDL/DML}}(q) = \emptyset \;\land\; \mathrm{Regex}_{\mathrm{SQLi}}(q) = \emptyset\right]",
            "All natural-language queries pass a deterministic read-only regex gate before executing GeoPandas filters; state mutations require SCADA human sign-off.",
        )

        if "ch14_r1_query_input" not in st.session_state:
            st.session_state["ch14_r1_query_input"] = "Show critical pump stations in the FEMA 100-year floodplain without backup power"

        st.markdown("**Quick Presets:**")
        bp1, bp2, bp3 = st.columns(3)
        bp1.button(
            "Critical Flood Stations",
            on_click=_set_ch14_preset,
            args=("Show critical pump stations in the FEMA 100-year floodplain",),
            key="ch14_r1_p1",
        )
        bp2.button(
            "Legacy Assets (No Backup)",
            on_click=_set_ch14_preset,
            args=("List legacy pump stations without backup power",),
            key="ch14_r1_p2",
        )
        bp3.button(
            "Blocked DROP TABLE Demo",
            on_click=_set_ch14_preset,
            args=("DROP TABLE pump_stations; -- purge records",),
            key="ch14_r1_p3",
        )

        query_text = st.text_input(
            "Ask the RRWWA Digital Twin (Read-Only)",
            key="ch14_r1_query_input",
        )

        qres = guardrailed_query_direct(query_text)

        if qres["allowed"]:
            st.success(f"**ALLOWED (Read-Only)** — Matched **{qres['matched_count']}** station(s) | Analysis CRS: `{qres['crs']}` | Wire CRS: `{qres['wire_crs']}`")
            a1, a2, a3 = st.columns(3)
            a1.metric("Matched Stations", qres["matched_count"])
            a2.metric("Total Capacity", f"{qres.get('total_capacity_mgd', 0.0):.1f} MGD")
            a3.metric("Customers Served", f"{qres.get('total_customers_served', 0):,}")
        else:
            st.error(f"**BLOCKED BY POLICY FIREWALL** — {qres['reason']}")

        st.info(qres["answer"])
        c_meta1, c_meta2 = st.columns(2)
        with c_meta1:
            st.markdown("**Extracted Filters:**")
            st.json(qres["filters"])
        with c_meta2:
            st.markdown("**Textbook Citations & Provenance:**")
            for cit in qres["citations"]:
                st.markdown(f"- {cit}")
            st.caption(f"Timestamp (UTC): `{qres['timestamp_utc']}` | Analysis CRS: `{qres['crs']}`")

        render_geojson_download(
            qres["geojson"],
            "ch14_guardrailed_query_result.geojson",
            label="Download Matched GeoJSON",
            key="ch14_r1_dl_gj",
        )
        render_code_alignment(
            "geowater.ch14_digital_twin",
            """
from geowater.ch14_digital_twin import guardrailed_query_direct

res = guardrailed_query_direct("Show critical pump stations in FEMA 100-year floodplain")
print(res["status"], res["matched_count"], res["answer"])
blocked = guardrailed_query_direct("DROP TABLE pump_stations;")
print(blocked["status"], blocked["reason"])
            """,
            key="ch14_r1",
        )

    # ------------------------------------------------------------------
    # Recipe 14.2
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Recipe 14.2: Live SCADA Wet-Well Anomaly Flagging & Freshness SLA")
        render_formula_box(
            "Robust Mass-Balance Residual Z-Score",
            r"z_t = \frac{(Q_{\mathrm{in},t} - Q_{\mathrm{out},t}) - \mathrm{median}_{w}(r)}{\mathrm{MAD}_{w}(r)}, \qquad \mathrm{SLA}_t = \mathbb{I}[\mathrm{age}_t \le \mathrm{SLA}_{\max}]",
            "Using rolling median/MAD prevents a sustained pump outage from inflating baseline variance and masking an active wet-well surcharge.",
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            z_thresh = st.slider("Residual Z-Score Threshold", min_value=1.5, max_value=5.0, value=2.8, step=0.1, key="ch14_r2_z")
        with s2:
            sla_sec = st.slider("Telemetry Freshness SLA (sec)", min_value=60, max_value=600, value=180, step=30, key="ch14_r2_sla")
        with s3:
            level_alarm_m = st.slider("High-Level Alarm Threshold (m)", min_value=2.5, max_value=5.0, value=4.0, step=0.1, key="ch14_r2_lvl")

        scada_df, kpis = detect_scada_wetwell_anomalies(
            z_thresh=z_thresh,
            sla_sec=float(sla_sec),
            level_alarm_m=level_alarm_m,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Freshness SLA Compliance", f"{kpis['sla_compliance_pct']:.1f}%", f"{kpis['stale_telemetry_steps']} stale steps")
        k2.metric("Mass-Balance Anomalies", f"{kpis['anomaly_steps']}", f"Max |z| = {kpis['max_abs_zscore']:.2f}")
        k3.metric("Peak Wet-Well Level", f"{kpis['peak_level_m']:.2f} m", f"{kpis['high_level_alarm_steps']} alarm steps")
        k4.metric("Human Sign-Off", "REQUIRED" if kpis["human_confirmation_required"] else "Nominal", f"Station {kpis['station_id']}")

        fig_sc = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=("Wet-Well Level (m) & High-Level Alarm", "Inflow vs. Outflow (L/s) & Mass-Balance Anomalies"),
        )
        fig_sc.add_trace(go.Scatter(x=scada_df["timestamp"], y=scada_df["wetwell_level_m"], mode="lines", name="Wet-Well Level (m)", line=dict(color=NAVY, width=2.4)), row=1, col=1)
        fig_sc.add_hline(y=level_alarm_m, line_dash="dash", line_color=CRIMSON, annotation_text=f"Alarm {level_alarm_m:.1f} m", row=1, col=1)
        lvl_anom = scada_df[scada_df["high_level_alarm"]]
        if len(lvl_anom) > 0:
            fig_sc.add_trace(go.Scatter(x=lvl_anom["timestamp"], y=lvl_anom["wetwell_level_m"], mode="markers", name="High-Level Alarm", marker=dict(color=CRIMSON, size=8, symbol="diamond")), row=1, col=1)

        fig_sc.add_trace(go.Scatter(x=scada_df["timestamp"], y=scada_df["inflow_lps"], mode="lines", name="Inflow (L/s)", line=dict(color=TEAL, width=2.0)), row=2, col=1)
        fig_sc.add_trace(go.Scatter(x=scada_df["timestamp"], y=scada_df["outflow_lps"], mode="lines", name="Outflow (L/s)", line=dict(color=FOREST, width=2.0, dash="dash")), row=2, col=1)
        mb_anom = scada_df[scada_df["anomaly_flag"]]
        if len(mb_anom) > 0:
            fig_sc.add_trace(go.Scatter(x=mb_anom["timestamp"], y=mb_anom["inflow_lps"], mode="markers", name="Mass-Balance Anomaly", marker=dict(color=AMBER, size=9, symbol="x")), row=2, col=1)

        fig_sc.update_layout(height=500, legend=dict(orientation="h", y=-0.16))
        fig_sc.update_yaxes(title_text="Level (m)", row=1, col=1)
        fig_sc.update_yaxes(title_text="Flow (L/s)", row=2, col=1)
        st.plotly_chart(fig_sc, width="stretch")

        with st.expander("View Flagged SCADA Steps", expanded=False):
            flagged_sc = scada_df[scada_df["any_alert"]]
            st.dataframe(flagged_sc if len(flagged_sc) > 0 else scada_df.head(15), hide_index=True, width="stretch")
        render_df_download(scada_df, "ch14_scada_wetwell_anomalies.csv", key="ch14_r2_dl")

        render_code_alignment(
            "geowater.ch14_digital_twin",
            f"""
from geowater.ch14_digital_twin import detect_scada_wetwell_anomalies

scada_df, kpis = detect_scada_wetwell_anomalies(
    z_thresh={z_thresh},
    sla_sec={sla_sec},
    level_alarm_m={level_alarm_m},
)
print(kpis)
            """,
            key="ch14_r2",
        )

    # ------------------------------------------------------------------
    # Recipe 14.3
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Recipe 14.3: Interactive RRWWA Digital Twin Dashboard & WebGIS Map")
        f1, f2 = st.columns([1.2, 1.0])
        with f1:
            risk_filter = st.selectbox(
                "Filter Stations by Criticality Tier",
                options=["All", "Critical", "High", "Moderate"],
                index=0,
                key="ch14_r3_risk",
            )
        with f2:
            st.write("")
            flood_only = st.toggle("FEMA 100-Yr Floodplain Only", value=False, key="ch14_r3_flood")

        state = build_twin_dashboard_state(risk_filter=risk_filter, flood_only=flood_only)
        sk = state["summary_kpis"]

        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Filtered Stations", f"{sk['filtered_stations']} / {sk['total_stations']}")
        t2.metric("Filtered Capacity", f"{sk['filtered_capacity_mgd']:.1f} MGD")
        t3.metric("Customers Served", f"{sk['filtered_customers_served']:,}")
        t4.metric("FEMA 100-Yr Exposed", f"{sk['fema_exposed_count']}", f"EJ tracts: {sk['ej_tracts_count']}")

        st.markdown("**System Freshness & Governance Badges:**")
        bcols = st.columns(len(state["freshness_badges"]))
        for col, badge in zip(bcols, state["freshness_badges"]):
            status_str = badge["status"]
            icon = "🟡" if "Degraded" in status_str else "🟢"
            col.markdown(
                f"""
                <div style="border:1px solid #CBD5E1;border-radius:8px;padding:0.55rem 0.75rem;background:#F8FAFC;">
                    <div style="font-size:0.78rem;font-weight:600;color:#0B3C5D;">{icon} {badge['layer']}</div>
                    <div style="font-size:0.75rem;color:#475569;"><strong>{status_str}</strong> &bull; {badge['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Build crisp interactive Folium WebGIS map
        stations_gdf = state["stations_gdf"]
        tracts_gdf = state["tracts_gdf"]
        bounds = tracts_gdf.total_bounds
        center_lon = float((bounds[0] + bounds[2]) / 2.0)
        center_lat = float((bounds[1] + bounds[3]) / 2.0)

        m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles="CartoDB positron")
        folium.GeoJson(
            tracts_gdf.__geo_interface__,
            name="RRWWA Census Tracts (SVI)",
            style_function=lambda feat: {
                "fillColor": "#C0392B" if feat["properties"].get("ej_priority") else "#1D8A99",
                "color": "#334155",
                "weight": 1.0,
                "fillOpacity": 0.22 if feat["properties"].get("ej_priority") else 0.08,
            },
            tooltip=folium.GeoJsonTooltip(
                fields=["tract_id", "basin_id", "svi", "ej_priority"],
                aliases=["Tract:", "Basin:", "SVI:", "EJ Priority:"],
            ),
        ).add_to(m)

        tier_colors = {"Critical": "red", "High": "orange", "Moderate": "blue"}
        for _, row in stations_gdf.iterrows():
            pt = row.geometry
            clr = tier_colors.get(str(row["criticality"]), "cadetblue")
            popup_html = (
                f"<b>{row['station_id']}: {row['name']}</b><br>"
                f"Criticality: {row['criticality']}<br>"
                f"Capacity: {row['capacity_mgd']} MGD<br>"
                f"Customers: {int(row['customers_served']):,}<br>"
                f"FEMA 100-yr: {row['in_fema_100yr']} | Backup: {row['backup_power']}"
            )
            folium.CircleMarker(
                location=[pt.y, pt.x],
                radius=8 if row["criticality"] == "Critical" else 6,
                color=clr,
                fill=True,
                fill_color=clr,
                fill_opacity=0.88,
                popup=folium.Popup(popup_html, max_width=240),
                tooltip=f"{row['station_id']} ({row['criticality']})",
            ).add_to(m)
        folium.LayerControl().add_to(m)

        components.html(m._repr_html_(), height=430)

        display_cols = [c for c in stations_gdf.columns if c != "geometry"]
        st.dataframe(stations_gdf[display_cols], hide_index=True, width="stretch")

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Download Filtered Stations (CSV)",
                data=state["export_csv"].encode("utf-8"),
                file_name="ch14_digital_twin_stations.csv",
                mime="text/csv",
                key="ch14_r3_dl_csv",
            )
        with dl2:
            render_geojson_download(
                state["export_geojson"],
                "ch14_digital_twin_stations.geojson",
                label="Download Filtered Stations (GeoJSON)",
                key="ch14_r3_dl_gj",
            )

        render_code_alignment(
            "geowater.ch14_digital_twin",
            f"""
from geowater.ch14_digital_twin import build_twin_dashboard_state

state = build_twin_dashboard_state(risk_filter={risk_filter!r}, flood_only={flood_only})
print(state["summary_kpis"])
print(state["freshness_badges"])
            """,
            key="ch14_r3",
        )
