"""Part IV Streamlit chapter pages (Chapters 10 and 11)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from geowater.ch10_water_quality import (
    calibrate_sonde_and_screen_spill,
    compute_bio_optical_indices,
    unmix_hyperspectral_phycocyanin,
)
from geowater.ch11_groundwater import (
    analyze_grace_groundwater_depletion,
    screen_insar_subsidence_pipe_stress,
    train_gwpz_classifiers,
)
from geowater.datasets import make_reservoir_spectra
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
)


@st.cache_data(show_spinner=False)
def _cached_reservoir_spectra(seed: int = 42) -> tuple[np.ndarray, pd.DataFrame]:
    return make_reservoir_spectra(seed=seed)


@st.cache_data(show_spinner=False)
def _cached_gwpz_models(seed: int = 42) -> dict:
    return train_gwpz_classifiers(seed=seed)


@st.cache_data(show_spinner=False)
def _cached_sonde_spill(n_samples: int = 60, seed: int = 42) -> dict:
    return calibrate_sonde_and_screen_spill(n_samples=n_samples, seed=seed)


def render_ch10() -> None:
    """Render Chapter 10: Surface Water Quality, Algal Blooms & Spill Detection."""
    render_chapter_banner(
        chapter_num=10,
        part="Part IV: Source Water, Groundwater & Water Quality",
        title="Surface Water Quality, Algal Blooms & Spill Detection",
        subtitle="Bio-optical Sentinel-2 indices, HyperCoast hyperspectral pigment unmixing, SCADA sonde calibration, and SAR spill screening.",
        story=(
            "Priya Nair monitors Clearwater Reservoir intakes for cyanobacterial blooms and upstream "
            "fuel-slick incidents. By combining Sentinel-2 red-edge ratios, 620 nm phycocyanin absorption "
            "features, fluorometer sonde calibration, and Sentinel-1 VV backscatter, RRWWA triggers "
            "early coagulant dosing before taste-and-odor compounds reach treatment trains."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 10.1: Bio-Optical Spectral Indices",
            "Recipe 10.2: Hyperspectral Phycocyanin Unmixing",
            "Recipe 10.3: Sonde Calibration & Spill Screening",
        ]
    )

    # ------------------------------------------------------------------
    # Recipe 10.1
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Recipe 10.1: Reservoir NDCI, MCI & Turbidity Anomaly Indices")
        render_formula_box(
            "Core Bio-Optical Water-Quality Indices",
            r"\mathrm{NDCI} = \frac{R_{705} - R_{665}}{R_{705} + R_{665}}, \qquad "
            r"\mathrm{MCI} = R_{709} - R_{681} - (R_{753} - R_{681})\frac{709 - 681}{753 - 681}, \qquad "
            r"\text{Turbidity Ratio} = \frac{R_{665}}{R_{555}}",
            "Red-edge peak height near 705–709 nm isolates chlorophyll-a scattering from suspended sediment and CDOM.",
        )

        wavelengths_nm, spectra_df = _cached_reservoir_spectra(seed=42)
        indices_df = compute_bio_optical_indices(wavelengths_nm=wavelengths_nm, spectra_df=spectra_df)

        class_cols = [c for c in spectra_df.columns if c != "wavelength_nm"]
        selected_classes = st.multiselect(
            "Select Water Optical Classes to Inspect",
            options=class_cols,
            default=class_cols,
            key="ch10_r1_classes",
        )
        show_markers = st.checkbox("Annotate key bio-optical wavelengths (555, 620, 665, 705, 753 nm)", value=True, key="ch10_r1_markers")

        color_map = {
            "clear_water": NAVY,
            "hab_cyanobacteria": FOREST,
            "turbid_plume": AMBER,
            "cdom_rich": CRIMSON,
        }

        fig_spec = go.Figure()
        for cls in selected_classes:
            fig_spec.add_trace(
                go.Scatter(
                    x=spectra_df["wavelength_nm"],
                    y=spectra_df[cls],
                    mode="lines",
                    name=cls.replace("_", " ").title(),
                    line=dict(color=color_map.get(cls, TEAL), width=2.5),
                )
            )
        if show_markers:
            for wl_ref, lbl in [(555, "555 Green"), (620, "620 PC"), (665, "665 Chl-a"), (705, "705 Red-Edge"), (753, "753 NIR")]:
                fig_spec.add_vline(x=wl_ref, line_dash="dot", line_color="#94A3B8", annotation_text=lbl, annotation_position="top")
        fig_spec.update_layout(
            title="Clearwater Reservoir Water-Leaving Reflectance Spectra (400–800 nm)",
            xaxis_title="Wavelength (nm)",
            yaxis_title="Remote-Sensing Reflectance R_rs",
            height=410,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_spec, width="stretch")

        hab_row = indices_df[indices_df["water_class"] == "hab_cyanobacteria"].iloc[0]
        turb_row = indices_df[indices_df["water_class"] == "turbid_plume"].iloc[0]
        clr_row = indices_df[indices_df["water_class"] == "clear_water"].iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("HAB NDCI", f"{hab_row['ndci']:.3f}", f"+{hab_row['ndci'] - clr_row['ndci']:.3f} vs clear")
        k2.metric("HAB MCI", f"{hab_row['mci']:.5f}", "Red-edge fluorescence")
        k3.metric("Turbid B4/B3 Ratio", f"{turb_row['b4_b3_turbidity_ratio']:.3f}", f"+{turb_row['b4_b3_turbidity_ratio'] - clr_row['b4_b3_turbidity_ratio']:.3f} vs clear")
        k4.metric("Clear NDWI Proxy", f"{clr_row['ndwi_proxy']:.3f}", "555 vs 753 nm")

        fig_idx = go.Figure()
        fig_idx.add_trace(
            go.Bar(
                name="NDCI",
                x=indices_df["water_class"],
                y=indices_df["ndci"],
                marker_color=FOREST,
            )
        )
        fig_idx.add_trace(
            go.Bar(
                name="B4/B3 Turbidity Ratio",
                x=indices_df["water_class"],
                y=indices_df["b4_b3_turbidity_ratio"],
                marker_color=AMBER,
            )
        )
        fig_idx.add_trace(
            go.Bar(
                name="NDWI Proxy",
                x=indices_df["water_class"],
                y=indices_df["ndwi_proxy"],
                marker_color=TEAL,
            )
        )
        fig_idx.update_layout(
            barmode="group",
            title="Bio-Optical Index Separation by Reservoir Water Class",
            xaxis_title="Water Class",
            yaxis_title="Index Value",
            height=330,
        )
        st.plotly_chart(fig_idx, width="stretch")

        st.dataframe(indices_df, hide_index=True, width="stretch")
        render_df_download(indices_df, "ch10_bio_optical_indices.csv", key="ch10_r1_dl")

        render_code_alignment(
            "geowater.ch10_water_quality",
            """
from geowater.datasets import make_reservoir_spectra
from geowater.ch10_water_quality import compute_bio_optical_indices

wavelengths_nm, spectra_df = make_reservoir_spectra(seed=42)
indices_df = compute_bio_optical_indices(wavelengths_nm, spectra_df)
print(indices_df[["water_class", "ndci", "mci", "b4_b3_turbidity_ratio", "ndwi_proxy"]])
            """,
            key="ch10_r1",
        )

    # ------------------------------------------------------------------
    # Recipe 10.2
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Recipe 10.2: Hyperspectral Phycocyanin Trough & NNLS Endmember Unmixing")
        render_formula_box(
            "Linear Spectral Unmixing & 620 nm Phycocyanin Trough",
            r"\hat{\mathbf{w}} = \arg\min_{\mathbf{w} \ge \mathbf{0}} \|\mathbf{E}\mathbf{w} - \mathbf{r}\|_2^2, \qquad "
            r"D_{620} = \left[R_{600} + (R_{650}-R_{600})\frac{620-600}{650-600}\right] - R_{620}",
            "Non-negative least squares (NNLS) recovers endmember fractions while the 620 nm trough flags cyanobacteria specifically.",
        )

        c_ctrl1, c_ctrl2 = st.columns(2)
        with c_ctrl1:
            chl_fraction = st.slider(
                "Cyanobacteria (HAB) Fraction",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.05,
                key="ch10_r2_chl",
            )
        with c_ctrl2:
            spm_max = round(max(1.0 - chl_fraction, 0.0), 2)
            if spm_max <= 0.0:
                st.slider(
                    "Turbid Plume (SPM) Fraction (locked at 0.00 when HAB = 1.00)",
                    min_value=0.0,
                    max_value=0.05,
                    value=0.0,
                    step=0.05,
                    disabled=True,
                    key="ch10_r2_spm_locked",
                )
                spm_fraction = 0.0
            else:
                spm_fraction = st.slider(
                    "Turbid Plume (SPM) Fraction",
                    min_value=0.0,
                    max_value=spm_max,
                    value=min(0.30, spm_max),
                    step=0.05,
                    key="ch10_r2_spm",
                )

        wavelengths_nm, spectra_df = _cached_reservoir_spectra(seed=42)
        unmix = unmix_hyperspectral_phycocyanin(
            wavelengths_nm=wavelengths_nm,
            spectra_df=spectra_df,
            chl_fraction=chl_fraction,
            spm_fraction=spm_fraction,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("620 nm PC Trough Depth", f"{unmix['phycocyanin_620_trough_depth']:.5f}")
        m2.metric("665 nm CR Depth", f"{unmix['chl_665_continuum_removed_depth']:.4f}")
        m3.metric("Unmixing RMSE", f"{unmix['unmixing_rmse']:.6f}")
        m4.metric("Backend", unmix["backend"])

        col_l, col_r = st.columns([1.3, 1.0])
        with col_l:
            fig_mix = go.Figure()
            fig_mix.add_trace(
                go.Scatter(
                    x=unmix["wavelengths_nm"],
                    y=unmix["mixed_reflectance"],
                    mode="lines",
                    name="Mixed Target Spectrum",
                    line=dict(color=NAVY, width=2.8),
                )
            )
            fig_mix.add_trace(
                go.Scatter(
                    x=unmix["wavelengths_nm"],
                    y=unmix["reconstructed_reflectance"],
                    mode="lines",
                    name="NNLS Reconstructed Spectrum",
                    line=dict(color=AMBER, width=2.2, dash="dash"),
                )
            )
            fig_mix.add_vrect(
                x0=600,
                x1=650,
                fillcolor=TEAL,
                opacity=0.12,
                line_width=0,
                annotation_text="620 nm PC window",
                annotation_position="top left",
            )
            fig_mix.update_layout(
                title="Mixed vs. NNLS Reconstructed Hyperspectral Curve",
                xaxis_title="Wavelength (nm)",
                yaxis_title="Reflectance",
                height=390,
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_mix, width="stretch")

        with col_r:
            frac_rows = []
            for name in unmix["endmember_names"]:
                frac_rows.append(
                    {
                        "endmember": name,
                        "true_fraction": unmix["true_fractions"][name],
                        "nnls_fraction": unmix["estimated_fractions"][name],
                    }
                )
            frac_df = pd.DataFrame(frac_rows)
            fig_frac = go.Figure()
            fig_frac.add_trace(
                go.Bar(
                    name="True Fraction",
                    x=frac_df["endmember"],
                    y=frac_df["true_fraction"],
                    marker_color=NAVY,
                )
            )
            fig_frac.add_trace(
                go.Bar(
                    name="NNLS Estimated",
                    x=frac_df["endmember"],
                    y=frac_df["nnls_fraction"],
                    marker_color=TEAL,
                )
            )
            fig_frac.update_layout(
                barmode="group",
                title="Endmember Fractions: True vs. NNLS Unmixed",
                xaxis_title="Endmember",
                yaxis_title="Fraction",
                yaxis_range=[0, 1.05],
                height=390,
                legend=dict(orientation="h", y=-0.2),
            )
            st.plotly_chart(fig_frac, width="stretch")

        with st.expander("Continuum-Removed 640–700 nm Chlorophyll-a Window", expanded=False):
            cw_df = unmix["continuum_window_df"]
            fig_cr = go.Figure()
            fig_cr.add_trace(
                go.Scatter(
                    x=cw_df["wavelength_nm"],
                    y=cw_df["continuum_removed"],
                    mode="lines+markers",
                    name="Continuum-Removed Reflectance",
                    line=dict(color=FOREST, width=2.2),
                )
            )
            fig_cr.add_hline(y=1.0, line_dash="dash", line_color="#64748B")
            fig_cr.update_layout(
                title="Continuum-Removed Absorption Feature (640–700 nm)",
                xaxis_title="Wavelength (nm)",
                yaxis_title="CR Reflectance (dimensionless)",
                height=300,
            )
            st.plotly_chart(fig_cr, width="stretch")
            st.dataframe(cw_df, hide_index=True, width="stretch")

        render_df_download(frac_df, "ch10_nnls_unmixing_fractions.csv", key="ch10_r2_dl")
        render_code_alignment(
            "geowater.ch10_water_quality",
            """
from geowater.ch10_water_quality import unmix_hyperspectral_phycocyanin

res = unmix_hyperspectral_phycocyanin(chl_fraction=0.50, spm_fraction=0.30)
print("620 nm PC trough:", res["phycocyanin_620_trough_depth"])
print("Estimated fractions:", res["estimated_fractions"])
print("RMSE:", res["unmixing_rmse"])
            """,
            key="ch10_r2",
        )

    # ------------------------------------------------------------------
    # Recipe 10.3
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Recipe 10.3: SCADA Sonde Calibration, Intake Alerts & SAR Spill Discrimination")
        n_samples = st.slider(
            "Satellite–Sonde Matchup Count",
            min_value=30,
            max_value=120,
            value=60,
            step=10,
            key="ch10_r3_samples",
        )
        res = _cached_sonde_spill(n_samples=n_samples, seed=42)
        cal = res["calibration_metrics"]
        alerts_df = res["alerts_df"]
        spill_df = res["spill_screening_df"]
        summary = res["spill_summary"]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Chl-a 5-Fold CV R²", f"{cal['chla_cv_r2']:.3f}", f"RMSE {cal['chla_cv_rmse_ug_l']:.2f} µg/L")
        s2.metric("Turbidity CV R²", f"{cal['turbidity_cv_r2']:.3f}", f"RMSE {cal['turbidity_cv_rmse_ntu']:.2f} NTU")
        s3.metric("Intake Alerts (Yr)", f"{summary['critical_intake_alerts']} Critical", f"{summary['watch_alerts']} Watch +2σ")
        s4.metric("Spill Rule Accuracy", f"{summary['accuracy'] * 100:.1f}%", f"{summary['hydrocarbon_detected']} slicks / {summary['algal_scum_detected']} scums")

        # Seasonal alert timeline with Watch / Critical bands
        fig_alert = make_subplots(specs=[[{"secondary_y": True}]])
        fig_alert.add_hrect(y0=15, y1=25, fillcolor=AMBER, opacity=0.12, line_width=0, annotation_text="Watch Band", annotation_position="top left")
        fig_alert.add_hrect(y0=25, y1=max(float(alerts_df["est_chla_ug_l"].max()) + 6.0, 35.0), fillcolor=CRIMSON, opacity=0.10, line_width=0, annotation_text="Critical Intake Band", annotation_position="top left")

        status_color = {
            "Normal": FOREST,
            "Watch +2sigma": AMBER,
            "Critical Intake Alert": CRIMSON,
        }
        fig_alert.add_trace(
            go.Scatter(
                x=alerts_df["date"],
                y=alerts_df["est_chla_ug_l"],
                mode="lines+markers",
                name="Estimated Chl-a (µg/L)",
                line=dict(color=NAVY, width=2.2),
                marker=dict(size=8, color=[status_color.get(s, TEAL) for s in alerts_df["alert_status"]]),
            ),
            secondary_y=False,
        )
        fig_alert.add_trace(
            go.Scatter(
                x=alerts_df["date"],
                y=alerts_df["est_turbidity_ntu"],
                mode="lines",
                name="Estimated Turbidity (NTU)",
                line=dict(color=TEAL, width=2.0, dash="dash"),
            ),
            secondary_y=True,
        )
        fig_alert.update_layout(
            title="Clearwater Reservoir Seasonal Chl-a & Turbidity Alert Timeline",
            xaxis_title="Observation Date",
            height=400,
            legend=dict(orientation="h", y=-0.2),
        )
        fig_alert.update_yaxes(title_text="Chlorophyll-a (µg/L)", secondary_y=False)
        fig_alert.update_yaxes(title_text="Turbidity (NTU)", secondary_y=True)
        st.plotly_chart(fig_alert, width="stretch")

        col_sp1, col_sp2 = st.columns([1.25, 1.0])
        with col_sp1:
            fig_spill = px.scatter(
                spill_df,
                x="sar_vv_db",
                y="ndci",
                color="predicted_class",
                symbol="true_class",
                hover_data=["patch_id", "correct"],
                color_discrete_map={
                    "Hydrocarbon Slick": CRIMSON,
                    "Algal Scum": FOREST,
                    "Open Water": NAVY,
                    "Ambiguous / Mixed": AMBER,
                },
                title="2D SAR VV (dB) vs. Optical NDCI: Spill vs. Algal Scum Screening",
                labels={"sar_vv_db": "Sentinel-1 VV Backscatter (dB)", "ndci": "Sentinel-2 NDCI"},
                height=390,
            )
            fig_spill.add_vline(x=-18.5, line_dash="dash", line_color=CRIMSON, annotation_text="SAR -18.5 dB")
            fig_spill.add_hline(y=0.12, line_dash="dash", line_color=FOREST, annotation_text="NDCI 0.12")
            st.plotly_chart(fig_spill, width="stretch")

        with col_sp2:
            matchups = res["matchups_df"]
            fig_cal = px.scatter(
                matchups,
                x="sonde_chla_ug_l",
                y="pred_chla_ug_l",
                title="5-Fold CV Sonde Chlorophyll-a Calibration",
                labels={"sonde_chla_ug_l": "Observed Sonde Chl-a (µg/L)", "pred_chla_ug_l": "CV Predicted Chl-a (µg/L)"},
                color_discrete_sequence=[TEAL],
                height=390,
            )
            lim = [0, float(max(matchups["sonde_chla_ug_l"].max(), matchups["pred_chla_ug_l"].max())) + 3]
            fig_cal.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="1:1 Line", line=dict(color=NAVY, dash="dot")))
            st.plotly_chart(fig_cal, width="stretch")

        with st.expander("View Alert Log & Spill Patch Tables", expanded=False):
            st.dataframe(alerts_df, hide_index=True, width="stretch")
            render_df_download(alerts_df, "ch10_intake_alerts.csv", label="Download Alerts CSV", key="ch10_r3_dl1")
            st.dataframe(spill_df, hide_index=True, width="stretch")
            render_df_download(spill_df, "ch10_spill_screening.csv", label="Download Spill Screening CSV", key="ch10_r3_dl2")

        render_code_alignment(
            "geowater.ch10_water_quality",
            """
from geowater.ch10_water_quality import calibrate_sonde_and_screen_spill

out = calibrate_sonde_and_screen_spill(n_samples=60, seed=42)
print(out["calibration_metrics"])
print(out["spill_summary"])
            """,
            key="ch10_r3",
        )


def render_ch11() -> None:
    """Render Chapter 11: Groundwater Potential, Recharge & Subsidence."""
    render_chapter_banner(
        chapter_num=11,
        part="Part IV: Source Water, Groundwater & Water Quality",
        title="Groundwater Potential, Recharge & Subsidence",
        subtitle="Basin-grouped ML groundwater potential zonation, GRACE-GLDAS aquifer depletion trends, and InSAR pipe differential-settlement screening.",
        story=(
            "To diversify RRWWA's drought supply portfolio without destabilizing alluvial clay layers, "
            "Elena Vasquez and Priya Nair screen high-yield borehole zones using spatial cross-validation, "
            "track long-term storage deficits with GRACE mass anomalies, and inspect trunk water mains "
            "crossing steep InSAR subsidence bowl flanks."
        ),
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Recipe 11.1: GWPZ Classification (RF vs. SVM)",
            "Recipe 11.2: GRACE-GLDAS Depletion & Trend",
            "Recipe 11.3: InSAR Subsidence & Pipe Stress",
        ]
    )

    # ------------------------------------------------------------------
    # Recipe 11.1
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Recipe 11.1: Groundwater Potential Zonation — Random Forest vs. Calibrated RBF-SVM")
        render_formula_box(
            "Spatial Group Validation & 5-Class Potential Binning",
            r"P(\text{high\_yield}=1 \mid \mathbf{x}_i) \in [0, 1], \qquad "
            r"\mathrm{ROC\text{-}AUC} = \int_0^1 \mathrm{TPR}(\mathrm{FPR}^{-1}(u))\,du",
            "Evaluating with StratifiedGroupKFold(basin_id) prevents spatial leakage across neighboring boreholes.",
        )

        gwpz = _cached_gwpz_models(seed=42)
        rf_res = gwpz["models"]["Random Forest"]
        svm_res = gwpz["models"]["RBF SVM"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Best Model", gwpz["best_model"])
        k2.metric("RF ROC-AUC", f"{rf_res['roc_auc']:.3f}", f"PR-AUC {rf_res['pr_auc']:.3f}")
        k3.metric("SVM ROC-AUC", f"{svm_res['roc_auc']:.3f}", f"PR-AUC {svm_res['pr_auc']:.3f}")
        k4.metric("Boreholes (Train / Test)", f"{gwpz['n_train']} / {gwpz['n_test']}", f"Held-out: {', '.join(gwpz['test_basins'])}")
        st.caption(f"Split strategy: **{gwpz['split_strategy']}**")

        c1, c2 = st.columns(2)
        with c1:
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=rf_res["fpr"], y=rf_res["tpr"], mode="lines", name=f"Random Forest (AUC={rf_res['roc_auc']:.3f})", line=dict(color=NAVY, width=2.5)))
            fig_roc.add_trace(go.Scatter(x=svm_res["fpr"], y=svm_res["tpr"], mode="lines", name=f"Calibrated RBF-SVM (AUC={svm_res['roc_auc']:.3f})", line=dict(color=TEAL, width=2.5, dash="dash")))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#94A3B8", dash="dot")))
            fig_roc.update_layout(title="ROC Curves (Held-Out Basins)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_roc, width="stretch")

        with c2:
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=rf_res["recall_curve"], y=rf_res["precision_curve"], mode="lines", name=f"Random Forest (AP={rf_res['pr_auc']:.3f})", line=dict(color=NAVY, width=2.5)))
            fig_pr.add_trace(go.Scatter(x=svm_res["recall_curve"], y=svm_res["precision_curve"], mode="lines", name=f"Calibrated RBF-SVM (AP={svm_res['pr_auc']:.3f})", line=dict(color=TEAL, width=2.5, dash="dash")))
            fig_pr.update_layout(title="Precision–Recall Curves", xaxis_title="Recall", yaxis_title="Precision", height=360, legend=dict(orientation="h", y=-0.22))
            st.plotly_chart(fig_pr, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            fi = gwpz["feature_importances"].sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi,
                x="importance",
                y="feature",
                orientation="h",
                title="Random Forest Hydrogeologic Feature Importances",
                color="importance",
                color_continuous_scale=[[0, TEAL], [1, NAVY]],
                height=350,
            )
            fig_fi.update_layout(coloraxis_showscale=False, xaxis_title="Gini Importance", yaxis_title="")
            st.plotly_chart(fig_fi, width="stretch")

        with c4:
            gc = gwpz["gwpz_counts"]
            fig_gc = go.Figure()
            fig_gc.add_trace(go.Bar(name="Random Forest", x=gc["gwpz_class"], y=gc["rf_count"], marker_color=NAVY))
            fig_gc.add_trace(go.Bar(name="RBF-SVM", x=gc["gwpz_class"], y=gc["svm_count"], marker_color=TEAL))
            fig_gc.update_layout(
                barmode="group",
                title="5-Class Groundwater Potential Distribution (OOF Boreholes)",
                xaxis_title="GWPZ Class",
                yaxis_title="Number of Boreholes",
                height=350,
                legend=dict(orientation="h", y=-0.22),
            )
            st.plotly_chart(fig_gc, width="stretch")

        st.dataframe(gwpz["metrics_df"], hide_index=True, width="stretch")
        render_df_download(gwpz["predictions_df"], "ch11_gwpz_predictions.csv", label="Download Borehole GWPZ Predictions (CSV)", key="ch11_r1_dl")

        render_code_alignment(
            "geowater.ch11_groundwater",
            """
from geowater.ch11_groundwater import train_gwpz_classifiers

gwpz = train_gwpz_classifiers(seed=42)
print(gwpz["split_strategy"])
print(gwpz["metrics_df"])
print(gwpz["gwpz_counts"])
            """,
            key="ch11_r1",
        )

    # ------------------------------------------------------------------
    # Recipe 11.2
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Recipe 11.2: GRACE-GLDAS Aquifer Depletion & Mann-Kendall Trend Test")
        render_formula_box(
            "Water-Storage Disaggregation Equation",
            r"\Delta \mathrm{GWS} = \Delta \mathrm{TWS}_{\mathrm{GRACE}} - \Delta \mathrm{SM}_{\mathrm{GLDAS}} - \Delta \mathrm{SWE}_{\mathrm{GLDAS}}",
            "Subtracting modeled soil moisture and snow water equivalent isolates deep confined/unconfined aquifer storage trends.",
        )

        drought_start_month = st.slider(
            "Drought Intensification Start Month (0-indexed out of 96)",
            min_value=18,
            max_value=78,
            value=52,
            step=2,
            key="ch11_r2_drought",
        )
        grace = analyze_grace_groundwater_depletion(n_months=96, drought_start_month=drought_start_month, seed=42)
        ts_df = grace["timeseries_df"]

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Secular GWS Rate", f"{grace['secular_rate_cm_yr']:.2f} cm/yr", f"{grace['annual_storage_change_mm3']:.1f} Mm³/yr")
        g2.metric("Theil–Sen Slope", f"{grace['sens_slope_cm_yr']:.2f} cm/yr", f"Pre: {grace['pre_drought_rate_cm_yr']:.2f} | Drought: {grace['drought_rate_cm_yr']:.2f}")
        g3.metric("Mann–Kendall τ", f"{grace['mann_kendall_tau']:.3f}", f"p = {grace['mann_kendall_p']:.2e}")
        g4.metric("Cumulative Deficit", f"{grace['cumulative_deficit_cm']:.1f} cm", grace["trend_direction"])

        fig_grace = go.Figure()
        fig_grace.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["tws_cm"], mode="lines", name="ΔTWS (GRACE Total)", line=dict(color="#94A3B8", width=1.8)))
        fig_grace.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["sm_cm"], mode="lines", name="ΔSM (Soil Moisture)", line=dict(color=AMBER, width=1.6, dash="dot")))
        fig_grace.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["swe_cm"], mode="lines", name="ΔSWE (Snow)", line=dict(color=TEAL, width=1.4, dash="dash")))
        fig_grace.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["gws_cm"], mode="lines", name="ΔGWS (Residual Groundwater)", line=dict(color=NAVY, width=2.8)))
        fig_grace.add_trace(go.Scatter(x=ts_df["date"], y=ts_df["gws_linear_fit_cm"], mode="lines", name="OLS Secular Trend", line=dict(color=CRIMSON, width=2.0, dash="dashdot")))

        drought_dt = ts_df.loc[ts_df["month_idx"] == grace["drought_start_month"], "date"].iloc[0]
        fig_grace.add_vline(x=drought_dt, line_dash="dash", line_color=CRIMSON)
        fig_grace.add_annotation(x=drought_dt, y=float(ts_df["tws_cm"].max()), text=f"Drought onset ({grace['drought_start_date']})", showarrow=False, yshift=10, font=dict(color=CRIMSON, size=11))
        fig_grace.update_layout(
            title="Monthly GRACE-GLDAS Water Storage Decomposition (cm Equivalent Water Thickness)",
            xaxis_title="Month",
            yaxis_title="Storage Anomaly (cm)",
            height=430,
            legend=dict(orientation="h", y=-0.2),
        )
        st.plotly_chart(fig_grace, width="stretch")

        fig_def = go.Figure()
        fig_def.add_trace(
            go.Scatter(
                x=ts_df["date"],
                y=ts_df["cumulative_deficit_cm"],
                fill="tozeroy",
                fillcolor="rgba(192, 57, 43, 0.16)",
                line=dict(color=CRIMSON, width=2.2),
                name="Cumulative Recharge Deficit",
            )
        )
        fig_def.update_layout(
            title="Cumulative Groundwater Recharge Deficit (cm-months)",
            xaxis_title="Month",
            yaxis_title="Cumulative Deficit (cm)",
            height=290,
        )
        st.plotly_chart(fig_def, width="stretch")

        render_df_download(ts_df, "ch11_grace_gws_timeseries.csv", key="ch11_r2_dl")
        render_code_alignment(
            "geowater.ch11_groundwater",
            f"""
from geowater.ch11_groundwater import analyze_grace_groundwater_depletion

res = analyze_grace_groundwater_depletion(n_months=96, drought_start_month={drought_start_month}, seed=42)
print(res["summary"])
            """,
            key="ch11_r2",
        )

    # ------------------------------------------------------------------
    # Recipe 11.3
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Recipe 11.3: InSAR Land Subsidence & Trunk Pipe Differential-Settlement Screening")
        max_rate_mm_yr = st.slider(
            "Peak Center Subsidence Rate (mm/yr, negative = sinking)",
            min_value=-60.0,
            max_value=-8.0,
            value=-28.0,
            step=2.0,
            key="ch11_r3_rate",
        )
        insar = screen_insar_subsidence_pipe_stress(max_rate_mm_yr=max_rate_mm_yr, seed=42)
        summ = insar["summary"]
        pipes_df = insar["pipes_df"]
        flagged_df = insar["flagged_pipes_df"]

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Peak Subsidence", f"{summ['peak_subsidence_mm_yr']:.1f} mm/yr", f"{summ['peak_10yr_settlement_mm']:.0f} mm / 10 yr")
        i2.metric("Max Tilt Gradient", f"{summ['max_tilt_mm_m_yr']:.4f}", f"Threshold: {summ['tilt_threshold_mm_m_yr']:.4f} mm/m/yr")
        i3.metric("Flagged Trunk Mains", f"{summ['flagged_pipe_count']} / {summ['total_pipes']}", f"{summ['flagged_pipe_pct']:.1f}% of mains")
        i4.metric("Critical / Length", f"{summ['critical_pipe_count']} Critical", f"{summ['total_flagged_length_km']:.2f} km flagged")

        ch_l, ch_r = st.columns(2)
        with ch_l:
            fig_vel = go.Figure(
                data=go.Heatmap(
                    x=insar["x_m"],
                    y=insar["y_m"],
                    z=insar["velocity_mm_yr"],
                    colorscale="RdBu",
                    zmid=0.0,
                    colorbar=dict(title="mm/yr"),
                )
            )
            for _, row in pipes_df.iterrows():
                col_line = CRIMSON if row["joint_strain_flag"] else "rgba(255,255,255,0.75)"
                w_line = 2.6 if row["joint_strain_flag"] else 1.2
                fig_vel.add_trace(
                    go.Scatter(
                        x=[row["x0_m"], row["x1_m"]],
                        y=[row["y0_m"], row["y1_m"]],
                        mode="lines",
                        line=dict(color=col_line, width=w_line),
                        showlegend=False,
                        hovertext=f"{row['pipe_id']} ({row['risk_tier']}) | max tilt {row['max_tilt_mm_m_yr']:.4f}",
                        hoverinfo="text",
                    )
                )
            fig_vel.update_layout(
                title="InSAR Vertical Velocity Bowl (mm/yr) & Trunk Mains",
                xaxis_title="Easting (m)",
                yaxis_title="Northing (m)",
                height=420,
            )
            st.plotly_chart(fig_vel, width="stretch")

        with ch_r:
            fig_tilt = go.Figure(
                data=go.Heatmap(
                    x=insar["x_m"],
                    y=insar["y_m"],
                    z=insar["tilt_mm_m_yr"],
                    colorscale="Inferno",
                    colorbar=dict(title="mm/m/yr"),
                )
            )
            for _, row in flagged_df.iterrows():
                fig_tilt.add_trace(
                    go.Scatter(
                        x=[row["x0_m"], row["x1_m"]],
                        y=[row["y0_m"], row["y1_m"]],
                        mode="lines",
                        line=dict(color="#00FFFF", width=2.8),
                        showlegend=False,
                        hovertext=f"FLAGGED {row['pipe_id']} ({row['material']}, {row['diameter_mm']} mm)",
                        hoverinfo="text",
                    )
                )
            fig_tilt.update_layout(
                title="Differential Tilt Gradient Magnitude |∇v| (mm/m/yr)",
                xaxis_title="Easting (m)",
                yaxis_title="Northing (m)",
                height=420,
            )
            st.plotly_chart(fig_tilt, width="stretch")

        st.markdown("#### Flagged High-Strain Pipe Segments")
        if len(flagged_df) > 0:
            st.dataframe(flagged_df, hide_index=True, width="stretch")
        else:
            st.info("No trunk mains exceed the tilt screening threshold at this subsidence rate.")
        with st.expander("View All 28 Trunk Water Mains", expanded=False):
            st.dataframe(pipes_df, hide_index=True, width="stretch")

        render_df_download(pipes_df, "ch11_insar_pipe_screening.csv", label="Download Pipe Screening Table (CSV)", key="ch11_r3_dl")
        render_code_alignment(
            "geowater.ch11_groundwater",
            f"""
from geowater.ch11_groundwater import screen_insar_subsidence_pipe_stress

insar = screen_insar_subsidence_pipe_stress(max_rate_mm_yr={max_rate_mm_yr}, seed=42)
print(insar["summary"])
print(insar["flagged_pipes_df"][["pipe_id", "material", "max_tilt_mm_m_yr", "risk_tier"]])
            """,
            key="ch11_r3",
        )
