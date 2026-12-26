"""Chapter 7: Imperviousness, Land-Use Change & Inflow/Infiltration (I&I).

Provides multi-year Dynamic World built-up probability trajectories, sewershed
impervious surface area (ISA) expansion regression against wet-weather peaking
factors, DuckDB SQL reconciliation of tax-assessor vs. satellite building
footprints, and 48-hour RDII hydrograph decomposition.
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy import stats

from geowater.datasets import make_sewersheds


def make_dynamic_world_trajectory(
    years: list[int] | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Build an annual 2018-2025 Dynamic World built-up probability series for RRWWA.

    Parameters
    ----------
    years : list[int] or None, default=None
        Years to generate. Defaults to ``[2018, 2019, ..., 2025]``.
    seed : int, default=42
        Random seed controlling inter-annual probability variation.

    Returns
    -------
    pd.DataFrame
        Long-format table with columns ``sewershed_id``, ``name``, ``year``,
        ``built_prob``, ``isa_est_pct``, ``green_prob``, and ``ndbi_proxy``.
    """
    if years is None:
        years = list(range(2018, 2026))
    rng = np.random.default_rng(seed)
    sewersheds = make_sewersheds(seed=seed)

    y_min, y_max = float(min(years)), float(max(years))
    span = max(y_max - y_min, 1.0)
    rows: list[dict[str, Any]] = []

    for _, row in sewersheds.iterrows():
        isa0 = float(row["isa_2018_pct"])
        isa1 = float(row["isa_2025_pct"])
        for yr in years:
            frac = (float(yr) - y_min) / span
            # Slightly convex growth curve reflecting suburban build-out momentum
            curve = frac**1.08
            noise = 0.0 if yr in (years[0], years[-1]) else float(rng.normal(0.0, 0.55))
            isa_est = float(np.clip(isa0 + (isa1 - isa0) * curve + noise, 2.0, 96.0))
            built_prob = float(np.clip(isa_est / 100.0 + rng.normal(0.0, 0.012), 0.02, 0.98))
            green_prob = float(np.clip((1.0 - built_prob) * 0.72 + rng.normal(0.0, 0.01), 0.01, 0.92))
            ndbi_proxy = float(np.clip(-0.28 + 0.58 * built_prob + rng.normal(0.0, 0.015), -0.45, 0.45))
            rows.append(
                {
                    "sewershed_id": row["sewershed_id"],
                    "name": row["name"],
                    "year": int(yr),
                    "built_prob": round(built_prob, 4),
                    "isa_est_pct": round(isa_est, 2),
                    "green_prob": round(green_prob, 4),
                    "ndbi_proxy": round(ndbi_proxy, 4),
                }
            )
    return pd.DataFrame(rows)


def compute_sewershed_isa_change(
    sewersheds_df: pd.DataFrame | None = None,
    change_thresh_pct: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Quantify 7-year ISA expansion and regress it against wet-weather peaking factor.

    Fits an ordinary least squares (OLS) model:
    ``peaking_factor ~ intercept + b1 * isa_delta_pct + b2 * mean_pipe_age_yr``.

    Parameters
    ----------
    sewersheds_df : pd.DataFrame or None, default=None
        Sewershed metrics table from :func:`make_sewersheds`.
    change_thresh_pct : float, default=10.0
        Percentage-point ISA expansion threshold flagging high-growth sewersheds.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        ``(ranked_df, summary_dict)`` with growth flags, OLS predictions, R^2,
        slope coefficients, and Pearson correlation statistics.
    """
    df = make_sewersheds() if sewersheds_df is None else sewersheds_df.copy()
    df["isa_delta_pct"] = (df["isa_2025_pct"] - df["isa_2018_pct"]).round(2)
    df["rel_growth_pct"] = (100.0 * df["isa_delta_pct"] / df["isa_2018_pct"].clip(lower=0.1)).round(1)
    df["annualized_pp_yr"] = (df["isa_delta_pct"] / 7.0).round(2)
    df["high_growth_flag"] = df["isa_delta_pct"] >= change_thresh_pct

    # OLS: peaking_factor = b0 + b1 * isa_delta_pct + b2 * mean_pipe_age_yr
    X = np.column_stack(
        [
            np.ones(len(df)),
            df["isa_delta_pct"].to_numpy(dtype=float),
            df["mean_pipe_age_yr"].to_numpy(dtype=float),
        ]
    )
    y = df["peaking_factor"].to_numpy(dtype=float)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat = X @ beta
    resid = y - y_hat
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    n, k = len(df), 2
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(n - k - 1, 1)
    rmse = float(np.sqrt(np.mean(resid**2)))

    df["pred_peaking_factor"] = np.round(y_hat, 3)
    df["peaking_residual"] = np.round(resid, 3)

    ranked_df = df.sort_values("isa_delta_pct", ascending=False).reset_index(drop=True)
    ranked_df["growth_rank"] = np.arange(1, len(ranked_df) + 1)

    r_isa, p_isa = stats.pearsonr(df["isa_delta_pct"], df["peaking_factor"])
    r_age, p_age = stats.pearsonr(df["mean_pipe_age_yr"], df["peaking_factor"])
    high_growth = ranked_df.loc[ranked_df["high_growth_flag"], "sewershed_id"].tolist()

    summary: dict[str, Any] = {
        "n_sewersheds": int(n),
        "change_thresh_pct": float(change_thresh_pct),
        "high_growth_count": len(high_growth),
        "high_growth_sewersheds": high_growth,
        "mean_isa_delta_pct": round(float(df["isa_delta_pct"].mean()), 2),
        "max_isa_delta_pct": round(float(df["isa_delta_pct"].max()), 2),
        "ols_intercept": round(float(beta[0]), 4),
        "slope_isa_delta": round(float(beta[1]), 4),
        "slope_pipe_age": round(float(beta[2]), 4),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj_r2), 4),
        "rmse": round(rmse, 4),
        "pearson_r_isa": round(float(r_isa), 4),
        "pearson_p_isa": round(float(p_isa), 4),
        "pearson_r_age": round(float(r_age), 4),
        "pearson_p_age": round(float(p_age), 4),
    }
    return ranked_df, summary


def reconcile_building_imperviousness(
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconcile stale tax-assessor impervious totals against satellite footprints using DuckDB.

    Generates 60 commercial, industrial, and residential parcels, executes a
    DuckDB SQL reconciliation query, surfaces unpermitted expansions, and
    estimates recoverable annual stormwater utility fees.

    Parameters
    ----------
    seed : int, default=42
        Random seed for deterministic parcel synthesis.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        ``(reconciled_df, summary_dict)`` with per-parcel SQL variances and
        aggregate revenue recovery estimates.
    """
    rng = np.random.default_rng(seed)
    n_parcels = 60
    eru_m2 = 250.0  # 1 Equivalent Residential Unit = 250 m^2 impervious area
    annual_fee_per_eru = 114.0  # USD/yr

    land_uses = rng.choice(["Residential", "Commercial", "Industrial"], size=n_parcels, p=[0.45, 0.35, 0.20])
    sewersheds = rng.choice([f"SW-{i}" for i in range(1, 9)], size=n_parcels)

    assessor_isa = np.where(
        land_uses == "Residential",
        rng.uniform(180, 460, n_parcels),
        np.where(land_uses == "Commercial", rng.uniform(950, 4800, n_parcels), rng.uniform(2200, 9500, n_parcels)),
    )
    # ~35% of parcels have unpermitted additions/paving expansions
    has_expansion = rng.random(n_parcels) < 0.35
    expansion_m2 = np.where(
        has_expansion,
        assessor_isa * rng.uniform(0.14, 0.52, n_parcels),
        assessor_isa * rng.normal(0.01, 0.03, n_parcels),
    )
    satellite_total = np.clip(assessor_isa + expansion_m2, 80.0, None)
    bldg_share = rng.uniform(0.55, 0.78, n_parcels)
    raw_parcels = pd.DataFrame(
        {
            "parcel_id": [f"PCL-{i+1:04d}" for i in range(n_parcels)],
            "sewershed_id": sewersheds,
            "land_use": land_uses,
            "assessor_isa_m2": np.round(assessor_isa, 1),
            "satellite_bldg_m2": np.round(satellite_total * bldg_share, 1),
            "satellite_paving_m2": np.round(satellite_total * (1.0 - bldg_share), 1),
        }
    )

    con = duckdb.connect(":memory:")
    try:
        con.register("raw_parcels", raw_parcels)
        sql = f"""
        SELECT
            parcel_id,
            sewershed_id,
            land_use,
            assessor_isa_m2,
            satellite_bldg_m2,
            satellite_paving_m2,
            ROUND(satellite_bldg_m2 + satellite_paving_m2, 1) AS satellite_total_isa_m2,
            ROUND((satellite_bldg_m2 + satellite_paving_m2) - assessor_isa_m2, 1) AS delta_m2,
            ROUND(100.0 * ((satellite_bldg_m2 + satellite_paving_m2) - assessor_isa_m2) / NULLIF(assessor_isa_m2, 0), 2) AS delta_pct,
            CASE
                WHEN ((satellite_bldg_m2 + satellite_paving_m2) - assessor_isa_m2) >= 75.0
                     AND ((satellite_bldg_m2 + satellite_paving_m2) - assessor_isa_m2) / NULLIF(assessor_isa_m2, 0) >= 0.12
                THEN TRUE ELSE FALSE
            END AS unpermitted_expansion,
            ROUND(GREATEST((satellite_bldg_m2 + satellite_paving_m2) - assessor_isa_m2, 0.0) / {eru_m2}, 2) AS eru_delta,
            ROUND(GREATEST((satellite_bldg_m2 + satellite_paving_m2) - assessor_isa_m2, 0.0) / {eru_m2} * {annual_fee_per_eru}, 2) AS annual_fee_recovery_usd
        FROM raw_parcels
        ORDER BY delta_m2 DESC
        """
        reconciled_df = con.execute(sql).df()

        by_class_sql = """
        SELECT
            land_use,
            COUNT(*) AS parcels,
            SUM(CASE WHEN unpermitted_expansion THEN 1 ELSE 0 END) AS flagged_parcels,
            ROUND(SUM(delta_m2), 1) AS net_delta_m2,
            ROUND(SUM(annual_fee_recovery_usd), 2) AS fee_recovery_usd
        FROM reconciled
        GROUP BY land_use
        ORDER BY fee_recovery_usd DESC
        """
        con.register("reconciled", reconciled_df)
        by_class_df = con.execute(by_class_sql).df()
    finally:
        con.close()

    flagged = reconciled_df[reconciled_df["unpermitted_expansion"]]
    summary: dict[str, Any] = {
        "n_parcels": int(len(reconciled_df)),
        "flagged_unpermitted_count": int(len(flagged)),
        "flagged_pct": round(100.0 * len(flagged) / max(len(reconciled_df), 1), 1),
        "total_assessor_isa_m2": round(float(reconciled_df["assessor_isa_m2"].sum()), 1),
        "total_satellite_isa_m2": round(float(reconciled_df["satellite_total_isa_m2"].sum()), 1),
        "total_unbilled_expansion_m2": round(float(flagged["delta_m2"].sum()), 1),
        "total_annual_fee_recovery_usd": round(float(reconciled_df["annual_fee_recovery_usd"].sum()), 2),
        "flagged_fee_recovery_usd": round(float(flagged["annual_fee_recovery_usd"].sum()), 2),
        "eru_size_m2": eru_m2,
        "annual_fee_per_eru_usd": annual_fee_per_eru,
        "by_land_use": by_class_df.to_dict(orient="records"),
    }
    return reconciled_df, summary


def decompose_rdii_hydrograph(
    storm_mm_hr: np.ndarray | list[float] | None = None,
    isa_pct: float = 42.0,
    pipe_age_yr: float = 45.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Synthesize and decompose a 48-hour sanitary sewer wet-weather RDII hydrograph.

    Separates Dry-Weather Flow (``dwf``), fast-response Direct Inflow (``inflow``),
    slow-recession Groundwater Infiltration (``infiltration``), and total flow
    (``total_flow``). Computes Peaking Factor, RDII volume (MG), R-value (% of
    rainfall volume entering the sewer), and SSES smoke-testing priority.

    Parameters
    ----------
    storm_mm_hr : array-like or None, default=None
        Hourly rainfall hyetograph (length 48) in mm/hr. Generates a representative
        48-hour frontal storm when omitted.
    isa_pct : float, default=42.0
        Sewershed impervious surface area percentage.
    pipe_age_yr : float, default=45.0
        Mean sewer pipe age in years.
    seed : int, default=42
        Random seed for minor SCADA flow-meter noise.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``hydrograph_df``, ``hours``, ``rain_mm_hr``,
        ``dwf``, ``inflow``, ``infiltration``, ``total_flow``, ``peaking_factor``,
        ``total_rdii_mg``, ``inflow_volume_mg``, ``infiltration_volume_mg``,
        ``r_value_pct``, ``total_rain_mm``, and ``sses_priority``.
    """
    rng = np.random.default_rng(seed)
    n_hrs = 48
    hours = np.arange(n_hrs, dtype=float)

    if storm_mm_hr is None:
        rain = (
            12.5 * np.exp(-((hours - 11.0) / 2.2) ** 2)
            + 6.5 * np.exp(-((hours - 16.5) / 3.0) ** 2)
        )
        rain = np.where(rain < 0.25, 0.0, rain)
    else:
        rain = np.asarray(storm_mm_hr, dtype=float)
        if len(rain) != n_hrs:
            rain = np.interp(np.linspace(0, 1, n_hrs), np.linspace(0, 1, len(rain)), rain)
        rain = np.clip(rain, 0.0, None)

    # Representative 800-ha RRWWA sewershed
    sewershed_area_ha = 800.0
    base_dwf = 4.2  # MGD average dry-weather flow
    diurnal = (
        1.0
        + 0.24 * np.sin(2.0 * np.pi * (hours - 7.0) / 24.0)
        + 0.14 * np.sin(4.0 * np.pi * (hours - 17.5) / 24.0)
    )
    dwf = base_dwf * diurnal

    # Fast-response Direct Inflow (unit hydrograph convolution, short tau)
    isa_factor = 0.03 + 0.0022 * float(np.clip(isa_pct, 0.0, 100.0))
    t_uh = np.arange(n_hrs, dtype=float)
    uh_inflow = np.exp(-t_uh / 1.8) * (t_uh >= 0)
    uh_inflow /= max(uh_inflow.sum(), 1e-9)
    inflow = np.convolve(rain, uh_inflow)[:n_hrs] * (isa_factor * 9.5)

    # Slow-recession Groundwater Infiltration (delayed, long recession tail)
    age_factor = 0.04 + 0.0032 * float(np.clip(pipe_age_yr, 5.0, 120.0))
    uh_infil = np.where(t_uh >= 1.0, (t_uh - 0.5) * np.exp(-(t_uh - 0.5) / 8.5), 0.0)
    uh_infil /= max(uh_infil.sum(), 1e-9)
    infiltration = np.convolve(rain, uh_infil)[:n_hrs] * (age_factor * 8.2)

    noise = rng.normal(0.0, 0.04, size=n_hrs)
    total_flow = np.clip(dwf + inflow + infiltration + noise, 0.1, None)
    rdii = inflow + infiltration

    # Integrate MGD over hours -> MG (1 day = 24 hours)
    dwf_vol_mg = float(np.trapezoid(dwf, hours) / 24.0)
    inflow_vol_mg = float(np.trapezoid(inflow, hours) / 24.0)
    infil_vol_mg = float(np.trapezoid(infiltration, hours) / 24.0)
    total_rdii_mg = inflow_vol_mg + infil_vol_mg

    total_rain_mm = float(np.trapezoid(rain, hours))
    # Rainfall volume over 800 ha in million gallons (1 m^3 = 264.172 gal)
    rain_vol_m3 = (total_rain_mm / 1000.0) * (sewershed_area_ha * 10_000.0)
    rain_vol_mg = rain_vol_m3 * 264.172 / 1_000_000.0
    r_value_pct = (100.0 * total_rdii_mg / rain_vol_mg) if rain_vol_mg > 0 else 0.0

    q_peak = float(np.max(total_flow))
    peaking_factor = q_peak / float(np.mean(dwf))

    if r_value_pct >= 8.0 or peaking_factor >= 4.0:
        sses_priority = "High — Immediate Smoke Testing & Manhole Sealing"
    elif r_value_pct >= 4.5 or peaking_factor >= 2.8:
        sses_priority = "Moderate — CCTV Lateral Inspection & Flow Isolation"
    else:
        sses_priority = "Low — Routine Acoustic & Wet-Well Monitoring"

    hydrograph_df = pd.DataFrame(
        {
            "hour": hours.astype(int),
            "rain_mm_hr": np.round(rain, 3),
            "dwf_mgd": np.round(dwf, 3),
            "inflow_mgd": np.round(inflow, 3),
            "infiltration_mgd": np.round(infiltration, 3),
            "rdii_mgd": np.round(rdii, 3),
            "total_flow_mgd": np.round(total_flow, 3),
        }
    )

    return {
        "hydrograph_df": hydrograph_df,
        "hours": hours,
        "rain_mm_hr": np.round(rain, 3),
        "dwf": np.round(dwf, 3),
        "inflow": np.round(inflow, 3),
        "infiltration": np.round(infiltration, 3),
        "total_flow": np.round(total_flow, 3),
        "peaking_factor": round(peaking_factor, 3),
        "q_peak_mgd": round(q_peak, 3),
        "q_dwf_mean_mgd": round(float(np.mean(dwf)), 3),
        "dwf_volume_mg": round(dwf_vol_mg, 3),
        "inflow_volume_mg": round(inflow_vol_mg, 3),
        "infiltration_volume_mg": round(infil_vol_mg, 3),
        "total_rdii_mg": round(total_rdii_mg, 3),
        "total_rain_mm": round(total_rain_mm, 2),
        "r_value_pct": round(r_value_pct, 2),
        "sses_priority": sses_priority,
    }
