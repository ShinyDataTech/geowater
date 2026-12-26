"""Chapter 11: Groundwater Potential, Recharge & Subsidence.

Implements reproducible offline workflows aligned with Part IV, Chapter 11:
- Recipe 11.1: Groundwater potential zonation (Random Forest vs. RBF SVM).
- Recipe 11.2: GRACE-GLDAS aquifer depletion & Mann-Kendall trend test.
- Recipe 11.3: InSAR land subsidence & pipe differential-settlement screening.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from geowater.datasets import make_borehole_inventory

GWPZ_FEATURES: list[str] = [
    "lithology_score",
    "lineament_density",
    "drainage_density",
    "slope_deg",
    "rainfall_mm",
    "twi",
    "soil_permeability",
    "lulc_recharge",
]

GWPZ_CLASS_LABELS: list[str] = [
    "Very Low",
    "Low",
    "Moderate",
    "High",
    "Very High",
]

GWPZ_BINS: list[float] = [0.0, 0.20, 0.40, 0.60, 0.80, 1.01]


def _classify_gwpz(probs: np.ndarray) -> pd.Categorical:
    """Bin groundwater potential probabilities into 5 ordered GWPZ classes."""
    clipped = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return pd.cut(
        clipped,
        bins=GWPZ_BINS,
        labels=GWPZ_CLASS_LABELS,
        right=False,
        include_lowest=True,
    )


def train_gwpz_classifiers(
    wells_df: pd.DataFrame | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Random Forest and RBF SVM for groundwater potential zonation.

    Uses spatial/basin-grouped stratified cross-validation when ``basin_id`` is
    present (with at least 4 distinct basins) and falls back to stratified
    k-fold otherwise. Computes ROC-AUC, PR-AUC, F1, accuracy, confusion
    matrices, Random Forest feature importances, and 5-class GWPZ zonation.

    Parameters
    ----------
    wells_df : pandas.DataFrame or None, optional
        Borehole inventory containing hydrogeologic predictors and binary
        ``high_yield`` labels. Defaults to :func:`make_borehole_inventory`.
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary containing split metadata, per-model metrics and curves,
        ``metrics_df``, ``feature_importances``, ``predictions_df``,
        ``gwpz_counts``, and ``best_model``.
    """
    df = make_borehole_inventory(seed=seed).copy() if wells_df is None else wells_df.copy()
    X = df[GWPZ_FEATURES].to_numpy(dtype=float)
    y = df["high_yield"].to_numpy(dtype=int)

    use_groups = "basin_id" in df.columns and df["basin_id"].nunique() >= 4
    if use_groups:
        groups = df["basin_id"].to_numpy()
        splitter = StratifiedGroupKFold(n_splits=4)
        splits = list(splitter.split(X, y, groups))
        split_strategy = "StratifiedGroupKFold (basin_id, 4 folds)"
        oof_cv = StratifiedGroupKFold(n_splits=4)
    else:
        groups = None
        splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
        split_strategy = "StratifiedKFold (4 folds)"
        oof_cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)

    train_idx, test_idx = splits[0]
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    test_basins = (
        sorted(df.iloc[test_idx]["basin_id"].astype(str).unique().tolist())
        if "basin_id" in df.columns
        else []
    )

    models_spec: dict[str, Any] = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=seed,
        ),
        "RBF SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    CalibratedClassifierCV(
                        SVC(
                            kernel="rbf",
                            C=1.5,
                            gamma="scale",
                            class_weight="balanced",
                            random_state=seed,
                        ),
                        method="sigmoid",
                        cv=3,
                    ),
                ),
            ]
        ),
    }

    model_results: dict[str, dict[str, Any]] = {}
    metrics_rows: list[dict[str, Any]] = []
    oof_probs: dict[str, np.ndarray] = {}

    for name, estimator in models_spec.items():
        estimator.fit(X_train, y_train)
        y_prob = estimator.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        roc_auc = float(roc_auc_score(y_test, y_prob))
        pr_auc = float(average_precision_score(y_test, y_prob))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        acc = float(accuracy_score(y_test, y_pred))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

        # Out-of-fold probabilities across the full borehole inventory
        oof_p = cross_val_predict(
            estimator,
            X,
            y,
            cv=oof_cv,
            groups=groups,
            method="predict_proba",
        )[:, 1]
        oof_probs[name] = oof_p

        model_results[name] = {
            "estimator": estimator,
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "f1": round(f1, 4),
            "accuracy": round(acc, 4),
            "confusion_matrix": cm.tolist(),
            "fpr": fpr,
            "tpr": tpr,
            "precision_curve": prec_curve,
            "recall_curve": rec_curve,
            "y_test": y_test,
            "y_prob": y_prob,
            "y_pred": y_pred,
            "oof_prob": oof_p,
        }
        metrics_rows.append(
            {
                "model": name,
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "f1": round(f1, 4),
                "accuracy": round(acc, 4),
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            }
        )

    rf_est: RandomForestClassifier = model_results["Random Forest"]["estimator"]
    feature_importances = (
        pd.DataFrame(
            {
                "feature": GWPZ_FEATURES,
                "importance": np.round(rf_est.feature_importances_, 4),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    best_model = str(metrics_df.iloc[0]["model"])

    keep_cols = [c for c in ["well_id", "basin_id", "yield_gpm", "high_yield"] if c in df.columns]
    predictions_df = df[keep_cols].copy()
    predictions_df["rf_prob"] = np.round(oof_probs["Random Forest"], 4)
    predictions_df["svm_prob"] = np.round(oof_probs["RBF SVM"], 4)
    predictions_df["rf_gwpz_class"] = _classify_gwpz(oof_probs["Random Forest"]).astype(str)
    predictions_df["svm_gwpz_class"] = _classify_gwpz(oof_probs["RBF SVM"]).astype(str)

    rf_counts = (
        _classify_gwpz(oof_probs["Random Forest"])
        .value_counts()
        .reindex(GWPZ_CLASS_LABELS, fill_value=0)
    )
    svm_counts = (
        _classify_gwpz(oof_probs["RBF SVM"])
        .value_counts()
        .reindex(GWPZ_CLASS_LABELS, fill_value=0)
    )
    n_total = max(len(df), 1)
    gwpz_counts = pd.DataFrame(
        {
            "gwpz_class": GWPZ_CLASS_LABELS,
            "rf_count": rf_counts.to_numpy(dtype=int),
            "rf_pct": np.round(100.0 * rf_counts.to_numpy(dtype=float) / n_total, 1),
            "svm_count": svm_counts.to_numpy(dtype=int),
            "svm_pct": np.round(100.0 * svm_counts.to_numpy(dtype=float) / n_total, 1),
        }
    )

    return {
        "split_strategy": split_strategy,
        "n_wells": int(len(df)),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_basins": test_basins,
        "features": list(GWPZ_FEATURES),
        "models": model_results,
        "metrics_df": metrics_df,
        "feature_importances": feature_importances,
        "best_model": best_model,
        "predictions_df": predictions_df,
        "gwpz_counts": gwpz_counts,
        "class_labels": list(GWPZ_CLASS_LABELS),
    }


def analyze_grace_groundwater_depletion(
    n_months: int = 96,
    drought_start_month: int = 52,
    seed: int = 42,
) -> dict[str, Any]:
    """Disaggregate synthetic GRACE TWS anomalies into groundwater storage trends.

    Computes residual groundwater storage anomaly
    ``gws_cm = tws_cm - sm_cm - swe_cm``, OLS secular depletion rate (cm/yr),
    exact Mann-Kendall monotonic trend statistic and p-value via
    :func:`scipy.stats.kendalltau`, Theil-Sen slope, and cumulative recharge deficit.

    Parameters
    ----------
    n_months : int, default 96
        Number of monthly observations (default 8 years).
    drought_start_month : int, default 52
        Zero-based month index at which sustained drought pumping intensifies.
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``timeseries_df``, trend statistics, drought comparison
        rates, cumulative deficit, and summary KPIs.
    """
    if n_months < 12:
        raise ValueError("n_months must be at least 12.")
    drought_idx = int(np.clip(drought_start_month, 6, n_months - 6))

    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-01", periods=n_months, freq="MS")
    months = np.arange(n_months, dtype=float)
    years = months / 12.0

    # Seasonal hydroclimatic anomalies (cm equivalent water thickness)
    swe_seasonal = 2.8 * np.maximum(0.0, np.cos(2.0 * np.pi * (months - 1.0) / 12.0))
    swe_drought = np.where(months >= drought_idx, 0.72, 1.0)
    swe_cm = swe_seasonal * swe_drought - float(np.mean(swe_seasonal)) + rng.normal(0.0, 0.28, n_months)

    sm_seasonal = 5.4 * np.sin(2.0 * np.pi * (months - 1.2) / 12.0)
    drought_step = np.clip((months - drought_idx) / 18.0, 0.0, 1.0)
    sm_cm = sm_seasonal - 3.6 * drought_step + rng.normal(0.0, 0.55, n_months)

    # Groundwater storage reflects gentle pre-drought decline plus steeper drought overdraft
    gws_trend_true = (
        -0.45 * years
        - 2.45 * np.maximum(0.0, (months - drought_idx) / 12.0)
    )
    gws_seasonal = 1.9 * np.sin(2.0 * np.pi * (months - 2.3) / 12.0)
    gws_true = gws_trend_true + gws_seasonal + rng.normal(0.0, 0.65, n_months)
    gws_true = gws_true - float(np.mean(gws_true[:12]))

    # Total Water Storage observed by GRACE
    tws_cm = gws_true + sm_cm + swe_cm + rng.normal(0.0, 0.45, n_months)

    # Disaggregated residual groundwater storage anomaly
    gws_cm = tws_cm - sm_cm - swe_cm

    # Secular linear rate (cm/yr), Theil-Sen slope, and exact Mann-Kendall test
    lin_res = stats.linregress(years, gws_cm)
    theil_res = stats.theilslopes(gws_cm, years, alpha=0.95)
    tau, p_value = stats.kendalltau(months, gws_cm)

    pre_mask = months < drought_idx
    drought_mask = months >= drought_idx
    pre_rate = float(stats.linregress(years[pre_mask], gws_cm[pre_mask]).slope)
    drought_rate = float(stats.linregress(years[drought_mask], gws_cm[drought_mask]).slope)

    # Baseline-referenced cumulative recharge deficit (relative to initial 12-month mean)
    baseline_cm = float(np.mean(gws_cm[:12]))
    gws_anomaly_rel = gws_cm - baseline_cm
    monthly_deficit_cm = np.minimum(0.0, gws_anomaly_rel)
    cumulative_deficit_cm = float(np.sum(monthly_deficit_cm))
    max_drawdown_cm = float(np.min(gws_anomaly_rel) - np.max(gws_anomaly_rel[:drought_idx]))

    # Rolling 12-month smoothed trend
    linear_fit_cm = lin_res.intercept + lin_res.slope * years
    ts_df = pd.DataFrame(
        {
            "date": dates,
            "month_idx": np.arange(n_months, dtype=int),
            "regime": np.where(drought_mask, "Drought", "Pre-Drought"),
            "tws_cm": np.round(tws_cm, 3),
            "sm_cm": np.round(sm_cm, 3),
            "swe_cm": np.round(swe_cm, 3),
            "gws_cm": np.round(gws_cm, 3),
            "gws_linear_fit_cm": np.round(linear_fit_cm, 3),
            "cumulative_deficit_cm": np.round(np.cumsum(monthly_deficit_cm), 2),
        }
    )

    trend_significant = bool(p_value < 0.05)
    if trend_significant and tau < 0:
        trend_direction = "Significant Depletion"
    elif trend_significant and tau > 0:
        trend_direction = "Significant Recovery"
    else:
        trend_direction = "No Significant Monotonic Trend"

    # Approximate storage change over the 1,850 km^2 RRWWA basin (1 cm = 18.5 Mm^3)
    basin_area_km2 = 1850.0
    annual_storage_change_mm3 = float(lin_res.slope * 0.01 * basin_area_km2)

    return {
        "timeseries_df": ts_df,
        "secular_rate_cm_yr": round(float(lin_res.slope), 4),
        "secular_rate_stderr_cm_yr": round(float(lin_res.stderr), 4),
        "intercept_cm": round(float(lin_res.intercept), 4),
        "r_squared": round(float(lin_res.rvalue**2), 4),
        "sens_slope_cm_yr": round(float(theil_res.slope), 4),
        "sens_ci_low_cm_yr": round(float(theil_res.low_slope), 4),
        "sens_ci_high_cm_yr": round(float(theil_res.high_slope), 4),
        "mann_kendall_tau": round(float(tau), 4),
        "mann_kendall_p": float(p_value),
        "trend_significant": trend_significant,
        "trend_direction": trend_direction,
        "pre_drought_rate_cm_yr": round(pre_rate, 4),
        "drought_rate_cm_yr": round(drought_rate, 4),
        "cumulative_deficit_cm": round(cumulative_deficit_cm, 2),
        "max_drawdown_cm": round(max_drawdown_cm, 2),
        "annual_storage_change_mm3": round(annual_storage_change_mm3, 2),
        "drought_start_month": drought_idx,
        "drought_start_date": str(dates[drought_idx].date()),
        "summary": {
            "n_months": int(n_months),
            "secular_rate_cm_yr": round(float(lin_res.slope), 2),
            "sens_slope_cm_yr": round(float(theil_res.slope), 2),
            "mann_kendall_tau": round(float(tau), 3),
            "mann_kendall_p": float(p_value),
            "cumulative_deficit_cm": round(cumulative_deficit_cm, 1),
            "trend_direction": trend_direction,
        },
    }


def screen_insar_subsidence_pipe_stress(
    nx: int = 60,
    ny: int = 50,
    pixel_m: float = 50.0,
    max_rate_mm_yr: float = -28.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Screen urban trunk water mains for InSAR differential settlement strain.

    Synthesizes an elliptical urban alluvial aquifer subsidence velocity bowl
    (mm/yr), computes the spatial tilt gradient magnitude via
    :func:`numpy.gradient` (mm/m/yr), samples trunk water-main segments crossing
    the bowl, and flags high-strain pipe joints exceeding a screening threshold.

    Parameters
    ----------
    nx : int, default 60
        Number of raster columns.
    ny : int, default 50
        Number of raster rows.
    pixel_m : float, default 50.0
        Pixel spacing in meters.
    max_rate_mm_yr : float, default -28.0
        Peak vertical subsidence rate at the cone center (negative = sinking).
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary containing velocity and tilt grids, coordinate vectors,
        ``pipes_df``, ``flagged_pipes_df``, ``tilt_threshold_mm_m_yr``, and
        ``summary`` KPIs.
    """
    rng = np.random.default_rng(seed)
    x_m = np.arange(nx, dtype=float) * pixel_m
    y_m = np.arange(ny, dtype=float) * pixel_m
    X, Y = np.meshgrid(x_m, y_m)

    width_m = float(x_m[-1]) if nx > 1 else pixel_m
    height_m = float(y_m[-1]) if ny > 1 else pixel_m

    # Primary elliptical groundwater pumping cone + minor secondary trough
    cx1, cy1 = 0.52 * width_m, 0.48 * height_m
    sx1, sy1 = 0.21 * width_m, 0.22 * height_m
    bowl_primary = max_rate_mm_yr * np.exp(
        -(((X - cx1) / sx1) ** 2 + ((Y - cy1) / sy1) ** 2)
    )

    cx2, cy2 = 0.28 * width_m, 0.72 * height_m
    sx2, sy2 = 0.14 * width_m, 0.13 * height_m
    bowl_secondary = (0.38 * max_rate_mm_yr) * np.exp(
        -(((X - cx2) / sx2) ** 2 + ((Y - cy2) / sy2) ** 2)
    )

    regional_noise = rng.normal(0.0, 0.35, size=(ny, nx))
    velocity_mm_yr = bowl_primary + bowl_secondary + regional_noise

    # Differential tilt gradient (mm/m/yr); axis 0 is Y (rows), axis 1 is X (cols)
    grad_y, grad_x = np.gradient(velocity_mm_yr, pixel_m)
    tilt_mm_m_yr = np.hypot(grad_x, grad_y)
    cumulative_10yr_mm = velocity_mm_yr * 10.0

    # Physically grounded threshold targeting the steepest outer-rim tilt band
    p95_tilt = float(np.percentile(tilt_mm_m_yr, 95))
    tilt_threshold = float(max(0.015, round(1.02 * p95_tilt, 4)))

    # Construct 28 trunk water-main segments spanning the aquifer basin & flanks
    n_pipes = 28
    materials = np.array(["Cast Iron", "Ductile Iron", "RCP", "PVC"])
    mat_probs = [0.35, 0.28, 0.20, 0.17]
    diameters = np.array([300, 450, 600, 900, 1200])

    pipe_rows: list[dict[str, Any]] = []
    for i in range(n_pipes):
        if i < 12:
            # Radial/corridor mains crossing directly over the bowl flanks
            angle = (i / 12.0) * np.pi
            r0 = 0.08 * min(width_m, height_m)
            r1 = 0.44 * min(width_m, height_m)
            x0 = np.clip(cx1 + r0 * np.cos(angle), 0.0, width_m)
            y0 = np.clip(cy1 + r0 * np.sin(angle), 0.0, height_m)
            x1 = np.clip(cx1 + r1 * np.cos(angle), 0.0, width_m)
            y1 = np.clip(cy1 + r1 * np.sin(angle), 0.0, height_m)
        else:
            # Grid distribution across the urban service area
            x0 = float(rng.uniform(0.05 * width_m, 0.85 * width_m))
            y0 = float(rng.uniform(0.05 * height_m, 0.85 * height_m))
            seg_len = float(rng.uniform(350.0, 900.0))
            theta = float(rng.choice([0.0, np.pi / 2.0, np.pi / 4.0]))
            x1 = float(np.clip(x0 + seg_len * np.cos(theta), 0.0, width_m))
            y1 = float(np.clip(y0 + seg_len * np.sin(theta), 0.0, height_m))

        xs_samp = np.linspace(x0, x1, 25)
        ys_samp = np.linspace(y0, y1, 25)
        cols = np.clip(np.round(xs_samp / pixel_m).astype(int), 0, nx - 1)
        rows = np.clip(np.round(ys_samp / pixel_m).astype(int), 0, ny - 1)

        vel_samp = velocity_mm_yr[rows, cols]
        tilt_samp = tilt_mm_m_yr[rows, cols]
        seg_length_m = float(np.hypot(x1 - x0, y1 - y0))
        diff_settlement_mm_yr = float(np.max(vel_samp) - np.min(vel_samp))
        max_tilt = float(np.max(tilt_samp))
        mean_tilt = float(np.mean(tilt_samp))

        mat = str(rng.choice(materials, p=mat_probs))
        diam_mm = int(rng.choice(diameters))
        brittle_factor = 1.15 if mat in ("Cast Iron", "RCP") else 0.90
        effective_tilt = max_tilt * brittle_factor
        joint_strain_flag = bool(max_tilt >= tilt_threshold)

        if effective_tilt >= 1.25 * tilt_threshold:
            risk_tier = "Critical"
        elif joint_strain_flag:
            risk_tier = "High"
        elif max_tilt >= 0.70 * tilt_threshold:
            risk_tier = "Moderate"
        else:
            risk_tier = "Low"

        pipe_rows.append(
            {
                "pipe_id": f"TRK-{i + 1:02d}",
                "material": mat,
                "diameter_mm": diam_mm,
                "x0_m": round(float(x0), 1),
                "y0_m": round(float(y0), 1),
                "x1_m": round(float(x1), 1),
                "y1_m": round(float(y1), 1),
                "length_m": round(seg_length_m, 1),
                "mean_velocity_mm_yr": round(float(np.mean(vel_samp)), 2),
                "min_velocity_mm_yr": round(float(np.min(vel_samp)), 2),
                "diff_settlement_mm_yr": round(diff_settlement_mm_yr, 2),
                "mean_tilt_mm_m_yr": round(mean_tilt, 4),
                "max_tilt_mm_m_yr": round(max_tilt, 4),
                "joint_strain_flag": joint_strain_flag,
                "risk_tier": risk_tier,
            }
        )

    pipes_df = pd.DataFrame(pipe_rows).sort_values("max_tilt_mm_m_yr", ascending=False).reset_index(drop=True)
    flagged_pipes_df = pipes_df[pipes_df["joint_strain_flag"]].reset_index(drop=True)

    summary = {
        "grid_shape": [int(ny), int(nx)],
        "pixel_m": float(pixel_m),
        "peak_subsidence_mm_yr": round(float(np.min(velocity_mm_yr)), 2),
        "peak_10yr_settlement_mm": round(float(np.min(cumulative_10yr_mm)), 1),
        "max_tilt_mm_m_yr": round(float(np.max(tilt_mm_m_yr)), 4),
        "tilt_threshold_mm_m_yr": round(tilt_threshold, 4),
        "total_pipes": int(len(pipes_df)),
        "flagged_pipe_count": int(len(flagged_pipes_df)),
        "flagged_pipe_pct": round(100.0 * len(flagged_pipes_df) / max(len(pipes_df), 1), 1),
        "critical_pipe_count": int((pipes_df["risk_tier"] == "Critical").sum()),
        "total_flagged_length_km": round(float(flagged_pipes_df["length_m"].sum() / 1000.0), 2),
    }

    return {
        "x_m": x_m,
        "y_m": y_m,
        "pixel_m": float(pixel_m),
        "velocity_mm_yr": velocity_mm_yr,
        "tilt_mm_m_yr": tilt_mm_m_yr,
        "grad_x_mm_m_yr": grad_x,
        "grad_y_mm_m_yr": grad_y,
        "cumulative_10yr_mm": cumulative_10yr_mm,
        "tilt_threshold_mm_m_yr": tilt_threshold,
        "pipes_df": pipes_df,
        "flagged_pipes_df": flagged_pipes_df,
        "summary": summary,
    }


__all__ = [
    "GWPZ_FEATURES",
    "GWPZ_CLASS_LABELS",
    "train_gwpz_classifiers",
    "analyze_grace_groundwater_depletion",
    "screen_insar_subsidence_pipe_stress",
]
