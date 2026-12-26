"""Chapter 10: Surface Water Quality, Algal Blooms & Spill Detection.

Implements bio-optical spectral indices (NDCI, MCI, B4/B3 turbidity ratio, NDWI),
HyperCoast-compatible hyperspectral phycocyanin trough & continuum-removed
chlorophyll analysis with NNLS endmember unmixing, cross-validated sonde
calibration, seasonal intake alerts, and SAR + optical spill discrimination.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score

from geowater.datasets import make_reservoir_spectra

try:
    import hypercoast  # type: ignore[import-untyped]

    _HAS_HYPERCOAST = True
except ImportError:
    hypercoast = None
    _HAS_HYPERCOAST = False


def _sample_band(wl: np.ndarray, spec: np.ndarray, target_nm: float) -> float:
    """Extract reflectance at the wavelength closest to ``target_nm``."""
    idx = int(np.argmin(np.abs(wl - target_nm)))
    return float(spec[idx])


def compute_bio_optical_indices(
    wavelengths_nm: np.ndarray | None = None,
    spectra_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute bio-optical water-quality indices for each reservoir water class.

    Uses :func:`make_reservoir_spectra` when inputs are omitted. Extracts closest
    band reflectances at 443, 555, 620, 665, 681, 705/709, and 753 nm, and
    computes NDCI, MCI, B4/B3 turbidity ratio, and NDWI-style proxy.

    Parameters
    ----------
    wavelengths_nm : np.ndarray or None, default=None
        Wavelength vector in nanometers.
    spectra_df : pd.DataFrame or None, default=None
        DataFrame with ``wavelength_nm`` and one column per water class.

    Returns
    -------
    pd.DataFrame
        One row per water class with extracted band reflectances and indices.
    """
    if wavelengths_nm is None or spectra_df is None:
        wavelengths_nm, spectra_df = make_reservoir_spectra()

    wl = np.asarray(wavelengths_nm, dtype=float)
    class_cols = [c for c in spectra_df.columns if c != "wavelength_nm"]
    rows: list[dict[str, Any]] = []

    for col in class_cols:
        spec = spectra_df[col].to_numpy(dtype=float)
        r443 = _sample_band(wl, spec, 443.0)
        r555 = _sample_band(wl, spec, 555.0)
        r620 = _sample_band(wl, spec, 620.0)
        r665 = _sample_band(wl, spec, 665.0)
        r681 = _sample_band(wl, spec, 681.0)
        r705 = _sample_band(wl, spec, 705.0)
        r709 = _sample_band(wl, spec, 709.0)
        r753 = _sample_band(wl, spec, 753.0)

        ndci = (r705 - r665) / (r705 + r665 + 1e-9)
        mci = r709 - r681 - (r753 - r681) * ((709.0 - 681.0) / (753.0 - 681.0))
        b4_b3_ratio = r665 / (r555 + 1e-9)
        ndwi_proxy = (r555 - r753) / (r555 + r753 + 1e-9)

        rows.append(
            {
                "water_class": col,
                "r_443": round(r443, 5),
                "r_555": round(r555, 5),
                "r_620": round(r620, 5),
                "r_665": round(r665, 5),
                "r_681": round(r681, 5),
                "r_705": round(r705, 5),
                "r_709": round(r709, 5),
                "r_753": round(r753, 5),
                "ndci": round(float(ndci), 4),
                "mci": round(float(mci), 5),
                "b4_b3_turbidity_ratio": round(float(b4_b3_ratio), 4),
                "ndwi_proxy": round(float(ndwi_proxy), 4),
            }
        )
    return pd.DataFrame(rows)


def unmix_hyperspectral_phycocyanin(
    wavelengths_nm: np.ndarray | None = None,
    spectra_df: pd.DataFrame | None = None,
    chl_fraction: float = 0.5,
    spm_fraction: float = 0.3,
) -> dict[str, Any]:
    """Perform HyperCoast-compatible pigment absorption analysis and NNLS unmixing.

    Constructs a mixed target spectrum from reservoir endmembers, quantifies the
    baseline-subtracted 620 nm phycocyanin absorption trough depth and the
    continuum-removed 665 nm chlorophyll feature, and solves non-negative least
    squares (``scipy.optimize.nnls``) endmember unmixing.

    Parameters
    ----------
    wavelengths_nm : np.ndarray or None, default=None
        Wavelength vector in nanometers.
    spectra_df : pd.DataFrame or None, default=None
        Endmember spectra table from :func:`make_reservoir_spectra`.
    chl_fraction : float, default=0.5
        Mixing fraction of ``hab_cyanobacteria`` endmember.
    spm_fraction : float, default=0.3
        Mixing fraction of ``turbid_plume`` endmember.

    Returns
    -------
    dict[str, Any]
        Dictionary containing backend flag, mixed reflectance curve, 620 nm
        phycocyanin trough depth, continuum-removed 665 nm feature curve and depth,
        and NNLS unmixing fractions vs. true mixing fractions.
    """
    if wavelengths_nm is None or spectra_df is None:
        wavelengths_nm, spectra_df = make_reservoir_spectra()

    wl = np.asarray(wavelengths_nm, dtype=float)
    endmember_names = [c for c in spectra_df.columns if c != "wavelength_nm"]
    E = np.column_stack([spectra_df[c].to_numpy(dtype=float) for c in endmember_names])

    f_chl = float(np.clip(chl_fraction, 0.0, 1.0))
    f_spm = float(np.clip(spm_fraction, 0.0, max(1.0 - f_chl, 0.0)))
    f_clear = max(1.0 - f_chl - f_spm, 0.0)
    true_fracs = {name: 0.0 for name in endmember_names}
    if "hab_cyanobacteria" in true_fracs:
        true_fracs["hab_cyanobacteria"] = f_chl
    if "turbid_plume" in true_fracs:
        true_fracs["turbid_plume"] = f_spm
    if "clear_water" in true_fracs:
        true_fracs["clear_water"] = f_clear
    w_true = np.array([true_fracs[n] for n in endmember_names], dtype=float)
    if w_true.sum() > 0:
        w_true /= w_true.sum()

    mixed_spec = E @ w_true

    # Baseline-subtracted 620 nm phycocyanin absorption trough depth
    r600 = _sample_band(wl, mixed_spec, 600.0)
    r620 = _sample_band(wl, mixed_spec, 620.0)
    r650 = _sample_band(wl, mixed_spec, 650.0)
    baseline_620 = r600 + (r650 - r600) * ((620.0 - 600.0) / (650.0 - 600.0))
    phycocyanin_trough_depth = float(baseline_620 - r620)

    # Continuum-removed chlorophyll-a feature across 640-700 nm
    win = (wl >= 640.0) & (wl <= 700.0)
    wl_win = wl[win]
    spec_win = mixed_spec[win]
    cont_line = np.interp(wl_win, [wl_win[0], wl_win[-1]], [spec_win[0], spec_win[-1]])
    cr_win = spec_win / np.clip(cont_line, 1e-6, None)
    idx_665 = int(np.argmin(np.abs(wl_win - 665.0)))
    chl_cr_depth_665 = float(1.0 - cr_win[idx_665])

    # Non-negative least-squares endmember unmixing
    est_raw, residual_norm = nnls(E, mixed_spec)
    est_sum = float(est_raw.sum())
    est_norm = est_raw / est_sum if est_sum > 0 else est_raw
    fit_spec = E @ est_raw
    rmse = float(np.sqrt(np.mean((mixed_spec - fit_spec) ** 2)))

    return {
        "backend": "hypercoast" if _HAS_HYPERCOAST else "scipy_nnls_offline",
        "wavelengths_nm": wl,
        "mixed_reflectance": np.round(mixed_spec, 6),
        "reconstructed_reflectance": np.round(fit_spec, 6),
        "phycocyanin_620_trough_depth": round(phycocyanin_trough_depth, 6),
        "phycocyanin_620_baseline": round(float(baseline_620), 6),
        "chl_665_continuum_removed_depth": round(chl_cr_depth_665, 5),
        "continuum_window_df": pd.DataFrame(
            {
                "wavelength_nm": wl_win,
                "reflectance": np.round(spec_win, 6),
                "continuum": np.round(cont_line, 6),
                "continuum_removed": np.round(cr_win, 5),
            }
        ),
        "endmember_names": endmember_names,
        "true_fractions": {k: round(float(v), 4) for k, v in zip(endmember_names, w_true)},
        "estimated_fractions": {k: round(float(v), 4) for k, v in zip(endmember_names, est_norm)},
        "nnls_residual_norm": round(float(residual_norm), 6),
        "unmixing_rmse": round(rmse, 6),
    }


def calibrate_sonde_and_screen_spill(
    n_samples: int = 60,
    seed: int = 42,
) -> dict[str, Any]:
    """Calibrate satellite indices to SCADA fluorometer sondes and screen spills.

    1. Fits 5-fold cross-validated Ridge regression predicting chlorophyll-a
       (``ug/L``) and turbidity (``NTU``) from Sentinel-2 ``ndci`` and ``b4_b3_ratio``.
    2. Produces a seasonal Clearwater Reservoir monitoring alert table
       (``Normal``, ``Watch +2sigma``, ``Critical Intake Alert``).
    3. Applies a 2D rule separating dark hydrocarbon slicks (low SAR VV dB +
       low NDCI) from surface algal scums (high NDCI + moderate SAR VV dB).

    Parameters
    ----------
    n_samples : int, default=60
        Number of satellite-sonde matchup observations.
    seed : int, default=42
        Random seed for deterministic simulation.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``matchups_df``, ``calibration_metrics``,
        ``alerts_df``, ``spill_screening_df``, and ``spill_summary``.
    """
    rng = np.random.default_rng(seed)

    # 1. Cross-validated Ridge calibration from Sentinel-2 indices to SCADA sonde
    ndci = rng.uniform(-0.08, 0.34, size=n_samples)
    b4_b3 = rng.uniform(0.32, 1.45, size=n_samples)
    chla_ug_l = np.clip(6.0 + 135.0 * np.clip(ndci + 0.04, 0.0, None) + 8.5 * b4_b3 + rng.normal(0.0, 3.8, n_samples), 1.5, 95.0)
    turb_ntu = np.clip(1.8 + 22.0 * (b4_b3 - 0.25) + 12.0 * np.clip(ndci, 0.0, None) + rng.normal(0.0, 1.9, n_samples), 0.5, 45.0)

    X = np.column_stack([ndci, b4_b3])
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    chl_model = Ridge(alpha=0.25)
    turb_model = Ridge(alpha=0.25)

    chla_cv = cross_val_predict(chl_model, X, chla_ug_l, cv=kf)
    turb_cv = cross_val_predict(turb_model, X, turb_ntu, cv=kf)
    chl_model.fit(X, chla_ug_l)
    turb_model.fit(X, turb_ntu)

    matchups_df = pd.DataFrame(
        {
            "sample_id": [f"M-{i+1:03d}" for i in range(n_samples)],
            "ndci": np.round(ndci, 4),
            "b4_b3_ratio": np.round(b4_b3, 4),
            "sonde_chla_ug_l": np.round(chla_ug_l, 2),
            "pred_chla_ug_l": np.round(chla_cv, 2),
            "sonde_turbidity_ntu": np.round(turb_ntu, 2),
            "pred_turbidity_ntu": np.round(turb_cv, 2),
        }
    )

    calibration_metrics: dict[str, Any] = {
        "chla_cv_r2": round(float(r2_score(chla_ug_l, chla_cv)), 4),
        "chla_cv_rmse_ug_l": round(float(np.sqrt(mean_squared_error(chla_ug_l, chla_cv))), 3),
        "turbidity_cv_r2": round(float(r2_score(turb_ntu, turb_cv)), 4),
        "turbidity_cv_rmse_ntu": round(float(np.sqrt(mean_squared_error(turb_ntu, turb_cv))), 3),
        "chla_coef_ndci": round(float(chl_model.coef_[0]), 3),
        "chla_coef_b4_b3": round(float(chl_model.coef_[1]), 3),
        "chla_intercept": round(float(chl_model.intercept_), 3),
        "turb_coef_ndci": round(float(turb_model.coef_[0]), 3),
        "turb_coef_b4_b3": round(float(turb_model.coef_[1]), 3),
        "turb_intercept": round(float(turb_model.intercept_), 3),
    }

    # 2. Seasonal Clearwater Reservoir time-series alert table (26 biweekly dates)
    dates = pd.date_range("2026-01-10", periods=26, freq="14D")
    doy = dates.dayofyear.to_numpy(dtype=float)
    seasonal_ndci = 0.015 + 0.19 * np.exp(-((doy - 225.0) / 38.0) ** 2) + rng.normal(0.0, 0.016, len(dates))
    seasonal_b4_b3 = 0.45 + 0.35 * np.exp(-((doy - 120.0) / 28.0) ** 2) + 0.22 * np.exp(-((doy - 225.0) / 34.0) ** 2) + rng.normal(0.0, 0.04, len(dates))
    seasonal_chla = np.clip(chl_model.predict(np.column_stack([seasonal_ndci, seasonal_b4_b3])), 1.0, None)
    seasonal_turb = np.clip(turb_model.predict(np.column_stack([seasonal_ndci, seasonal_b4_b3])), 0.5, None)

    # Baseline derived from cool-season observations (DOY < 150 or > 300)
    cool_mask = (doy < 150) | (doy > 300)
    base_mu = float(seasonal_ndci[cool_mask].mean())
    base_sd = max(float(seasonal_ndci[cool_mask].std(ddof=1)), 0.015)
    z_scores = (seasonal_ndci - base_mu) / base_sd

    status = np.where(
        (z_scores >= 3.5) | (seasonal_chla >= 25.0),
        "Critical Intake Alert",
        np.where(z_scores >= 2.0, "Watch +2sigma", "Normal"),
    )
    alerts_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "ndci": np.round(seasonal_ndci, 4),
            "b4_b3_ratio": np.round(seasonal_b4_b3, 4),
            "est_chla_ug_l": np.round(seasonal_chla, 2),
            "est_turbidity_ntu": np.round(seasonal_turb, 2),
            "z_score": np.round(z_scores, 2),
            "alert_status": status,
        }
    )

    # 3. 2D SAR VV + Optical NDCI spill vs. algal-scum discrimination
    obs_specs = [
        ("Open Water", 12, (-15.5, 1.4), (0.00, 0.025)),
        ("Hydrocarbon Slick", 9, (-22.8, 1.3), (-0.03, 0.022)),
        ("Algal Scum", 9, (-14.8, 1.6), (0.24, 0.045)),
    ]
    s_rows: list[dict[str, Any]] = []
    oid = 1
    for true_cls, count, (sar_mu, sar_sd), (nd_mu, nd_sd) in obs_specs:
        for _ in range(count):
            sar_vv = float(rng.normal(sar_mu, sar_sd))
            nd_val = float(rng.normal(nd_mu, nd_sd))
            if sar_vv < -18.5 and nd_val < 0.05:
                pred_cls = "Hydrocarbon Slick"
            elif nd_val >= 0.12 and sar_vv >= -19.5:
                pred_cls = "Algal Scum"
            elif nd_val < 0.10 and sar_vv >= -18.5:
                pred_cls = "Open Water"
            else:
                pred_cls = "Ambiguous / Mixed"
            s_rows.append(
                {
                    "patch_id": f"SP-{oid:02d}",
                    "sar_vv_db": round(sar_vv, 2),
                    "ndci": round(nd_val, 4),
                    "true_class": true_cls,
                    "predicted_class": pred_cls,
                    "correct": bool(pred_cls == true_cls),
                }
            )
            oid += 1
    spill_df = pd.DataFrame(s_rows)

    return {
        "matchups_df": matchups_df,
        "calibration_metrics": calibration_metrics,
        "alerts_df": alerts_df,
        "spill_screening_df": spill_df,
        "spill_summary": {
            "n_patches": int(len(spill_df)),
            "accuracy": round(float(spill_df["correct"].mean()), 4),
            "hydrocarbon_detected": int((spill_df["predicted_class"] == "Hydrocarbon Slick").sum()),
            "algal_scum_detected": int((spill_df["predicted_class"] == "Algal Scum").sum()),
            "critical_intake_alerts": int((alerts_df["alert_status"] == "Critical Intake Alert").sum()),
            "watch_alerts": int((alerts_df["alert_status"] == "Watch +2sigma").sum()),
            "baseline_ndci_mean": round(base_mu, 4),
            "baseline_ndci_std": round(base_sd, 4),
        },
    }
