"""Chapter 13: Uncertainty Quantification, Explainability & Equity.

Implements reproducible offline workflows aligned with Part V, Chapter 13:
- Recipe 13.1: Spatial Block CV, Global Moran's I & residual autocorrelation audit.
- Recipe 13.2: Split conformal prediction intervals & 4-tier decision matrix.
- Recipe 13.3: Equity-weighted CIP optimization, Gini metric & DAPP tipping points.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import NearestNeighbors

CV_FEATURES: list[str] = [
    "pipe_age_yr",
    "impervious_pct",
    "flood_exposure",
    "soil_corrosivity",
    "prior_breaks_per_km",
    "svi",
]


def make_tract_vulnerability_dataset(
    n_tracts: int = 180,
    n_basins: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic multi-basin census tract infrastructure vulnerability dataset.

    Includes spatially clustered basin coordinates (``x_km``, ``y_km``),
    correlated regional effects, CDC-style Social Vulnerability Index (``svi``),
    asset condition covariates, infrastructure failure index, and estimated
    capital rehabilitation costs.

    Parameters
    ----------
    n_tracts : int, default 180
        Total number of census tracts.
    n_basins : int, default 6
        Number of distinct hydrological basins.
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Tract-level vulnerability table ready for spatial CV, conformal
        prediction, and equity-weighted CIP optimization.
    """
    if n_tracts < 24:
        raise ValueError("n_tracts must be at least 24.")
    if n_basins < 2:
        raise ValueError("n_basins must be at least 2.")

    rng = np.random.default_rng(seed)

    # Arrange basin centroids across a ~36 x 24 km regional service area
    n_cols = int(np.ceil(np.sqrt(n_basins)))
    n_rows = int(np.ceil(n_basins / n_cols))
    centers = []
    for b in range(n_basins):
        r, c = divmod(b, n_cols)
        cx = 6.0 + c * (24.0 / max(n_cols - 1, 1)) if n_cols > 1 else 18.0
        cy = 5.0 + r * (16.0 / max(n_rows - 1, 1)) if n_rows > 1 else 12.0
        centers.append((cx, cy))

    basin_effects = np.linspace(-11.0, 13.0, n_basins)
    rng.shuffle(basin_effects)
    basin_svi_bias = np.linspace(-0.18, 0.24, n_basins)
    rng.shuffle(basin_svi_bias)

    basin_idx = np.arange(n_tracts) % n_basins
    x_km = np.zeros(n_tracts, dtype=float)
    y_km = np.zeros(n_tracts, dtype=float)
    svi = np.zeros(n_tracts, dtype=float)
    pipe_age = np.zeros(n_tracts, dtype=float)
    imperv = np.zeros(n_tracts, dtype=float)
    flood_exp = np.zeros(n_tracts, dtype=float)
    soil_corr = np.zeros(n_tracts, dtype=float)
    prior_breaks = np.zeros(n_tracts, dtype=float)
    regional_eff = np.zeros(n_tracts, dtype=float)

    for i in range(n_tracts):
        b = int(basin_idx[i])
        cx, cy = centers[b]
        x_km[i] = cx + rng.normal(0.0, 2.3)
        y_km[i] = cy + rng.normal(0.0, 2.1)
        regional_eff[i] = basin_effects[b] + 2.5 * np.sin(0.28 * x_km[i]) * np.cos(0.25 * y_km[i])
        svi[i] = np.clip(0.46 + basin_svi_bias[b] + rng.normal(0.0, 0.14), 0.06, 0.97)
        pipe_age[i] = np.clip(26.0 + 36.0 * svi[i] + rng.normal(0.0, 9.5), 6.0, 88.0)
        imperv[i] = np.clip(28.0 + 38.0 * svi[i] + rng.normal(0.0, 10.5), 8.0, 92.0)
        flood_exp[i] = np.clip(0.18 + 0.34 * svi[i] + 0.25 * (regional_eff[i] > 2.0) + rng.normal(0.0, 0.14), 0.02, 0.98)
        soil_corr[i] = np.clip(0.32 + 0.28 * (b / max(n_basins - 1, 1)) + rng.normal(0.0, 0.16), 0.05, 0.98)
        prior_breaks[i] = np.clip(
            0.035 * pipe_age[i] + 1.8 * soil_corr[i] + rng.normal(0.0, 0.75),
            0.1,
            8.5,
        )

    # Infrastructure failure index (0-100 scale) with explicit basin-level spatial autocorrelation
    failure_raw = (
        16.0
        + 0.34 * pipe_age
        + 0.14 * imperv
        + 18.5 * flood_exp
        + 11.0 * soil_corr
        + 2.1 * prior_breaks
        + 8.5 * svi
        + regional_eff
        + rng.normal(0.0, 3.6, n_tracts)
    )
    infra_failure_index = np.clip(failure_raw, 5.0, 99.0)
    population = rng.integers(3200, 18500, size=n_tracts)
    cip_cost_usd_m = np.round(np.clip(2.2 + 0.055 * pipe_age + 0.04 * imperv + rng.normal(0.0, 0.8, n_tracts), 1.8, 12.0), 2)

    return pd.DataFrame(
        {
            "tract_id": [f"T-{i + 1:03d}" for i in range(n_tracts)],
            "basin_id": [f"B{int(b) + 1}" for b in basin_idx],
            "x_km": np.round(x_km, 3),
            "y_km": np.round(y_km, 3),
            "population": population,
            "svi": np.round(svi, 3),
            "ej_priority": svi >= 0.65,
            "pipe_age_yr": np.round(pipe_age, 1),
            "impervious_pct": np.round(imperv, 1),
            "flood_exposure": np.round(flood_exp, 3),
            "soil_corrosivity": np.round(soil_corr, 3),
            "prior_breaks_per_km": np.round(prior_breaks, 2),
            "basin_effect": np.round(regional_eff, 2),
            "infra_failure_index": np.round(infra_failure_index, 2),
            "cip_cost_usd_m": cip_cost_usd_m,
        }
    )


def compute_morans_i(
    values: np.ndarray | pd.Series,
    coords_km: np.ndarray | pd.DataFrame,
    k: int = 6,
) -> dict[str, Any]:
    """Compute exact Global Moran's I spatial autocorrelation statistic.

    Uses row-standardized k-nearest-neighbor spatial weights and the exact
    Cliff-Ord randomization variance formula for analytical z-score and p-value.

    Parameters
    ----------
    values : array-like
        1D numeric vector of observations or model residuals.
    coords_km : array-like
        2D coordinates array of shape ``(n, 2)``.
    k : int, default 6
        Number of nearest spatial neighbors.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``morans_i``, ``expected_i``, ``variance_i``,
        ``z_score``, ``p_value``, ``n``, ``k``, and ``interpretation``.
    """
    y = np.asarray(values, dtype=float).ravel()
    coords = np.asarray(coords_km, dtype=float)
    n = len(y)
    if n < 5:
        raise ValueError("Need at least 5 observations to compute Moran's I.")
    if coords.shape != (n, 2):
        raise ValueError("coords_km must have shape (n, 2).")

    k_eff = int(min(max(1, k), n - 1))
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(coords)
    _, indices = nn.kneighbors(coords)

    W = np.zeros((n, n), dtype=float)
    for i in range(n):
        nbrs = [j for j in indices[i] if j != i][:k_eff]
        if nbrs:
            W[i, nbrs] = 1.0 / len(nbrs)

    z = y - np.mean(y)
    m2 = float(np.sum(z**2))
    if m2 <= 1e-12:
        return {
            "morans_i": 0.0,
            "expected_i": round(-1.0 / (n - 1), 5),
            "variance_i": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "n": int(n),
            "k": k_eff,
            "interpretation": "Constant values (no variance)",
        }

    s0 = float(np.sum(W))
    s1 = float(0.5 * np.sum((W + W.T) ** 2))
    s2 = float(np.sum((W.sum(axis=1) + W.sum(axis=0)) ** 2))

    morans_i = float((n / s0) * (z @ W @ z) / m2)
    expected_i = float(-1.0 / (n - 1))

    # Exact Cliff-Ord randomization variance
    b2 = float(n * np.sum(z**4) / (m2**2))
    num = n * ((n**2 - 3 * n + 3) * s1 - n * s2 + 3 * s0**2) - b2 * (
        (n**2 - n) * s1 - 2 * n * s2 + 6 * s0**2
    )
    den = (n - 1) * (n - 2) * (n - 3) * (s0**2)
    var_i = float(max(num / den - expected_i**2, 1e-12))
    z_score = float((morans_i - expected_i) / np.sqrt(var_i))
    p_value = float(2.0 * stats.norm.sf(abs(z_score)))

    if p_value < 0.05 and morans_i > expected_i:
        interpretation = "Significant positive spatial clustering"
    elif p_value < 0.05 and morans_i < expected_i:
        interpretation = "Significant spatial dispersion"
    else:
        interpretation = "No significant spatial autocorrelation"

    return {
        "morans_i": round(morans_i, 4),
        "expected_i": round(expected_i, 5),
        "variance_i": float(var_i),
        "z_score": round(z_score, 3),
        "p_value": float(p_value),
        "n": int(n),
        "k": k_eff,
        "interpretation": interpretation,
    }


def compare_random_vs_spatial_cv(
    df: pd.DataFrame | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare random KFold vs. spatial block GroupKFold cross-validation.

    Evaluates a Random Forest regressor predicting ``infra_failure_index``
    across basins, quantifying residual Moran's I and the optimism gap caused
    by spatial leakage in random splits.

    Parameters
    ----------
    df : pandas.DataFrame or None, optional
        Tract dataset from :func:`make_tract_vulnerability_dataset`.
    n_splits : int, default 5
        Number of folds (capped at unique ``basin_id`` count for spatial CV).
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``metrics_df``, ``fold_df``, ``random_cv``,
        ``spatial_cv``, ``random_vs_spatial_rmse_ratio``, ``optimism_gap_pct``,
        and ``oof_df``.
    """
    data = make_tract_vulnerability_dataset(seed=seed).copy() if df is None else df.copy()
    X = data[CV_FEATURES].to_numpy(dtype=float)
    y = data["infra_failure_index"].to_numpy(dtype=float)
    coords = data[["x_km", "y_km"]].to_numpy(dtype=float)
    groups = data["basin_id"].to_numpy()

    n_spatial_splits = int(min(n_splits, data["basin_id"].nunique()))
    rand_cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    spat_cv = GroupKFold(n_splits=n_spatial_splits)

    def _run_cv(strategy: str, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
        oof_pred = np.zeros(len(y), dtype=float)
        folds: list[dict[str, Any]] = []
        for f_idx, (tr, te) in enumerate(splits):
            rf = RandomForestRegressor(
                n_estimators=80,
                max_depth=8,
                random_state=seed + f_idx,
            )
            rf.fit(X[tr], y[tr])
            pred = rf.predict(X[te])
            oof_pred[te] = pred
            folds.append(
                {
                    "strategy": strategy,
                    "fold": f_idx + 1,
                    "n_test": int(len(te)),
                    "rmse": round(float(root_mean_squared_error(y[te], pred)), 3),
                    "r2": round(float(r2_score(y[te], pred)), 4),
                }
            )
        residuals = y - oof_pred
        moran = compute_morans_i(residuals, coords, k=6)
        rmse = float(root_mean_squared_error(y, oof_pred))
        r2 = float(r2_score(y, oof_pred))
        summary = {
            "strategy": strategy,
            "rmse": round(rmse, 3),
            "r2": round(r2, 4),
            "residual_morans_i": moran["morans_i"],
            "residual_morans_z": moran["z_score"],
            "residual_morans_p": moran["p_value"],
            "morans_detail": moran,
            "oof_pred": oof_pred,
            "residuals": residuals,
        }
        return summary, oof_pred, folds

    rand_sum, rand_oof, rand_folds = _run_cv("Random KFold", list(rand_cv.split(X, y)))
    spat_sum, spat_oof, spat_folds = _run_cv(
        "Spatial GroupKFold (basin_id)",
        list(spat_cv.split(X, y, groups)),
    )

    rmse_ratio = float(rand_sum["rmse"] / max(spat_sum["rmse"], 1e-6))
    optimism_gap_pct = float(100.0 * (spat_sum["rmse"] - rand_sum["rmse"]) / max(spat_sum["rmse"], 1e-6))

    metrics_df = pd.DataFrame(
        [
            {
                "strategy": s["strategy"],
                "rmse": s["rmse"],
                "r2": s["r2"],
                "residual_morans_i": s["residual_morans_i"],
                "residual_morans_z": s["residual_morans_z"],
                "residual_morans_p": s["residual_morans_p"],
            }
            for s in (rand_sum, spat_sum)
        ]
    )
    fold_df = pd.DataFrame(rand_folds + spat_folds)
    oof_df = data[["tract_id", "basin_id", "x_km", "y_km", "infra_failure_index"]].copy()
    oof_df["random_cv_pred"] = np.round(rand_oof, 2)
    oof_df["spatial_cv_pred"] = np.round(spat_oof, 2)
    oof_df["random_cv_resid"] = np.round(y - rand_oof, 2)
    oof_df["spatial_cv_resid"] = np.round(y - spat_oof, 2)

    return {
        "metrics_df": metrics_df,
        "fold_df": fold_df,
        "random_cv": rand_sum,
        "spatial_cv": spat_sum,
        "random_vs_spatial_rmse_ratio": round(rmse_ratio, 4),
        "optimism_gap_pct": round(optimism_gap_pct, 2),
        "oof_df": oof_df,
    }


def split_conformal_risk_intervals(
    df: pd.DataFrame | None = None,
    alpha: float = 0.10,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute distribution-free split conformal prediction intervals and risk tiers.

    Splits the tract dataset into training (50%), calibration (25%), and test
    (25%) subsets, calibrates finite-sample half-width ``q_hat`` for target
    coverage ``1 - alpha``, computes Random Forest ensemble spread, and assigns
    each test tract to a 4-tier operational decision matrix.

    Parameters
    ----------
    df : pandas.DataFrame or None, optional
        Tract dataset from :func:`make_tract_vulnerability_dataset`.
    alpha : float, default 0.10
        Miscoverage rate (e.g., ``0.10`` yields 90% nominal coverage).
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``results_df``, ``tier_counts_df``, ``q_hat``,
        ``target_coverage``, ``empirical_coverage``, ``mean_width``, and
        ``coverage_guaranteed_met``.
    """
    if not (0.01 <= alpha <= 0.5):
        raise ValueError("alpha must be between 0.01 and 0.50.")

    data = make_tract_vulnerability_dataset(seed=seed).copy() if df is None else df.copy()
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(data))
    n_train = int(0.50 * len(data))
    n_cal = int(0.25 * len(data))

    tr_idx = idx[:n_train]
    cal_idx = idx[n_train : n_train + n_cal]
    te_idx = idx[n_train + n_cal :]

    X = data[CV_FEATURES].to_numpy(dtype=float)
    y = data["infra_failure_index"].to_numpy(dtype=float)

    rf = RandomForestRegressor(n_estimators=100, max_depth=9, random_state=seed)
    rf.fit(X[tr_idx], y[tr_idx])

    cal_pred = rf.predict(X[cal_idx])
    scores = np.abs(y[cal_idx] - cal_pred)
    n_c = len(scores)
    q_level = min(float(np.ceil((n_c + 1) * (1.0 - alpha)) / n_c), 1.0)
    q_hat = float(np.quantile(scores, q_level, method="higher"))

    te_pred = rf.predict(X[te_idx])
    tree_preds = np.vstack([tree.predict(X[te_idx]) for tree in rf.estimators_])
    ensemble_std = np.std(tree_preds, axis=0)

    lower = np.clip(te_pred - q_hat, 0.0, 100.0)
    upper = np.clip(te_pred + q_hat, 0.0, 100.0)
    covered = (y[te_idx] >= lower) & (y[te_idx] <= upper)
    empirical_coverage = float(np.mean(covered))
    mean_width = float(np.mean(upper - lower))

    risk_thresh = float(np.median(te_pred))
    unc_thresh = float(np.median(ensemble_std))

    tiers = []
    for p, u in zip(te_pred, ensemble_std):
        if p >= risk_thresh and u <= unc_thresh:
            tiers.append("Act Now")
        elif p >= risk_thresh and u > unc_thresh:
            tiers.append("Collect Data First")
        elif p < risk_thresh and u > unc_thresh:
            tiers.append("Monitor")
        else:
            tiers.append("Low Priority")

    results_df = data.iloc[te_idx][["tract_id", "basin_id", "svi", "infra_failure_index"]].copy().reset_index(drop=True)
    results_df["pred_risk"] = np.round(te_pred, 2)
    results_df["lower_90" if abs(alpha - 0.10) < 1e-6 else "lower_bound"] = np.round(lower, 2)
    results_df["upper_90" if abs(alpha - 0.10) < 1e-6 else "upper_bound"] = np.round(upper, 2)
    results_df["lower"] = np.round(lower, 2)
    results_df["upper"] = np.round(upper, 2)
    results_df["interval_width"] = np.round(upper - lower, 2)
    results_df["ensemble_std"] = np.round(ensemble_std, 2)
    results_df["covered"] = covered
    results_df["decision_tier"] = tiers

    tier_order = ["Act Now", "Collect Data First", "Monitor", "Low Priority"]
    tier_counts = (
        results_df["decision_tier"]
        .value_counts()
        .reindex(tier_order, fill_value=0)
    )
    tier_counts_df = pd.DataFrame(
        {
            "decision_tier": tier_order,
            "count": tier_counts.to_numpy(dtype=int),
            "pct": np.round(100.0 * tier_counts.to_numpy(dtype=float) / max(len(results_df), 1), 1),
        }
    )

    target_coverage = round(1.0 - float(alpha), 4)
    return {
        "results_df": results_df,
        "tier_counts_df": tier_counts_df,
        "alpha": float(alpha),
        "target_coverage": target_coverage,
        "empirical_coverage": round(empirical_coverage, 4),
        "q_hat": round(q_hat, 3),
        "mean_width": round(mean_width, 3),
        "coverage_guaranteed_met": bool(empirical_coverage >= (1.0 - alpha)),
        "risk_threshold": round(risk_thresh, 2),
        "uncertainty_threshold": round(unc_thresh, 2),
        "n_train": int(len(tr_idx)),
        "n_cal": int(len(cal_idx)),
        "n_test": int(len(te_idx)),
    }


def _gini_coefficient(values: np.ndarray) -> float:
    """Compute the standard Gini inequality coefficient for non-negative shares."""
    x = np.sort(np.maximum(0.0, np.asarray(values, dtype=float).ravel()))
    if len(x) == 0 or np.sum(x) <= 1e-12:
        return 0.0
    n = len(x)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def optimize_equity_weighted_cip(
    df: pd.DataFrame | None = None,
    budget_usd: float = 240_000_000.0,
    equity_weight: float = 0.35,
) -> dict[str, Any]:
    """Compare pure-engineering vs. equity-weighted 10-year CIP selection.

    Allocates capital up to ``budget_usd`` using greedy benefit-per-cost ranking
    under pure engineering risk versus ``(1 - equity_weight) * risk + equity_weight * SVI``,
    computes Gini inequality and high-SVI funding share, and derives Dynamic
    Adaptive Policy Pathways (DAPP) tipping points for +10%, +25%, and +40%
    storm intensity scenarios.

    Parameters
    ----------
    df : pandas.DataFrame or None, optional
        Tract dataset from :func:`make_tract_vulnerability_dataset`.
    budget_usd : float, default 240_000_000.0
        10-year capital budget in USD.
    equity_weight : float, default 0.35
        Weight placed on normalized Social Vulnerability Index (0 to 1).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``comparison_df``, ``allocations_df``, ``dapp_df``,
        ``pure_engineering``, ``equity_weighted``, ``budget_usd``, and
        ``equity_weight``.
    """
    data = make_tract_vulnerability_dataset().copy() if df is None else df.copy()
    w_eq = float(np.clip(equity_weight, 0.0, 1.0))
    budget_m = float(budget_usd) / 1e6

    r_min, r_max = float(data["infra_failure_index"].min()), float(data["infra_failure_index"].max())
    risk_norm = (data["infra_failure_index"].to_numpy(dtype=float) - r_min) / max(r_max - r_min, 1e-6)
    svi_norm = np.clip(data["svi"].to_numpy(dtype=float), 0.0, 1.0)
    cost_m = data["cip_cost_usd_m"].to_numpy(dtype=float)
    high_svi_mask = data["svi"].to_numpy(dtype=float) >= 0.65

    def _select(score_vec: np.ndarray, label: str) -> tuple[np.ndarray, dict[str, Any]]:
        ratio = score_vec / np.maximum(cost_m, 1e-6)
        order = np.argsort(-ratio)
        funded = np.zeros(len(data), dtype=bool)
        spent_m = 0.0
        for idx in order:
            if spent_m + cost_m[idx] <= budget_m:
                funded[idx] = True
                spent_m += cost_m[idx]
        alloc_m = np.where(funded, cost_m, 0.0)
        high_svi_share = float(100.0 * np.sum(alloc_m[high_svi_mask]) / max(np.sum(alloc_m), 1e-6))
        risk_captured = float(100.0 * np.sum(data["infra_failure_index"].to_numpy()[funded]) / max(np.sum(data["infra_failure_index"].to_numpy()), 1e-6))
        gini = _gini_coefficient(alloc_m)
        summary = {
            "strategy": label,
            "tracts_funded": int(np.sum(funded)),
            "budget_spent_usd_m": round(spent_m, 2),
            "budget_utilization_pct": round(100.0 * spent_m / max(budget_m, 1e-6), 1),
            "high_svi_capital_pct": round(high_svi_share, 1),
            "risk_captured_pct": round(risk_captured, 1),
            "investment_gini": round(gini, 3),
            "ej_tracts_funded": int(np.sum(funded & high_svi_mask)),
        }
        return funded, summary

    pure_score = risk_norm
    eq_score = (1.0 - w_eq) * risk_norm + w_eq * svi_norm

    pure_funded, pure_sum = _select(pure_score, "Pure Engineering Risk")
    eq_funded, eq_sum = _select(eq_score, f"Equity-Weighted (w={w_eq:.2f})")

    comparison_df = pd.DataFrame([pure_sum, eq_sum])

    allocations_df = data[["tract_id", "basin_id", "population", "svi", "ej_priority", "infra_failure_index", "cip_cost_usd_m"]].copy()
    allocations_df["pure_score"] = np.round(pure_score, 3)
    allocations_df["equity_score"] = np.round(eq_score, 3)
    allocations_df["funded_pure"] = pure_funded
    allocations_df["funded_equity"] = eq_funded

    # Dynamic Adaptive Policy Pathways (DAPP) stress test across storm intensity scenarios
    dapp_rows: list[dict[str, Any]] = []
    base_flood = data["flood_exposure"].to_numpy(dtype=float)
    base_risk = data["infra_failure_index"].to_numpy(dtype=float)
    for mult, label, tip_year, pathway, trigger in [
        (
            1.10,
            "+10% Storm Intensity",
            "2032 (Near-Term)",
            "Accelerated Rehab & Smart Sensors",
            "Peak runoff +10% or 2 SSOs/yr in priority basin",
        ),
        (
            1.25,
            "+25% Storm Intensity",
            "2041 (Mid-Century)",
            "Green-Gray Retrofit + Lift-Station Hardening",
            "Flood exposure >= 0.55 in >30% of EJ tracts",
        ),
        (
            1.40,
            "+40% Storm Intensity",
            "2054 (Late-Century)",
            "Structural Expansion + Adaptive Buyouts",
            "Residual unmet risk exceeds 20% of baseline CIP",
        ),
    ]:
        stress_risk = np.clip(base_risk + 26.0 * (mult - 1.0) * base_flood, 0.0, 100.0)
        unmet_eq = float(np.sum(stress_risk[~eq_funded]))
        unmet_pct = float(100.0 * unmet_eq / max(np.sum(stress_risk), 1e-6))
        incremental_cost_m = float(np.sum(cost_m[(stress_risk >= 72.0) & (~eq_funded)]))
        dapp_rows.append(
            {
                "scenario": label,
                "storm_multiplier": mult,
                "mean_stressed_risk": round(float(np.mean(stress_risk)), 2),
                "high_risk_tracts_ge72": int(np.sum(stress_risk >= 72.0)),
                "unmet_risk_pct": round(unmet_pct, 1),
                "incremental_cip_usd_m": round(incremental_cost_m, 1),
                "estimated_tipping_window": tip_year,
                "adaptation_pathway": pathway,
                "trigger_indicator": trigger,
            }
        )

    dapp_df = pd.DataFrame(dapp_rows)

    return {
        "comparison_df": comparison_df,
        "allocations_df": allocations_df,
        "dapp_df": dapp_df,
        "pure_engineering": pure_sum,
        "equity_weighted": eq_sum,
        "budget_usd": float(budget_usd),
        "equity_weight": w_eq,
    }


__all__ = [
    "CV_FEATURES",
    "make_tract_vulnerability_dataset",
    "compute_morans_i",
    "compare_random_vs_spatial_cv",
    "split_conformal_risk_intervals",
    "optimize_equity_weighted_cip",
]
