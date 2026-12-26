"""Chapter 8: Subsurface Asset Intelligence & Condition Assessment.

Provides physical/spatial pipe covariate enrichment with DuckDB material summaries,
walk-forward pipe-break risk modeling (XGBoost + SHAP when available, with
scikit-learn HistGradientBoosting + permutation/ablation fallback), and
budget-constrained dig-once rehabilitation corridor optimization with Pareto curve.
"""

from __future__ import annotations

from typing import Any

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from geowater.datasets import RRWWA_EPSG_PROJ, make_rrwwa_pipe_network

try:
    import xgboost as xgb  # type: ignore[import-untyped]

    _HAS_XGB = True
except ImportError:
    xgb = None
    _HAS_XGB = False

try:
    import shap  # type: ignore[import-untyped]

    _HAS_SHAP = True
except ImportError:
    shap = None
    _HAS_SHAP = False


_MODEL_FEATURES = [
    "age_years",
    "age_index",
    "diameter_mm",
    "soil_corrosivity",
    "corrosivity_x_age",
    "traffic_aadt",
    "freeze_thaw_cycles",
    "prior_breaks",
    "pressure_surge_psi",
    "surge_severity",
    "cctv_pacp_score",
    "is_brittle_material",
]


def enrich_pipe_covariates(
    pipes_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Compute engineered physical/spatial risk indices and Consequence of Failure.

    Projects pipe geometries to ``EPSG:5070`` to compute exact segment lengths,
    derives age/corrosivity/surge interaction features and a 1-5 Consequence of
    Failure (CoF) score, and summarizes the network by pipe material via DuckDB.

    Parameters
    ----------
    pipes_gdf : gpd.GeoDataFrame or None, default=None
        Pipe network GeoDataFrame from :func:`make_rrwwa_pipe_network`.

    Returns
    -------
    tuple[gpd.GeoDataFrame, dict[str, Any]]
        ``(enriched_gdf, summary_dict)`` with engineered columns and a DuckDB
        material-level breakdown.
    """
    gdf = make_rrwwa_pipe_network() if pipes_gdf is None else pipes_gdf.copy()
    gdf_proj = gdf.to_crs(RRWWA_EPSG_PROJ)
    gdf["length_m"] = np.round(gdf_proj.geometry.length.to_numpy(dtype=float), 1)

    age = gdf["age_years"].to_numpy(dtype=float)
    age_span = max(float(age.max() - age.min()), 1.0)
    gdf["age_index"] = np.round((age - age.min()) / age_span, 4)

    brittle = gdf["material"].isin(["Cast Iron", "Vitrified Clay"]).astype(int)
    gdf["is_brittle_material"] = brittle
    gdf["corrosivity_x_age"] = np.round(gdf["soil_corrosivity"] * gdf["age_index"], 4)

    surge_norm = gdf["pressure_surge_psi"] / max(float(gdf["pressure_surge_psi"].max()), 1.0)
    gdf["surge_severity"] = np.round(surge_norm * (1.0 + 0.35 * brittle), 4)
    gdf["freeze_thaw_index"] = np.round(
        gdf["freeze_thaw_cycles"] / max(float(gdf["freeze_thaw_cycles"].max()), 1.0), 4
    )
    gdf["traffic_load_index"] = np.round(
        gdf["traffic_aadt"] / max(float(gdf["traffic_aadt"].max()), 1.0), 4
    )

    # Consequence of Failure (1.0 to 5.0)
    diam_norm = np.clip((gdf["diameter_mm"] - 150.0) / 750.0, 0.0, 1.0)
    crit_fac = gdf["near_critical_facility"].astype(float)
    asset_w = np.where(gdf["asset_type"] == "Trunk Sewer", 0.35, 0.25)
    raw_cof = 1.0 + 1.8 * diam_norm + 1.15 * crit_fac + 0.70 * gdf["traffic_load_index"] + asset_w
    gdf["cof_score"] = np.round(np.clip(raw_cof, 1.0, 5.0), 2)
    gdf["pipe_rehab_cost_usd"] = np.round(gdf["length_m"] * gdf["rehab_cost_usd_per_m"], 0)

    tab = gdf.drop(columns="geometry").copy()
    con = duckdb.connect(":memory:")
    try:
        con.register("pipes", tab)
        mat_df = con.execute(
            """
            SELECT
                material,
                COUNT(*) AS pipe_count,
                ROUND(SUM(length_m), 1) AS total_length_m,
                ROUND(AVG(age_years), 1) AS mean_age_yr,
                ROUND(100.0 * AVG(failed), 2) AS break_rate_pct,
                ROUND(AVG(cof_score), 2) AS mean_cof_score,
                ROUND(SUM(pipe_rehab_cost_usd), 0) AS total_rehab_cost_usd
            FROM pipes
            GROUP BY material
            ORDER BY break_rate_pct DESC
            """
        ).df()
    finally:
        con.close()

    summary: dict[str, Any] = {
        "n_pipes": int(len(gdf)),
        "total_length_km": round(float(gdf["length_m"].sum()) / 1000.0, 2),
        "overall_break_rate_pct": round(100.0 * float(gdf["failed"].mean()), 2),
        "mean_cof_score": round(float(gdf["cof_score"].mean()), 2),
        "total_rehab_cost_usd": round(float(gdf["pipe_rehab_cost_usd"].sum()), 0),
        "crs_projected": RRWWA_EPSG_PROJ,
        "material_summary": mat_df.to_dict(orient="records"),
        "material_summary_df": mat_df,
    }
    return gdf, summary


def train_pipe_break_model(
    pipes_gdf: gpd.GeoDataFrame | None = None,
    split_year: int = 2022,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a walk-forward pipe-break risk classifier with global & local explanations.

    Splits strictly by time (``record_year <= split_year`` train, ``> split_year``
    test), fits ``xgboost.XGBClassifier`` if installed else scikit-learn
    ``HistGradientBoostingClassifier`` with class-imbalance weighting, evaluates
    PR-AUC, ROC-AUC, Brier score, and Top-10% break capture rate, and produces
    SHAP or permutation/ablation attributions.

    Parameters
    ----------
    pipes_gdf : gpd.GeoDataFrame or None, default=None
        Raw or enriched pipe network GeoDataFrame.
    split_year : int, default=2022
        Maximum ``record_year`` included in training set.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    dict[str, Any]
        Model backend, evaluation metrics, scored DataFrame (including ``lof_prob``),
        feature importance table, and single-pipe local attribution for the
        highest-risk Cast Iron pipe.
    """
    enriched, _ = enrich_pipe_covariates(pipes_gdf)
    feature_cols = [c for c in _MODEL_FEATURES if c in enriched.columns]

    train_mask = enriched["record_year"] <= split_year
    test_mask = enriched["record_year"] > split_year
    train_df = enriched.loc[train_mask].copy()
    test_df = enriched.loc[test_mask].copy()

    X_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train = train_df["failed"].to_numpy(dtype=int)
    X_test = test_df[feature_cols].to_numpy(dtype=float)
    y_test = test_df["failed"].to_numpy(dtype=int)

    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    pos_weight = n_neg / n_pos

    if _HAS_XGB:
        model_backend = "xgboost"
        model = xgb.XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=seed,
        )
        model.fit(X_train, y_train)
    else:
        model_backend = "sklearn_hist_gbdt"
        sample_w = np.where(y_train == 1, pos_weight, 1.0)
        model = HistGradientBoostingClassifier(
            max_iter=180,
            max_depth=4,
            learning_rate=0.05,
            l2_regularization=1.0,
            random_state=seed,
        )
        model.fit(X_train, y_train, sample_weight=sample_w)

    test_prob = model.predict_proba(X_test)[:, 1]
    all_prob = model.predict_proba(enriched[feature_cols].to_numpy(dtype=float))[:, 1]

    pr_auc = float(average_precision_score(y_test, test_prob)) if y_test.sum() > 0 else 0.0
    roc_auc = float(roc_auc_score(y_test, test_prob)) if len(np.unique(y_test)) > 1 else 0.5
    brier = float(brier_score_loss(y_test, test_prob))

    # Top-10% break capture rate
    top_k = max(int(np.ceil(0.10 * len(test_prob))), 1)
    top_idx = np.argsort(-test_prob)[:top_k]
    total_test_breaks = int(y_test.sum())
    top_10_capture = float(y_test[top_idx].sum() / total_test_breaks) if total_test_breaks > 0 else 0.0

    scored_df = enriched.copy()
    scored_df["lof_prob"] = np.round(all_prob, 4)
    scored_df["bre"] = np.round(scored_df["lof_prob"] * scored_df["cof_score"], 4)
    scored_df["split"] = np.where(train_mask, "train", "test")

    # Select highest-risk Cast Iron pipe for local attribution
    ci_pool = scored_df[(scored_df["material"] == "Cast Iron") & (scored_df["split"] == "test")]
    if ci_pool.empty:
        ci_pool = scored_df[scored_df["material"] == "Cast Iron"]
    if ci_pool.empty:
        ci_pool = scored_df
    target_row = ci_pool.sort_values("lof_prob", ascending=False).iloc[0]
    x_target = target_row[feature_cols].to_numpy(dtype=float).reshape(1, -1)

    if _HAS_XGB and _HAS_SHAP:
        explain_method = "shap_tree_explainer"
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_test)
        mean_abs = np.abs(sv).mean(axis=0)
        fi_df = (
            pd.DataFrame({"feature": feature_cols, "importance": np.round(mean_abs, 5)})
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        local_sv = explainer.shap_values(x_target)[0]
        local_df = (
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "value": np.round(x_target[0], 3),
                    "contribution": np.round(local_sv, 5),
                }
            )
            .assign(abs_c=lambda d: d["contribution"].abs())
            .sort_values("abs_c", ascending=False)
            .drop(columns="abs_c")
            .reset_index(drop=True)
        )
    else:
        explain_method = "permutation_importance_plus_ablation"
        perm = permutation_importance(
            model,
            X_test,
            y_test,
            scoring="roc_auc" if len(np.unique(y_test)) > 1 else "neg_brier_score",
            n_repeats=8,
            random_state=seed,
        )
        fi_df = (
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "importance": np.round(perm.importances_mean, 5),
                    "std": np.round(perm.importances_std, 5),
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
        # Median-replacement local ablation on highest-risk Cast Iron pipe
        medians = np.median(X_train, axis=0)
        base_prob = float(target_row["lof_prob"])
        contribs = []
        for j in range(len(feature_cols)):
            x_pert = x_target.copy()
            x_pert[0, j] = medians[j]
            pert_prob = float(model.predict_proba(x_pert)[0, 1])
            contribs.append(base_prob - pert_prob)
        local_df = (
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "value": np.round(x_target[0], 3),
                    "baseline_median": np.round(medians, 3),
                    "contribution": np.round(contribs, 5),
                }
            )
            .assign(abs_c=lambda d: d["contribution"].abs())
            .sort_values("abs_c", ascending=False)
            .drop(columns="abs_c")
            .reset_index(drop=True)
        )

    return {
        "model_backend": model_backend,
        "explain_method": explain_method,
        "split_year": int(split_year),
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "train_break_rate": round(float(y_train.mean()), 4),
        "test_break_rate": round(float(y_test.mean()), 4),
        "metrics": {
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "brier_score": round(brier, 4),
            "top_10_capture_rate": round(top_10_capture, 4),
        },
        "scored_df": scored_df,
        "feature_importances_df": fi_df,
        "highest_risk_pipe": {
            "pipe_id": str(target_row["pipe_id"]),
            "material": str(target_row["material"]),
            "age_years": int(target_row["age_years"]),
            "diameter_mm": int(target_row["diameter_mm"]),
            "lof_prob": float(target_row["lof_prob"]),
            "cof_score": float(target_row["cof_score"]),
            "bre": float(target_row["bre"]),
            "record_year": int(target_row["record_year"]),
        },
        "local_attribution_df": local_df,
        "feature_cols": feature_cols,
    }


def _greedy_select_corridors(
    corridors_df: pd.DataFrame,
    budget_usd: float,
) -> tuple[list[str], float, float]:
    """Greedy selection maximizing risk-reduction (BRE) per dollar under budget."""
    ranked = corridors_df.sort_values("risk_reduction_per_million", ascending=False)
    spent = 0.0
    bre_reduced = 0.0
    selected_ids: list[str] = []
    for _, row in ranked.iterrows():
        cost = float(row["corridor_cost_usd"])
        if spent + cost <= budget_usd:
            selected_ids.append(str(row["corridor_id"]))
            spent += cost
            bre_reduced += float(row["total_bre"])
    return selected_ids, spent, bre_reduced


def compute_bre_and_optimize_corridors(
    scored_df: pd.DataFrame | gpd.GeoDataFrame,
    annual_budget_usd: float = 2_500_000.0,
    rehab_scope_fraction: float = 0.06,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute BRE, bundle pipes into dig-once corridors, and optimize CIP selection.

    Because the synthetic RRWWA network represents ~1 km arterial main segments
    (full replacement ~$6.4M–$14.1M per corridor), ``rehab_scope_fraction``
    models targeted priority-block / trenchless spot-lining within each dig-once
    corridor so realistic annual CIP budgets ($0.5M–$6.0M) select a portfolio
    of high-efficiency corridors.

    Parameters
    ----------
    scored_df : pd.DataFrame or gpd.GeoDataFrame
        Output ``scored_df`` from :func:`train_pipe_break_model` containing
        ``lof_prob``, ``cof_score``, ``corridor_id``, ``length_m``, and
        ``rehab_cost_usd_per_m``.
    annual_budget_usd : float, default=2_500_000.0
        Available annual capital rehabilitation budget in USD.
    rehab_scope_fraction : float, default=0.06
        Fraction of total corridor length targeted for immediate dig-once
        trenchless/spot rehabilitation (set to ``1.0`` for full replacement).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]
        ``(corridors_df, budget_curve_df, summary_dict)`` where
        ``budget_curve_df`` spans ``$0.5M`` to ``$6.0M``.
    """
    df = scored_df.drop(columns="geometry", errors="ignore").copy()
    if "lof_prob" not in df.columns:
        raise ValueError("scored_df must contain 'lof_prob' column.")
    if "cof_score" not in df.columns:
        raise ValueError("scored_df must contain 'cof_score' column.")
    if "pipe_rehab_cost_usd" not in df.columns:
        df["pipe_rehab_cost_usd"] = df["length_m"] * df["rehab_cost_usd_per_m"]

    df["bre"] = df["lof_prob"] * df["cof_score"]

    corridors = (
        df.groupby("corridor_id", as_index=False)
        .agg(
            pipe_count=("pipe_id", "count"),
            total_length_m=("length_m", "sum"),
            mean_lof=("lof_prob", "mean"),
            mean_cof=("cof_score", "mean"),
            total_bre=("bre", "sum"),
            full_replacement_cost_usd=("pipe_rehab_cost_usd", "sum"),
            high_risk_pipes=("lof_prob", lambda s: int((s >= 0.60).sum())),
        )
    )
    corridors["total_length_m"] = corridors["total_length_m"].round(1)
    corridors["mean_lof"] = corridors["mean_lof"].round(4)
    corridors["mean_cof"] = corridors["mean_cof"].round(2)
    corridors["total_bre"] = corridors["total_bre"].round(3)
    corridors["full_replacement_cost_usd"] = corridors["full_replacement_cost_usd"].round(0)
    corridors["corridor_cost_usd"] = np.round(
        corridors["full_replacement_cost_usd"] * float(rehab_scope_fraction), 0
    )
    corridors["risk_reduction_per_million"] = np.round(
        corridors["total_bre"] / (corridors["corridor_cost_usd"].clip(lower=1.0) / 1_000_000.0),
        3,
    )

    selected_ids, spent, bre_reduced = _greedy_select_corridors(corridors, annual_budget_usd)
    corridors["selected"] = corridors["corridor_id"].isin(selected_ids)
    corridors = corridors.sort_values(
        ["selected", "risk_reduction_per_million"], ascending=[False, False]
    ).reset_index(drop=True)

    total_system_bre = float(corridors["total_bre"].sum())

    # Pareto frontier budget curve from $0.5M to $6.0M
    budgets = np.linspace(500_000.0, 6_000_000.0, 12)
    curve_rows = []
    for b in budgets:
        sel_ids, b_spent, b_bre = _greedy_select_corridors(corridors, float(b))
        curve_rows.append(
            {
                "budget_usd": float(b),
                "budget_musd": round(float(b) / 1_000_000.0, 2),
                "spent_usd": round(b_spent, 0),
                "corridors_selected": len(sel_ids),
                "bre_reduced": round(b_bre, 3),
                "pct_system_bre_reduced": round(100.0 * b_bre / max(total_system_bre, 1e-6), 2),
            }
        )
    budget_curve_df = pd.DataFrame(curve_rows)

    summary: dict[str, Any] = {
        "annual_budget_usd": float(annual_budget_usd),
        "rehab_scope_fraction": float(rehab_scope_fraction),
        "cost_basis": (
            f"Targeted dig-once rehab ({rehab_scope_fraction:.0%} of corridor length)"
            if rehab_scope_fraction < 1.0
            else "Full corridor replacement (100% of corridor length)"
        ),
        "total_corridors": int(len(corridors)),
        "selected_corridors": len(selected_ids),
        "selected_corridor_ids": selected_ids,
        "budget_spent_usd": round(spent, 0),
        "budget_remaining_usd": round(annual_budget_usd - spent, 0),
        "total_system_bre": round(total_system_bre, 3),
        "bre_reduced": round(bre_reduced, 3),
        "pct_system_bre_reduced": round(100.0 * bre_reduced / max(total_system_bre, 1e-6), 2),
    }
    return corridors, budget_curve_df, summary
