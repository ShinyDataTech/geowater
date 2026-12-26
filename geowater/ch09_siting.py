"""Chapter 9: Wastewater Treatment Plants, Outfalls & Biosolids Siting.

Implements exact AHP principal-eigenvector weighting with consistency checking,
two-stage MCDA pump-station siting with GIS exclusion buffers and sensitivity
tornado analysis, 1D/2D outfall plume mixing-zone decay, and EPA Part 503
biosolids site screening with NetworkX least-cost haul routing.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point, Polygon

from geowater.datasets import RRWWA_EPSG_GEO, RRWWA_EPSG_PROJ

# Standard Saaty Random Index table for matrices of size 1..10
_SAATY_RI = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}

_DEFAULT_CRITERIA = [
    "hydraulic_proximity",
    "elevation_head",
    "parcel_cost",
    "ej_score",
    "road_access",
]


def compute_ahp_weights(pairwise_matrix: np.ndarray | list[list[float]]) -> dict[str, Any]:
    """Compute exact AHP principal eigenvector weights and Saaty consistency ratio.

    Parameters
    ----------
    pairwise_matrix : array-like
        Square positive reciprocal matrix of shape ``(n, n)``.

    Returns
    -------
    dict[str, Any]
        Dictionary with ``weights`` (np.ndarray summing to 1), ``lambda_max``,
        ``ci``, ``ri``, ``cr``, ``is_consistent`` (``CR < 0.10``), and
        ``n_criteria``.
    """
    A = np.asarray(pairwise_matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("pairwise_matrix must be a square 2D matrix.")
    n = A.shape[0]
    if n < 1:
        raise ValueError("pairwise_matrix must be non-empty.")

    eigvals, eigvecs = np.linalg.eig(A)
    max_idx = int(np.argmax(np.real(eigvals)))
    lambda_max = float(np.real(eigvals[max_idx]))
    principal = np.real(eigvecs[:, max_idx])
    if principal.sum() < 0:
        principal = -principal
    principal = np.abs(principal)
    weights = principal / np.sum(principal)

    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = _SAATY_RI.get(n, 1.49)
    cr = ci / ri if ri > 0 else 0.0

    return {
        "weights": np.round(weights, 5),
        "lambda_max": round(lambda_max, 5),
        "ci": round(float(ci), 5),
        "ri": round(float(ri), 2),
        "cr": round(float(cr), 5),
        "is_consistent": bool(cr < 0.10),
        "n_criteria": int(n),
    }


def site_pump_station_mcda(
    weights: dict[str, float] | np.ndarray | list[float] | None = None,
    odor_buffer_m: float = 250.0,
    wetland_buffer_m: float = 50.0,
    seed: int = 42,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]]:
    """Perform two-stage GIS exclusion + weighted MCDA siting for a pump station.

    Synthesizes candidate parcels, wetland/floodway polygons, residential zones,
    and a trunk interceptor in ``EPSG:4326``, reprojects to ``EPSG:5070``, applies
    Stage-1 hard exclusion buffers, scores surviving sites via Stage-2 weighted
    criteria, and runs a ±20% weight sensitivity tornado analysis.

    Parameters
    ----------
    weights : dict, array-like, or None, default=None
        Criterion weights for ``hydraulic_proximity``, ``elevation_head``,
        ``parcel_cost``, ``ej_score``, and ``road_access``. Normalized to sum to 1.
        Defaults to AHP-consistent weights.
    odor_buffer_m : float, default=250.0
        Minimum required setback from residential zones in meters.
    wetland_buffer_m : float, default=50.0
        Minimum required setback from wetlands/floodways in meters.
    seed : int, default=42
        Random seed for deterministic parcel attributes.

    Returns
    -------
    tuple[gpd.GeoDataFrame, pd.DataFrame, dict[str, Any]]
        ``(candidates_gdf, sensitivity_df, summary_dict)``.
    """
    rng = np.random.default_rng(seed)

    if weights is None:
        w_vec = np.array([0.34, 0.24, 0.18, 0.14, 0.10], dtype=float)
    elif isinstance(weights, dict):
        w_vec = np.array([float(weights.get(c, 0.0)) for c in _DEFAULT_CRITERIA], dtype=float)
    else:
        w_vec = np.asarray(weights, dtype=float)
    if len(w_vec) != len(_DEFAULT_CRITERIA) or w_vec.sum() <= 0:
        raise ValueError(f"weights must provide 5 positive values for {_DEFAULT_CRITERIA}.")
    w_vec = w_vec / w_vec.sum()
    w_map = dict(zip(_DEFAULT_CRITERIA, w_vec))

    # Trunk interceptor corridor running WSW -> ENE through RRWWA valley
    interceptor = gpd.GeoDataFrame(
        {"asset": ["Main Trunk Interceptor"]},
        geometry=[LineString([(-90.245, 38.610), (-90.205, 38.622), (-90.160, 38.634)])],
        crs=RRWWA_EPSG_GEO,
    )

    # Wetland / floodway polygons
    wetlands = gpd.GeoDataFrame(
        {"name": ["Mill Creek Wetland", "Southbend Floodway"]},
        geometry=[
            Polygon([(-90.232, 38.615), (-90.220, 38.615), (-90.220, 38.624), (-90.232, 38.624)]),
            Polygon([(-90.182, 38.624), (-90.171, 38.624), (-90.171, 38.632), (-90.182, 38.632)]),
        ],
        crs=RRWWA_EPSG_GEO,
    )

    # Residential zones requiring odor buffer
    residential = gpd.GeoDataFrame(
        {"zone": ["Oakwood Residential", "Northside Homes"]},
        geometry=[
            Polygon([(-90.214, 38.628), (-90.201, 38.628), (-90.201, 38.636), (-90.214, 38.636)]),
            Polygon([(-90.195, 38.612), (-90.183, 38.612), (-90.183, 38.619), (-90.195, 38.619)]),
        ],
        crs=RRWWA_EPSG_GEO,
    )

    # 14 candidate pump-station parcels across the service area
    coords = [
        (-90.238, 38.612), (-90.226, 38.619), (-90.219, 38.609), (-90.209, 38.631),
        (-90.203, 38.620), (-90.197, 38.624), (-90.190, 38.615), (-90.186, 38.634),
        (-90.176, 38.628), (-90.170, 38.617), (-90.165, 38.630), (-90.162, 38.637),
        (-90.215, 38.618), (-90.192, 38.628),
    ]
    n = len(coords)
    cand_geo = gpd.GeoDataFrame(
        {
            "site_id": [f"CAND-{i+1:02d}" for i in range(n)],
            "elev_m": np.round(rng.uniform(131.0, 148.0, size=n), 1),
            "land_cost_usd": np.round(rng.uniform(180_000, 920_000, size=n), -3),
            "ej_score_raw": np.round(rng.uniform(0.25, 0.95, size=n), 3),
            "road_dist_m": np.round(rng.uniform(15.0, 420.0, size=n), 1),
        },
        geometry=[Point(lon, lat) for lon, lat in coords],
        crs=RRWWA_EPSG_GEO,
    )

    # Reproject all layers to EPSG:5070 for metric buffer & distance analysis
    cand = cand_geo.to_crs(RRWWA_EPSG_PROJ)
    interceptor_p = interceptor.to_crs(RRWWA_EPSG_PROJ)
    wetlands_p = wetlands.to_crs(RRWWA_EPSG_PROJ)
    residential_p = residential.to_crs(RRWWA_EPSG_PROJ)

    wetland_union = wetlands_p.geometry.union_all()
    residential_union = residential_p.geometry.union_all()
    interceptor_geom = interceptor_p.geometry.union_all()

    cand["dist_to_wetland_m"] = np.round(cand.geometry.distance(wetland_union), 1)
    cand["dist_to_residential_m"] = np.round(cand.geometry.distance(residential_union), 1)
    cand["dist_to_interceptor_m"] = np.round(cand.geometry.distance(interceptor_geom), 1)

    excl_wetland = cand["dist_to_wetland_m"] < wetland_buffer_m
    excl_odor = cand["dist_to_residential_m"] < odor_buffer_m
    cand["excluded"] = excl_wetland | excl_odor

    reasons = []
    for ew, eo in zip(excl_wetland, excl_odor):
        if ew and eo:
            reasons.append("Wetland + Odor Buffer")
        elif ew:
            reasons.append("Wetland/Floodway Buffer")
        elif eo:
            reasons.append("Residential Odor Buffer")
        else:
            reasons.append("Eligible")
    cand["exclusion_reason"] = reasons

    # Stage-2 criterion normalization [0, 1] (higher = better)
    def _norm(vals: pd.Series, invert: bool = False) -> np.ndarray:
        arr = vals.to_numpy(dtype=float)
        span = max(float(arr.max() - arr.min()), 1e-6)
        s = (arr - arr.min()) / span
        return (1.0 - s) if invert else s

    cand["c_hydraulic_proximity"] = np.round(_norm(cand["dist_to_interceptor_m"], invert=True), 4)
    cand["c_elevation_head"] = np.round(_norm(cand["elev_m"], invert=True), 4)
    cand["c_parcel_cost"] = np.round(_norm(cand["land_cost_usd"], invert=True), 4)
    cand["c_ej_score"] = np.round(_norm(cand["ej_score_raw"], invert=False), 4)
    cand["c_road_access"] = np.round(_norm(cand["road_dist_m"], invert=True), 4)

    def _compute_scores(weights_dict: dict[str, float]) -> np.ndarray:
        total = np.zeros(len(cand), dtype=float)
        for crit, wt in weights_dict.items():
            total += wt * cand[f"c_{crit}"].to_numpy(dtype=float)
        return total

    cand["suitability_score"] = np.round(_compute_scores(w_map), 4)
    cand["rank"] = pd.NA
    elig_idx = cand.index[~cand["excluded"]]
    if len(elig_idx) > 0:
        ranks = cand.loc[elig_idx, "suitability_score"].rank(ascending=False, method="min").astype(int)
        cand.loc[elig_idx, "rank"] = ranks

    cand = cand.sort_values(["excluded", "suitability_score"], ascending=[True, False]).reset_index(drop=True)
    # Add lat/lon back for easy web-map rendering
    geo_back = cand.to_crs(RRWWA_EPSG_GEO)
    cand["lon"] = np.round(geo_back.geometry.x, 6)
    cand["lat"] = np.round(geo_back.geometry.y, 6)

    # ±20% weight sensitivity tornado analysis on eligible top site
    sens_rows: list[dict[str, Any]] = []
    elig_df = cand[~cand["excluded"]].copy()
    if len(elig_df) > 0:
        base_top_id = str(elig_df.iloc[0]["site_id"])
        base_top_score = float(elig_df.iloc[0]["suitability_score"])
        for crit in _DEFAULT_CRITERIA:
            for pct_label, mult in [("-20%", 0.80), ("+20%", 1.20)]:
                w_pert = w_map.copy()
                w_pert[crit] = w_map[crit] * mult
                w_sum = sum(w_pert.values())
                w_pert = {k: v / w_sum for k, v in w_pert.items()}
                scores = _compute_scores(w_pert)
                elig_scores = scores[~cand["excluded"].to_numpy()]
                new_top_pos = int(np.argmax(elig_scores))
                new_top_id = str(elig_df.iloc[new_top_pos]["site_id"])
                base_pos = int(np.where(elig_df["site_id"] == base_top_id)[0][0])
                new_score_for_base = float(elig_scores[base_pos])
                sens_rows.append(
                    {
                        "criterion": crit,
                        "perturbation": pct_label,
                        "weight_perturbed": round(w_pert[crit], 4),
                        "top_site_score": round(new_score_for_base, 4),
                        "score_delta": round(new_score_for_base - base_top_score, 4),
                        "winner_site_id": new_top_id,
                        "rank_flipped": bool(new_top_id != base_top_id),
                    }
                )
    sensitivity_df = pd.DataFrame(sens_rows)

    summary: dict[str, Any] = {
        "n_candidates": int(len(cand)),
        "eligible_count": int((~cand["excluded"]).sum()),
        "excluded_count": int(cand["excluded"].sum()),
        "odor_buffer_m": float(odor_buffer_m),
        "wetland_buffer_m": float(wetland_buffer_m),
        "weights": {k: round(float(v), 4) for k, v in w_map.items()},
        "best_site_id": str(elig_df.iloc[0]["site_id"]) if len(elig_df) > 0 else None,
        "best_site_score": round(float(elig_df.iloc[0]["suitability_score"]), 4) if len(elig_df) > 0 else None,
        "any_rank_flip": bool(sensitivity_df["rank_flipped"].any()) if not sensitivity_df.empty else False,
    }
    return cand, sensitivity_df, summary


def model_outfall_plume_decay(
    distances_m: np.ndarray | list[float] | None = None,
    effluent_temp_excess_c: float = 6.5,
    effluent_turbidity_ntu: float = 18.0,
    dispersion_coeff: float = 0.0085,
    river_velocity_ms: float = 0.45,
) -> pd.DataFrame:
    """Model 1D advection-dispersion plume decay and 2D mixing-zone width downstream.

    Computes centerline thermal excess (``delta_T_c``), turbidity (``turbidity_ntu``),
    Gaussian plume half-width, mixing-zone edge excess, and regulatory compliance
    (``delta_T_c <= 2.8 C`` and ``turbidity_ntu <= 5.0 NTU`` beyond 100 m mixing zone,
    or within mixing-zone criteria).

    Parameters
    ----------
    distances_m : array-like or None, default=None
        Downstream distances from outfall diffuser in meters.
        Defaults to ``0..500 m`` in 25 m increments.
    effluent_temp_excess_c : float, default=6.5
        Initial effluent temperature excess above ambient river temperature (deg C).
    effluent_turbidity_ntu : float, default=18.0
        Initial effluent turbidity excess above ambient river turbidity (NTU).
    dispersion_coeff : float, default=0.0085
        Bulk decay / longitudinal dispersion-dilution parameter (1/m).
    river_velocity_ms : float, default=0.45
        Receiving river mean velocity (m/s).

    Returns
    -------
    pd.DataFrame
        Columns: ``distance_m``, ``travel_time_s``, ``delta_T_c``,
        ``turbidity_ntu``, ``plume_half_width_m``, ``edge_delta_T_c``,
        ``mixing_zone_compliant``.
    """
    if distances_m is None:
        dist = np.arange(0.0, 525.0, 25.0)
    else:
        dist = np.asarray(distances_m, dtype=float)

    vel = max(float(river_velocity_ms), 0.05)
    travel_time_s = dist / vel
    # Combined exponential thermal cooling + turbulent dilution scaled by velocity
    eff_k = dispersion_coeff * (0.45 / vel) ** 0.35
    delta_t = effluent_temp_excess_c * np.exp(-eff_k * dist) / np.sqrt(1.0 + 0.012 * dist)
    turb = effluent_turbidity_ntu * np.exp(-0.82 * eff_k * dist) / np.sqrt(1.0 + 0.010 * dist)

    # 2D Gaussian lateral spreading sigma_y ~ sqrt(2 * D_y * t)
    d_y = 0.06 * vel
    sigma_y = np.sqrt(4.0 + 2.0 * d_y * travel_time_s)
    plume_half_width = 2.0 * sigma_y  # 95% mass contour half-width
    # Lateral edge excess at y = 1.5 * sigma_y
    edge_delta_t = delta_t * np.exp(-0.5 * (1.5**2))

    # Typical state mixing-zone criterion: delta_T <= 2.8 C & turbidity <= 5.0 NTU
    compliant = (delta_t <= 2.8) & (turb <= 5.0)

    return pd.DataFrame(
        {
            "distance_m": np.round(dist, 1),
            "travel_time_s": np.round(travel_time_s, 1),
            "delta_T_c": np.round(delta_t, 3),
            "turbidity_ntu": np.round(turb, 3),
            "plume_half_width_m": np.round(plume_half_width, 2),
            "edge_delta_T_c": np.round(edge_delta_t, 3),
            "mixing_zone_compliant": compliant,
        }
    )


def screen_biosolids_sites_part503(
    max_slope_pct: float = 8.0,
    stream_setback_m: float = 60.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Screen 25 agricultural parcels against EPA Part 503 rules and compute haul routing.

    Applies slope, stream setback, potable well buffer, and soil drainage
    constraints, then computes least-cost haul distance and round-trip CO2
    emissions from ``Southbend_WWTP`` using ``networkx.shortest_path_length``
    over a synthetic RRWWA road network graph.

    Parameters
    ----------
    max_slope_pct : float, default=8.0
        Maximum allowable land slope percentage for surface biosolids application.
    stream_setback_m : float, default=60.0
        Minimum setback distance to surface streams in meters.
    seed : int, default=42
        Random seed for deterministic parcel and road network synthesis.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``sites_df``, ``eligible_count``, ``best_site``,
        ``graph_stats``, and ``summary``.
    """
    rng = np.random.default_rng(seed)
    n_sites = 25
    well_buffer_min_m = 100.0
    diesel_co2_kg_per_km = 1.61  # Heavy-duty Class 8 tanker/dump truck
    haul_cost_per_km_usd = 3.85

    # Build synthetic RRWWA highway/rural arterial network graph
    G = nx.Graph()
    hubs = ["Southbend_WWTP", "J1_North", "J2_East", "J3_South", "J4_West", "J5_Ridge", "J6_Valley"]
    hub_edges = [
        ("Southbend_WWTP", "J1_North", 6.2),
        ("Southbend_WWTP", "J2_East", 8.4),
        ("Southbend_WWTP", "J3_South", 5.5),
        ("Southbend_WWTP", "J4_West", 7.1),
        ("J1_North", "J5_Ridge", 9.0),
        ("J2_East", "J5_Ridge", 7.8),
        ("J2_East", "J6_Valley", 8.1),
        ("J3_South", "J6_Valley", 6.9),
        ("J4_West", "J5_Ridge", 8.6),
        ("J4_West", "J3_South", 6.4),
    ]
    for h in hubs:
        G.add_node(h, node_type="hub")
    for u, v, d_km in hub_edges:
        G.add_edge(u, v, distance_km=d_km)

    drainage_classes = ["Well Drained", "Moderately Well Drained", "Somewhat Poorly Drained", "Very Poorly Drained"]
    rows: list[dict[str, Any]] = []
    for i in range(n_sites):
        sid = f"AG-{i+1:02d}"
        slope_pct = round(float(rng.uniform(1.0, 12.5)), 2)
        stream_dist = round(float(rng.uniform(25.0, 260.0)), 1)
        well_dist = round(float(rng.uniform(65.0, 420.0)), 1)
        drainage = str(rng.choice(drainage_classes, p=[0.40, 0.30, 0.16, 0.14]))
        area_ha = round(float(rng.uniform(18.0, 110.0)), 1)

        # Attach parcel to 1 or 2 road junctions
        attached = rng.choice(hubs[1:], size=2, replace=False)
        G.add_node(sid, node_type="parcel")
        G.add_edge(sid, str(attached[0]), distance_km=round(float(rng.uniform(2.0, 11.5)), 2))
        G.add_edge(sid, str(attached[1]), distance_km=round(float(rng.uniform(4.5, 16.0)), 2))

        one_way_km = float(nx.shortest_path_length(G, source="Southbend_WWTP", target=sid, weight="distance_km"))
        route = nx.shortest_path(G, source="Southbend_WWTP", target=sid, weight="distance_km")
        round_trip_km = 2.0 * one_way_km

        pass_slope = slope_pct <= max_slope_pct
        pass_stream = stream_dist >= stream_setback_m
        pass_well = well_dist >= well_buffer_min_m
        pass_drainage = drainage != "Very Poorly Drained"
        eligible = pass_slope and pass_stream and pass_well and pass_drainage

        rows.append(
            {
                "site_id": sid,
                "area_ha": area_ha,
                "slope_pct": slope_pct,
                "stream_setback_m": stream_dist,
                "well_buffer_m": well_dist,
                "soil_drainage": drainage,
                "pass_slope": pass_slope,
                "pass_stream": pass_stream,
                "pass_well": pass_well,
                "pass_drainage": pass_drainage,
                "part503_eligible": eligible,
                "haul_one_way_km": round(one_way_km, 2),
                "haul_round_trip_km": round(round_trip_km, 2),
                "haul_cost_usd_per_load": round(round_trip_km * haul_cost_per_km_usd, 2),
                "co2_kg_round_trip": round(round_trip_km * diesel_co2_kg_per_km, 2),
                "route": " -> ".join(route),
            }
        )

    sites_df = (
        pd.DataFrame(rows)
        .sort_values(["part503_eligible", "haul_one_way_km"], ascending=[False, True])
        .reset_index(drop=True)
    )
    elig = sites_df[sites_df["part503_eligible"]]
    best_site = elig.iloc[0].to_dict() if not elig.empty else None

    return {
        "sites_df": sites_df,
        "eligible_count": int(len(elig)),
        "excluded_count": int(len(sites_df) - len(elig)),
        "best_site": best_site,
        "graph_stats": {
            "nodes": int(G.number_of_nodes()),
            "edges": int(G.number_of_edges()),
            "source_node": "Southbend_WWTP",
        },
        "summary": {
            "max_slope_pct": float(max_slope_pct),
            "stream_setback_m": float(stream_setback_m),
            "well_buffer_min_m": well_buffer_min_m,
            "total_eligible_area_ha": round(float(elig["area_ha"].sum()), 1) if not elig.empty else 0.0,
            "mean_eligible_haul_km": round(float(elig["haul_one_way_km"].mean()), 2) if not elig.empty else None,
            "mean_eligible_co2_kg": round(float(elig["co2_kg_round_trip"].mean()), 2) if not elig.empty else None,
        },
    }
