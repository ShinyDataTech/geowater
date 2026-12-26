"""Chapter 1: GeoAI for Water & Wastewater Utilities.

Provides readiness scoring (Technology Acceptance Model / TAM), Nyquist-based
open-sensor resolution matching, RRWWA pump-station flood exposure summaries,
and interactive Folium / Leafmap split-map utilities.
"""

from __future__ import annotations

from typing import Any

import folium
import geopandas as gpd
import numpy as np
import pandas as pd

from geowater.datasets import RRWWA_CENTER, make_rrwwa_pump_stations

try:
    import leafmap.foliumap as _leafmap_foliumap
except ImportError:  # pragma: no cover - optional fallback
    _leafmap_foliumap = None


DEFAULT_TAM_USE_CASES: list[dict[str, Any]] = [
    {
        "use_case": "Flood SAR Mapping",
        "chapter": "Ch 05",
        "domain": "Flood Resilience",
        "perceived_usefulness": 4.8,
        "perceived_ease_of_use": 4.2,
        "data_readiness": 4.6,
        "pe_interpretability": 4.4,
        "licensing_savings": 4.7,
        "cybersecurity_posture": 4.5,
        "est_annual_benefit_usd": 420_000,
        "est_effort_months": 3,
    },
    {
        "use_case": "I&I Imperviousness Tracking",
        "chapter": "Ch 07",
        "domain": "Collection Systems",
        "perceived_usefulness": 4.5,
        "perceived_ease_of_use": 4.1,
        "data_readiness": 4.3,
        "pe_interpretability": 4.5,
        "licensing_savings": 4.2,
        "cybersecurity_posture": 4.4,
        "est_annual_benefit_usd": 380_000,
        "est_effort_months": 4,
    },
    {
        "use_case": "Pipe-Break Risk",
        "chapter": "Ch 08",
        "domain": "Asset Management",
        "perceived_usefulness": 4.9,
        "perceived_ease_of_use": 3.4,
        "data_readiness": 3.6,
        "pe_interpretability": 4.1,
        "licensing_savings": 4.0,
        "cybersecurity_posture": 3.8,
        "est_annual_benefit_usd": 760_000,
        "est_effort_months": 6,
    },
    {
        "use_case": "Detention Pond Segmentation",
        "chapter": "Ch 06",
        "domain": "Stormwater",
        "perceived_usefulness": 4.1,
        "perceived_ease_of_use": 3.8,
        "data_readiness": 4.0,
        "pe_interpretability": 4.2,
        "licensing_savings": 4.5,
        "cybersecurity_posture": 4.3,
        "est_annual_benefit_usd": 240_000,
        "est_effort_months": 4,
    },
    {
        "use_case": "Clearwater HAB Monitoring",
        "chapter": "Ch 10",
        "domain": "Water Quality",
        "perceived_usefulness": 4.4,
        "perceived_ease_of_use": 3.7,
        "data_readiness": 3.8,
        "pe_interpretability": 3.9,
        "licensing_savings": 4.4,
        "cybersecurity_posture": 4.2,
        "est_annual_benefit_usd": 310_000,
        "est_effort_months": 5,
    },
    {
        "use_case": "Pump Station Siting",
        "chapter": "Ch 09",
        "domain": "Capital Planning",
        "perceived_usefulness": 4.0,
        "perceived_ease_of_use": 4.0,
        "data_readiness": 3.5,
        "pe_interpretability": 4.6,
        "licensing_savings": 3.6,
        "cybersecurity_posture": 4.1,
        "est_annual_benefit_usd": 290_000,
        "est_effort_months": 5,
    },
    {
        "use_case": "Groundwater Zonation",
        "chapter": "Ch 11",
        "domain": "Source Water",
        "perceived_usefulness": 3.6,
        "perceived_ease_of_use": 3.0,
        "data_readiness": 2.9,
        "pe_interpretability": 3.2,
        "licensing_savings": 3.5,
        "cybersecurity_posture": 3.9,
        "est_annual_benefit_usd": 210_000,
        "est_effort_months": 8,
    },
    {
        "use_case": "Guardrailed GeoAgent",
        "chapter": "Ch 14",
        "domain": "Digital Twin & Ops",
        "perceived_usefulness": 4.6,
        "perceived_ease_of_use": 2.6,
        "data_readiness": 2.7,
        "pe_interpretability": 2.9,
        "licensing_savings": 3.2,
        "cybersecurity_posture": 2.4,
        "est_annual_benefit_usd": 520_000,
        "est_effort_months": 10,
    },
]

_DEFAULT_TAM_WEIGHTS: dict[str, float] = {
    "perceived_usefulness": 0.25,
    "perceived_ease_of_use": 0.15,
    "data_readiness": 0.20,
    "pe_interpretability": 0.15,
    "licensing_savings": 0.10,
    "cybersecurity_posture": 0.15,
}

_OPEN_SENSOR_CATALOG: list[dict[str, Any]] = [
    {
        "sensor": "UAV / LiDAR",
        "provider": "Utility / USGS 3DEP",
        "modality": "Active LiDAR / RGB",
        "spatial_res_m": 0.15,
        "revisit_hours": 168.0,
        "primary_water_use": "Culverts, berms, inlets, detention pond bathymetry",
    },
    {
        "sensor": "NAIP",
        "provider": "USDA Farm Service Agency",
        "modality": "Optical Aerial (4-band)",
        "spatial_res_m": 0.6,
        "revisit_hours": 17520.0,
        "primary_water_use": "Detention ponds, imperviousness, lot-level green infrastructure",
    },
    {
        "sensor": "Sentinel-2",
        "provider": "ESA Copernicus",
        "modality": "Multispectral Optical (13-band)",
        "spatial_res_m": 10.0,
        "revisit_hours": 120.0,
        "primary_water_use": "MNDWI flood confirmation, NDCI algal blooms, I&I change",
    },
    {
        "sensor": "Sentinel-1 SAR",
        "provider": "ESA Copernicus",
        "modality": "C-Band SAR (VV/VH)",
        "spatial_res_m": 10.0,
        "revisit_hours": 144.0,
        "primary_water_use": "All-weather flood extent, oil spills, wet soils",
    },
    {
        "sensor": "Landsat 8/9",
        "provider": "USGS / NASA",
        "modality": "Optical + Thermal (OLI/TIRS)",
        "spatial_res_m": 30.0,
        "revisit_hours": 192.0,
        "primary_water_use": "Multi-decade imperviousness, thermal plumes, turbidity",
    },
    {
        "sensor": "Sentinel-3 OLCI",
        "provider": "ESA Copernicus",
        "modality": "Ocean/Land Color (21-band)",
        "spatial_res_m": 300.0,
        "revisit_hours": 24.0,
        "primary_water_use": "Daily reservoir cyanobacterial bloom & chlorophyll tracking",
    },
    {
        "sensor": "NASA EMIT",
        "provider": "NASA JPL",
        "modality": "Hyperspectral (285-band)",
        "spatial_res_m": 60.0,
        "revisit_hours": 240.0,
        "primary_water_use": "Pigment unmixing, phycocyanin, mineral & sediment typing",
    },
    {
        "sensor": "GRACE",
        "provider": "NASA / GFZ (GRACE-FO)",
        "modality": "Gravimetry",
        "spatial_res_m": 300_000.0,
        "revisit_hours": 720.0,
        "primary_water_use": "Regional aquifer storage anomaly & multi-year depletion",
    },
]


def compute_tam_readiness_scorecard(
    use_cases: list[dict[str, Any]] | pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute a weighted Technology Acceptance Model (TAM) readiness scorecard.

    Scores each candidate utility GeoAI use case across six engineering and
    governance dimensions (1--5 Likert scale), normalizes weights to sum to 1.0,
    computes a 0--100 ``composite_score``, and assigns deployment wave tiers.

    Parameters
    ----------
    use_cases : list[dict] or pd.DataFrame, optional
        Candidate use cases containing ``use_case`` and the six scoring columns:
        ``perceived_usefulness``, ``perceived_ease_of_use``, ``data_readiness``,
        ``pe_interpretability``, ``licensing_savings``, and
        ``cybersecurity_posture``. Defaults to ``DEFAULT_TAM_USE_CASES``.
    weights : dict[str, float], optional
        Dimension weights (must be non-negative and sum to > 0). Normalized
        internally. Defaults to balanced utility governance weights.

    Returns
    -------
    pd.DataFrame
        Ranked DataFrame sorted descending by ``composite_score`` with added
        columns ``composite_score``, ``priority_tier``, and ``rank``.
    """
    if use_cases is None:
        df = pd.DataFrame(DEFAULT_TAM_USE_CASES)
    elif isinstance(use_cases, pd.DataFrame):
        df = use_cases.copy()
    else:
        df = pd.DataFrame(list(use_cases))

    active_weights = dict(_DEFAULT_TAM_WEIGHTS if weights is None else weights)
    missing_dims = [k for k in active_weights if k not in df.columns]
    if missing_dims:
        raise ValueError(f"Missing required TAM scoring columns: {missing_dims}")

    total_w = float(sum(max(0.0, float(v)) for v in active_weights.values()))
    if total_w <= 0.0:
        raise ValueError("TAM weights must contain at least one positive value.")

    norm_w = {k: max(0.0, float(v)) / total_w for k, v in active_weights.items()}

    weighted_score = np.zeros(len(df), dtype=np.float64)
    for col, w in norm_w.items():
        weighted_score += df[col].astype(float).to_numpy() * w

    # Scale 1..5 weighted score to 0..100 readiness index
    composite = np.round((weighted_score / 5.0) * 100.0, 2)
    df["composite_score"] = composite

    tiers = np.where(
        composite >= 82.0,
        "Wave 1 Quick Win",
        np.where(composite >= 72.0, "Wave 2 Strategic", "Wave 3 Foundation"),
    )
    df["priority_tier"] = tiers

    sort_cols = ["composite_score"]
    ascending = [False]
    if "perceived_usefulness" in df.columns:
        sort_cols.append("perceived_usefulness")
        ascending.append(False)
    if "use_case" in df.columns:
        sort_cols.append("use_case")
        ascending.append(True)

    df = df.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1, dtype=int)
    return df


def match_sensor_resolution(feature_scale_m: float, revisit_req_hours: float) -> pd.DataFrame:
    """Match required feature scale and revisit interval against open Earth-observation sensors.

    Applies the spatial Nyquist criterion (``spatial_res_m <= feature_scale_m / 2``)
    and temporal cadence check (``revisit_hours <= revisit_req_hours``).

    Parameters
    ----------
    feature_scale_m : float
        Smallest target hydro-infrastructure or hydrologic feature width (meters).
    revisit_req_hours : float
        Maximum acceptable revisit interval (hours).

    Returns
    -------
    pd.DataFrame
        Sensor comparison table containing ``spatially_suitable``,
        ``temporally_suitable``, ``recommended``, ``min_required_pixel_m``,
        and ``nyquist_limit_m``.
    """
    if feature_scale_m <= 0:
        raise ValueError("feature_scale_m must be strictly positive.")
    if revisit_req_hours <= 0:
        raise ValueError("revisit_req_hours must be strictly positive.")

    max_pixel_m = float(feature_scale_m) / 2.0
    rows = []
    for item in _OPEN_SENSOR_CATALOG:
        res_m = float(item["spatial_res_m"])
        rev_h = float(item["revisit_hours"])
        spat_ok = bool(res_m <= max_pixel_m)
        temp_ok = bool(rev_h <= float(revisit_req_hours))
        rows.append(
            {
                **item,
                "min_required_pixel_m": round(max_pixel_m, 3),
                "nyquist_limit_m": round(res_m * 2.0, 3),
                "spatially_suitable": spat_ok,
                "temporally_suitable": temp_ok,
                "recommended": bool(spat_ok and temp_ok),
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(
        ["recommended", "spatially_suitable", "temporally_suitable", "spatial_res_m"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    return df


def summarize_flood_exposure(
    stations_gdf: gpd.GeoDataFrame | None = None,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Classify RRWWA pump stations by flood exposure tier and summarize utility KPIs.

    Parameters
    ----------
    stations_gdf : gpd.GeoDataFrame, optional
        Pump station GeoDataFrame with ``in_fema_100yr``, ``backup_power``,
        ``flood_barrier``, ``hand_m``, ``customers_served``, and ``capacity_mgd``.
        Defaults to :func:`geowater.datasets.make_rrwwa_pump_stations`.

    Returns
    -------
    tuple[gpd.GeoDataFrame, dict[str, Any]]
        Station-level GeoDataFrame enriched with ``risk_tier`` (``"Critical Exposure"``,
        ``"Moderate"``, ``"Low"``) and summary KPI dictionary.
    """
    gdf = make_rrwwa_pump_stations() if stations_gdf is None else stations_gdf.copy()

    in_fema = gdf["in_fema_100yr"].astype(bool)
    has_backup = gdf["backup_power"].astype(bool)
    hand_m = gdf["hand_m"].astype(float)

    critical_mask = (in_fema & (~has_backup | (hand_m < 3.5))) | (hand_m < 2.0)
    moderate_mask = (~critical_mask) & (in_fema | (hand_m < 6.0))

    gdf["risk_tier"] = np.where(
        critical_mask,
        "Critical Exposure",
        np.where(moderate_mask, "Moderate", "Low"),
    )

    fema_df = gdf.loc[in_fema]
    crit_df = gdf.loc[critical_mask]
    total_mgd = float(gdf["capacity_mgd"].sum())
    mgd_exposed = float(fema_df["capacity_mgd"].sum())

    kpis: dict[str, Any] = {
        "total_stations": int(len(gdf)),
        "critical_exposure_count": int(critical_mask.sum()),
        "moderate_exposure_count": int(moderate_mask.sum()),
        "low_exposure_count": int((~(critical_mask | moderate_mask)).sum()),
        "fema_100yr_count": int(in_fema.sum()),
        "backup_power_gap": int((in_fema & ~has_backup).sum()),
        "total_no_backup_power": int((~has_backup).sum()),
        "flood_barrier_gap": int((in_fema & ~gdf["flood_barrier"].astype(bool)).sum()),
        "customers_exposed": int(fema_df["customers_served"].sum()),
        "customers_critical_exposure": int(crit_df["customers_served"].sum()),
        "total_mgd_exposed": round(mgd_exposed, 1),
        "total_mgd_capacity": round(total_mgd, 1),
        "pct_mgd_exposed": round(100.0 * mgd_exposed / total_mgd, 1) if total_mgd > 0 else 0.0,
    }
    return gdf, kpis


def create_utility_split_map(
    stations_gdf: gpd.GeoDataFrame | None = None,
    center: tuple[float, float] | None = None,
    zoom: int = 12,
) -> folium.Map:
    """Create a Streamlit-serializable Folium map with OSM/Imagery layers and station markers.

    Parameters
    ----------
    stations_gdf : gpd.GeoDataFrame, optional
        Pump stations GeoDataFrame. If omitted, RRWWA defaults are used and
        scored via :func:`summarize_flood_exposure`.
    center : tuple[float, float], optional
        Map center ``(lat, lon)``. Defaults to ``RRWWA_CENTER``.
    zoom : int, default=12
        Initial zoom level.

    Returns
    -------
    folium.Map
        Interactive map with OpenStreetMap, Esri WorldImagery, LayerControl,
        and risk-colored pump-station circle markers.
    """
    if stations_gdf is None or "risk_tier" not in stations_gdf.columns:
        gdf, _ = summarize_flood_exposure(stations_gdf)
    else:
        gdf = stations_gdf.copy()

    if gdf.crs is not None and str(gdf.crs).upper() != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    map_center = list(RRWWA_CENTER if center is None else center)
    m = folium.Map(location=map_center, zoom_start=int(zoom), tiles=None, control_scale=True)

    folium.TileLayer("OpenStreetMap", name="OpenStreetMap (Streets)", show=True).add_to(m)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Esri WorldImagery (Aerial)",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    color_map = {
        "Critical Exposure": "#d62728",
        "Moderate": "#ff7f0e",
        "Low": "#2ca02c",
    }

    station_layer = folium.FeatureGroup(name="RRWWA Pump Stations (Flood Exposure)", show=True)
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        tier = str(row.get("risk_tier", "Low"))
        color = color_map.get(tier, "#1f77b4")
        radius = float(np.clip(5.0 + float(row.get("capacity_mgd", 10.0)) * 0.22, 6.0, 15.0))
        popup_html = (
            f"<b>{row.get('name', row.get('station_id', 'Station'))}</b><br>"
            f"ID: {row.get('station_id', 'N/A')} | Tier: <b>{tier}</b><br>"
            f"Capacity: {row.get('capacity_mgd', 'N/A')} MGD | "
            f"Customers: {int(row.get('customers_served', 0)):,}<br>"
            f"HAND: {row.get('hand_m', 'N/A')} m | "
            f"FEMA 100-yr: {'Yes' if row.get('in_fema_100yr', False) else 'No'}<br>"
            f"Backup Power: {'Yes' if row.get('backup_power', False) else 'No'}"
        )
        folium.CircleMarker(
            location=[float(geom.y), float(geom.x)],
            radius=radius,
            color="#222222",
            weight=1.2,
            fill=True,
            fill_color=color,
            fill_opacity=0.88,
            tooltip=f"{row.get('station_id', '')}: {row.get('name', '')} ({tier})",
            popup=folium.Popup(popup_html, max_width=290),
        ).add_to(station_layer)
    station_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def create_leafmap_split(
    center: tuple[float, float] | None = None,
    zoom: int = 12,
):
    """Build a Leafmap split-panel map comparing OpenStreetMap and Esri WorldImagery.

    Intended for Jupyter notebooks; falls back gracefully to
    :func:`create_utility_split_map` if ``leafmap`` is unavailable.

    Parameters
    ----------
    center : tuple[float, float], optional
        Map center ``(lat, lon)``. Defaults to ``RRWWA_CENTER``.
    zoom : int, default=12
        Initial zoom level.

    Returns
    -------
    leafmap.foliumap.Map or folium.Map
        Interactive split-screen map object.
    """
    map_center = list(RRWWA_CENTER if center is None else center)
    if _leafmap_foliumap is not None:
        try:
            lm = _leafmap_foliumap.Map(center=map_center, zoom=int(zoom))
            lm.split_map(left_layer="OpenStreetMap", right_layer="Esri.WorldImagery")
            return lm
        except Exception:  # pragma: no cover - fallback when offline tile registry differs
            pass
    return create_utility_split_map(center=(map_center[0], map_center[1]), zoom=zoom)


__all__ = [
    "DEFAULT_TAM_USE_CASES",
    "compute_tam_readiness_scorecard",
    "match_sensor_resolution",
    "summarize_flood_exposure",
    "create_utility_split_map",
    "create_leafmap_split",
]
