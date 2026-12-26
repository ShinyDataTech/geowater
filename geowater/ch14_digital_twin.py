"""Chapter 14: WebGIS, Digital Twins & Agentic Operations.

Implements reproducible offline workflows aligned with Part V, Chapter 14:
- Recipe 14.1: Containerized FastAPI GeoJSON API & guardrailed read-only query router.
- Recipe 14.2: Live SCADA wet-well anomaly flagging & telemetry freshness SLA.
- Recipe 14.3: Interactive Digital Twin decision dashboard state builder.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel, Field

from geowater.datasets import (
    RRWWA_EPSG_GEO,
    RRWWA_EPSG_PROJ,
    make_rrwwa_census_tracts,
    make_rrwwa_pump_stations,
    make_scada_wetwell_stream,
)

DESTRUCTIVE_PATTERN = re.compile(
    r"\b(delete|drop|update|insert|truncate|alter|remove|grant|revoke|exec|execute)\b",
    flags=re.IGNORECASE,
)
SQL_INJECTION_PATTERN = re.compile(r"(--|;\s*(drop|delete|update|insert|alter)|/\*)", flags=re.IGNORECASE)

TEXTBOOK_CITATIONS: list[str] = [
    "Ch. 1: RRWWA Utility Asset Inventory & Readiness",
    "Ch. 5: HAND & FEMA 100-Year Flood Exposure Screening",
    "Ch. 13: Uncertainty Quantification & Equity Governance",
    "Ch. 14: Read-Only Guardrailed Digital Twin Operations",
]


class AgentQueryRequest(BaseModel):
    """Request schema for the guardrailed read-only Digital Twin query endpoint."""

    question: str = Field(..., min_length=1, max_length=500, description="Natural-language asset query.")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _gdf_to_geojson(gdf: gpd.GeoDataFrame) -> dict[str, Any]:
    """Serialize a GeoDataFrame safely to a GeoJSON FeatureCollection dictionary."""
    if len(gdf) == 0:
        return {"type": "FeatureCollection", "features": []}
    return json.loads(gdf.to_json())


def guardrailed_query_direct(
    question: str,
    stations_gdf: gpd.GeoDataFrame | None = None,
) -> dict[str, Any]:
    """Evaluate a read-only natural-language query against RRWWA pump stations.

    Enforces a strict policy firewall blocking destructive SQL/mutation keywords
    before extracting read-only filters, computing summary stats, and attaching
    textbook citations and CRS provenance metadata.

    Parameters
    ----------
    question : str
        Natural-language operator question.
    stations_gdf : geopandas.GeoDataFrame or None, optional
        Pump station inventory. Defaults to :func:`make_rrwwa_pump_stations`.

    Returns
    -------
    dict[str, Any]
        Structured response containing ``status``, ``allowed``, ``answer``,
        ``filters``, ``matched_count``, ``crs``, ``wire_crs``, ``citations``,
        ``geojson``, and ``timestamp_utc``.
    """
    q = str(question).strip()
    ts = _utc_now_iso()

    blocked_match = DESTRUCTIVE_PATTERN.search(q)
    inj_match = SQL_INJECTION_PATTERN.search(q)
    if blocked_match or inj_match:
        token = blocked_match.group(0) if blocked_match else inj_match.group(0)
        return {
            "status": "blocked",
            "allowed": False,
            "question": q,
            "reason": f"Blocked destructive or mutating keyword/pattern: '{token}'.",
            "answer": (
                "Policy firewall blocked this request. The RRWWA Digital Twin "
                "query agent operates strictly in read-only mode (SELECT/query only) "
                "and requires human-in-the-loop SCADA approval for any state change."
            ),
            "filters": {},
            "matched_count": 0,
            "crs": RRWWA_EPSG_PROJ,
            "wire_crs": RRWWA_EPSG_GEO,
            "citations": ["Ch. 14: Read-Only Guardrailed Digital Twin Operations"],
            "geojson": {"type": "FeatureCollection", "features": []},
            "timestamp_utc": ts,
        }

    gdf = make_rrwwa_pump_stations() if stations_gdf is None else stations_gdf.copy()
    ql = q.lower()
    filters: dict[str, Any] = {}

    if "critical" in ql:
        filters["criticality"] = "Critical"
        gdf = gdf[gdf["criticality"] == "Critical"]
    elif "moderate" in ql:
        filters["criticality"] = "Moderate"
        gdf = gdf[gdf["criticality"] == "Moderate"]
    elif re.search(r"\bhigh\b", ql) and "high yield" not in ql:
        filters["criticality"] = "High"
        gdf = gdf[gdf["criticality"] == "High"]

    if any(k in ql for k in ("flood", "fema", "100-year", "100yr", "inundat")):
        filters["in_fema_100yr"] = True
        gdf = gdf[gdf["in_fema_100yr"]]

    if any(k in ql for k in ("no backup", "without backup", "missing backup", "lack backup")):
        filters["backup_power"] = False
        gdf = gdf[~gdf["backup_power"]]
    elif "backup" in ql:
        filters["backup_power"] = True
        gdf = gdf[gdf["backup_power"]]

    if any(k in ql for k in ("no barrier", "without barrier", "unprotected")):
        filters["flood_barrier"] = False
        gdf = gdf[~gdf["flood_barrier"]]

    if any(k in ql for k in ("old", "aging", "legacy")):
        filters["install_year_lt"] = 1985
        gdf = gdf[gdf["install_year"] < 1985]

    matched = int(len(gdf))
    if matched == 0:
        answer = (
            f"No RRWWA pump stations matched the read-only filters {filters}. "
            f"All area/distance analyses use projected CRS {RRWWA_EPSG_PROJ}."
        )
    else:
        total_cap = float(gdf["capacity_mgd"].sum())
        total_cust = int(gdf["customers_served"].sum())
        names = ", ".join(gdf["name"].head(5).tolist())
        extra = f" (+{matched - 5} more)" if matched > 5 else ""
        answer = (
            f"Matched {matched} RRWWA station(s) totaling {total_cap:.1f} MGD capacity "
            f"serving {total_cust:,} customers: {names}{extra}. "
            f"Metric spatial analytics use {RRWWA_EPSG_PROJ}; GeoJSON output is {RRWWA_EPSG_GEO}."
        )

    return {
        "status": "ok",
        "allowed": True,
        "question": q,
        "reason": None,
        "answer": answer,
        "filters": filters,
        "matched_count": matched,
        "total_capacity_mgd": round(float(gdf["capacity_mgd"].sum()), 1) if matched else 0.0,
        "total_customers_served": int(gdf["customers_served"].sum()) if matched else 0,
        "crs": RRWWA_EPSG_PROJ,
        "wire_crs": RRWWA_EPSG_GEO,
        "citations": list(TEXTBOOK_CITATIONS),
        "geojson": _gdf_to_geojson(gdf),
        "timestamp_utc": ts,
    }


def create_digital_twin_api(audit_log_path: str | Path | None = None) -> FastAPI:
    """Create a configured FastAPI Digital Twin service for RRWWA assets.

    Exposes ``GET /health``, ``GET /assets`` (GeoJSON FeatureCollection with
    optional filters), and ``POST /agent/query`` (guardrailed read-only query
    router with optional JSONL audit logging).

    Parameters
    ----------
    audit_log_path : str, pathlib.Path, or None, optional
        If supplied, every ``POST /agent/query`` decision is appended as a JSONL
        line to this path.

    Returns
    -------
    fastapi.FastAPI
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="RRWWA Digital Twin API",
        version="1.0.0",
        description="Read-only GeoJSON and guardrailed agentic query API for RRWWA assets.",
    )
    stations = make_rrwwa_pump_stations()
    log_path = Path(audit_log_path) if audit_log_path is not None else None

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "rrwwa-digital-twin",
            "station_count": int(len(stations)),
            "crs_analysis": RRWWA_EPSG_PROJ,
            "crs_wire": RRWWA_EPSG_GEO,
            "timestamp_utc": _utc_now_iso(),
        }

    @app.get("/assets")
    def get_assets(
        criticality: str | None = Query(default=None, description="Critical, High, or Moderate."),
        in_fema_100yr: bool | None = Query(default=None, description="Filter by FEMA 100-yr floodplain flag."),
    ) -> dict[str, Any]:
        gdf = stations.copy()
        if criticality is not None:
            gdf = gdf[gdf["criticality"].str.lower() == criticality.strip().lower()]
        if in_fema_100yr is not None:
            gdf = gdf[gdf["in_fema_100yr"] == bool(in_fema_100yr)]
        fc = _gdf_to_geojson(gdf)
        fc["crs_analysis"] = RRWWA_EPSG_PROJ
        fc["count"] = int(len(gdf))
        return fc

    @app.post("/agent/query")
    def agent_query(payload: AgentQueryRequest) -> dict[str, Any]:
        result = guardrailed_query_direct(payload.question, stations_gdf=stations)
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            audit_entry = {
                "timestamp_utc": result["timestamp_utc"],
                "question": result["question"],
                "status": result["status"],
                "allowed": result["allowed"],
                "reason": result["reason"],
                "filters": result["filters"],
                "matched_count": result["matched_count"],
                "crs": result["crs"],
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(audit_entry) + "\n")
        return result

    return app


def detect_scada_wetwell_anomalies(
    df: pd.DataFrame | None = None,
    z_thresh: float = 2.8,
    sla_sec: float = 180.0,
    level_alarm_m: float = 4.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect wet-well mass-balance anomalies and telemetry freshness SLA breaches.

    Parameters
    ----------
    df : pandas.DataFrame or None, optional
        15-minute SCADA telemetry stream. Defaults to
        :func:`make_scada_wetwell_stream`.
    z_thresh : float, default 2.8
        Absolute rolling z-score threshold flagging a mass-balance anomaly.
    sla_sec : float, default 180.0
        Maximum acceptable telemetry age in seconds before flagging stale data.
    level_alarm_m : float, default 4.0
        Wet-well high-level alarm threshold (m).

    Returns
    -------
    tuple[pandas.DataFrame, dict[str, Any]]
        Annotated SCADA DataFrame and summary KPI dictionary.
    """
    stream = make_scada_wetwell_stream().copy() if df is None else df.copy()
    stream["mass_balance_residual_lps"] = np.round(stream["inflow_lps"] - stream["outflow_lps"], 2)
    stream["level_delta_m"] = np.round(stream["wetwell_level_m"].diff().fillna(0.0), 4)

    # Robust median/MAD rolling baseline prevents sustained pump failure from inflating std
    win = 24
    res = stream["mass_balance_residual_lps"]
    baseline_med = float(res.iloc[: min(win * 2, len(res))].median())
    baseline_mad = float(1.4826 * np.median(np.abs(res.iloc[: min(win * 2, len(res))] - baseline_med)))
    scale_floor = max(baseline_mad, 4.0)

    shifted = res.shift(1)
    roll_med = shifted.rolling(window=win, min_periods=6).median().fillna(baseline_med)
    # Blend robust baseline MAD with modest window MAD so an active fault does not mask itself
    roll_mad = (
        shifted.rolling(window=win, min_periods=6)
        .apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))), raw=True)
        .fillna(scale_floor)
        .clip(lower=scale_floor, upper=2.5 * scale_floor)
    )
    z_score = (res - roll_med) / roll_mad

    stream["residual_zscore"] = np.round(z_score, 3)
    stream["anomaly_flag"] = stream["residual_zscore"].abs() >= float(z_thresh)
    stream["high_level_alarm"] = stream["wetwell_level_m"] >= float(level_alarm_m)
    stream["stale_telemetry_flag"] = stream["telemetry_age_sec"] > float(sla_sec)
    stream["any_alert"] = (
        stream["anomaly_flag"] | stream["high_level_alarm"] | stream["stale_telemetry_flag"]
    )

    anomaly_steps = int(stream["anomaly_flag"].sum())
    high_level_steps = int(stream["high_level_alarm"].sum())
    stale_steps = int(stream["stale_telemetry_flag"].sum())
    n_steps = int(len(stream))

    kpis: dict[str, Any] = {
        "station_id": str(stream["station_id"].iloc[0]) if "station_id" in stream.columns and n_steps else "PS-05",
        "n_steps": n_steps,
        "anomaly_steps": anomaly_steps,
        "high_level_alarm_steps": high_level_steps,
        "stale_telemetry_steps": stale_steps,
        "peak_level_m": round(float(stream["wetwell_level_m"].max()), 3),
        "max_residual_lps": round(float(stream["mass_balance_residual_lps"].max()), 2),
        "max_abs_zscore": round(float(stream["residual_zscore"].abs().max()), 2),
        "max_telemetry_age_sec": round(float(stream["telemetry_age_sec"].max()), 1),
        "sla_compliance_pct": round(100.0 * (n_steps - stale_steps) / max(n_steps, 1), 1),
        "human_confirmation_required": bool(anomaly_steps > 0 or high_level_steps > 0),
        "thresholds": {
            "z_thresh": float(z_thresh),
            "sla_sec": float(sla_sec),
            "level_alarm_m": float(level_alarm_m),
        },
    }
    return stream, kpis


def build_twin_dashboard_state(
    risk_filter: str = "All",
    flood_only: bool = False,
) -> dict[str, Any]:
    """Assemble a unified RRWWA Digital Twin state payload for dashboards and APIs.

    Lazily integrates outputs from ``geowater.ch01_utilities`` and
    ``geowater.ch05_flood`` when available, falling back cleanly to shared
    dataset generators so this module always runs reliably standalone.

    Parameters
    ----------
    risk_filter : str, default "All"
        Criticality filter: ``"All"``, ``"Critical"``, ``"High"``, or ``"Moderate"``.
    flood_only : bool, default False
        When ``True``, retain only stations within the FEMA 100-year floodplain.

    Returns
    -------
    dict[str, Any]
        Unified state payload containing filtered stations, SCADA stream/KPIs,
        freshness badges, summary metrics, and exportable CSV/GeoJSON payloads.
    """
    modules_loaded: dict[str, bool] = {"ch01_utilities": False, "ch05_flood": False}

    # Base pump-station and tract datasets
    stations_gdf = make_rrwwa_pump_stations()
    tracts_gdf = make_rrwwa_census_tracts()

    utility_summary: dict[str, Any] | None = None
    try:
        from geowater import ch01_utilities  # type: ignore[import-not-found]

        modules_loaded["ch01_utilities"] = True
        if hasattr(ch01_utilities, "summarize_watershed_exposure"):
            utility_summary = ch01_utilities.summarize_watershed_exposure()
    except Exception:
        utility_summary = None

    flood_overlay_summary: dict[str, Any] | None = None
    try:
        from geowater import ch05_flood  # type: ignore[import-not-found]

        modules_loaded["ch05_flood"] = True
        if hasattr(ch05_flood, "assess_lift_station_flood_exposure"):
            flood_res = ch05_flood.assess_lift_station_flood_exposure()
            if isinstance(flood_res, dict) and "summary" in flood_res:
                flood_overlay_summary = flood_res["summary"]
    except Exception:
        flood_overlay_summary = None

    # Apply interactive filters
    filtered = stations_gdf.copy()
    rf = str(risk_filter).strip()
    if rf and rf.lower() != "all":
        filtered = filtered[filtered["criticality"].str.lower() == rf.lower()]
    if flood_only:
        filtered = filtered[filtered["in_fema_100yr"]]

    scada_df, scada_kpis = detect_scada_wetwell_anomalies()

    # Exportable tabular CSV (without shapely geometry) & GeoJSON
    csv_cols = [c for c in filtered.columns if c != "geometry"]
    export_csv = filtered[csv_cols].to_csv(index=False)
    export_geojson = _gdf_to_geojson(filtered)

    freshness_badges = [
        {
            "layer": "SCADA Wet-Well Telemetry (PS-05)",
            "status": "Degraded" if scada_kpis["stale_telemetry_steps"] > 0 else "Healthy",
            "detail": f"{scada_kpis['sla_compliance_pct']:.1f}% within 180s SLA",
        },
        {
            "layer": "Pump Station Asset Registry",
            "status": "Healthy",
            "detail": f"{len(stations_gdf)} assets | {RRWWA_EPSG_PROJ}",
        },
        {
            "layer": "FEMA 100-Yr & HAND Exposure Layer",
            "status": "Healthy",
            "detail": f"{int(stations_gdf['in_fema_100yr'].sum())} stations exposed",
        },
        {
            "layer": "Agentic Query Policy Firewall",
            "status": "Active (Read-Only)",
            "detail": "Destructive SQL verbs blocked",
        },
    ]

    summary_kpis = {
        "total_stations": int(len(stations_gdf)),
        "filtered_stations": int(len(filtered)),
        "filtered_capacity_mgd": round(float(filtered["capacity_mgd"].sum()), 1) if len(filtered) else 0.0,
        "filtered_customers_served": int(filtered["customers_served"].sum()) if len(filtered) else 0,
        "fema_exposed_count": int(filtered["in_fema_100yr"].sum()) if len(filtered) else 0,
        "ej_tracts_count": int(tracts_gdf["ej_priority"].sum()),
        "scada_anomaly_steps": scada_kpis["anomaly_steps"],
        "scada_peak_level_m": scada_kpis["peak_level_m"],
        "human_confirmation_required": scada_kpis["human_confirmation_required"],
    }

    return {
        "risk_filter": rf,
        "flood_only": bool(flood_only),
        "stations_gdf": filtered.reset_index(drop=True),
        "tracts_gdf": tracts_gdf,
        "scada_df": scada_df,
        "scada_kpis": scada_kpis,
        "summary_kpis": summary_kpis,
        "freshness_badges": freshness_badges,
        "utility_summary": utility_summary,
        "flood_overlay_summary": flood_overlay_summary,
        "modules_loaded": modules_loaded,
        "export_csv": export_csv,
        "export_geojson": export_geojson,
        "export_records": filtered[csv_cols].to_dict(orient="records"),
        "crs_analysis": RRWWA_EPSG_PROJ,
        "crs_wire": RRWWA_EPSG_GEO,
        "generated_at_utc": _utc_now_iso(),
    }


__all__ = [
    "AgentQueryRequest",
    "guardrailed_query_direct",
    "create_digital_twin_api",
    "detect_scada_wetwell_anomalies",
    "build_twin_dashboard_state",
]
