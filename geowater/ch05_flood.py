"""Chapter 5: Multi-Sensor Flood Mapping & Change Detection.

Implements Sentinel-1 C-band SAR flood-extent detection with pure-NumPy Otsu
thresholding and progressive look-alike masking (permanent water, slope shadow,
HAND elevation), cloud-aware optical-SAR provenance fusion, and HAND/TWI-based
lift-station flood exposure scoring.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage

from geowater.datasets import make_rrwwa_pump_stations, make_synthetic_dem


def _otsu_threshold(values: np.ndarray, n_bins: int = 256) -> float:
    """Compute exact global Otsu threshold using pure NumPy (no scikit-image needed)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0 or float(v.max() - v.min()) < 1e-12:
        return float(v[0]) if v.size else 0.0

    counts, bin_edges = np.histogram(v, bins=n_bins)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    probs = counts.astype(np.float64) / float(counts.sum())

    weight1 = np.cumsum(probs)
    weight2 = 1.0 - weight1
    mean1 = np.cumsum(probs * bin_centers)
    total_mean = mean1[-1]

    valid = (weight1 > 0.0) & (weight2 > 0.0)
    mu1 = np.zeros_like(mean1)
    mu2 = np.zeros_like(mean1)
    mu1[valid] = mean1[valid] / weight1[valid]
    mu2[valid] = (total_mean - mean1[valid]) / weight2[valid]

    between_var = np.zeros_like(mean1)
    between_var[valid] = weight1[valid] * weight2[valid] * (mu1[valid] - mu2[valid]) ** 2
    idx = int(np.argmax(between_var))
    return float(bin_centers[idx])


def _compute_slope_deg(dem: np.ndarray, cell_size_m: float) -> np.ndarray:
    """Compute terrain slope magnitude in degrees via central finite differences."""
    gy, gx = np.gradient(dem, float(cell_size_m))
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def detect_sar_flood_extent(
    seed: int = 42,
    delta_db_thresh: float = -3.0,
    slope_max_deg: float = 5.0,
    hand_max_m: float = 12.0,
    speckle_kernel: int = 3,
) -> dict[str, Any]:
    """Detect flood extent from synthetic pre-/post-event Sentinel-1 VV SAR imagery.

    Applies median-filter despeckling, Otsu bimodal thresholding, change
    detection (``delta_db < delta_db_thresh``), and progressive look-alike
    removal (permanent water, steep radar-shadow slopes, and high-HAND urban
    smooth surfaces).

    Parameters
    ----------
    seed : int, default=42
        Random seed for reproducible SAR scene generation.
    delta_db_thresh : float, default=-3.0
        Backscatter drop threshold (dB) between post- and pre-event scenes.
    slope_max_deg : float, default=5.0
        Maximum terrain slope (degrees) allowed for floodwater candidates.
    hand_max_m : float, default=12.0
        Maximum Height Above Nearest Drainage (meters) allowed for flooding.
    speckle_kernel : int, default=3
        Median-filter window size (coerced to an odd integer >= 1).

    Returns
    -------
    dict[str, Any]
        Dictionary containing raw/despeckled backscatter grids, ``delta_db``,
        terrain masks, progressive flood masks, histogram arrays, and ``kpis``.
    """
    rng = np.random.default_rng(seed)
    ny, nx = 100, 120
    cell_size_m = 30.0
    dem, _ = make_synthetic_dem(nx=nx, ny=ny, cell_size_m=cell_size_m, seed=seed)

    xs = np.linspace(0.0, 1.0, nx)
    ys = np.linspace(0.0, 1.0, ny)
    X, Y = np.meshgrid(xs, ys)

    # Channel centerline matches synthetic DEM valley geometry
    channel_center = 0.50 + 0.08 * np.sin(2.5 * np.pi * Y)
    dist_chan = np.abs(X - channel_center)

    # Permanent water channel (JRC proxy)
    permanent_water = dist_chan < 0.032

    # Height Above Nearest Drainage (HAND) proxy rising smoothly from river channel
    hand_m = np.clip((dist_chan - 0.03) * 52.0 + 1.8 * Y + rng.normal(0.0, 0.25, (ny, nx)), 0.0, 35.0)
    hand_m[permanent_water] = 0.0

    # Inject a steep ridge slope on the west flank to trigger radar-shadow look-alikes
    ridge = 58.0 * np.exp(-(((X - 0.14) / 0.048) ** 2 + ((Y - 0.66) / 0.18) ** 2))
    dem_scene = dem + ridge
    slope_deg = _compute_slope_deg(dem_scene, cell_size_m)

    # True floodwater inundates floodplain lobes adjacent to channel (excluding permanent water)
    flood_true = (
        (~permanent_water)
        & (hand_m <= 7.8)
        & (Y >= 0.10)
        & (Y <= 0.88)
        & (dist_chan < (0.14 + 0.04 * np.sin(4.0 * np.pi * Y)))
    )

    # Look-alike false-positive zones:
    # (1) high-HAND smooth wet asphalt / parking apron on east side
    urban_lookalike = (X >= 0.78) & (X <= 0.90) & (Y >= 0.44) & (Y <= 0.60)
    # (2) steep radar-shadow hillslope on west flank
    shadow_lookalike = slope_deg > max(slope_max_deg + 1.0, 6.0)

    # Pre-event VV backscatter (dB): open water ~ -19 dB, dry land ~ -9.5 dB
    pre_mean = np.full((ny, nx), -9.5, dtype=np.float64)
    pre_mean[permanent_water] = -19.2
    pre_mean[urban_lookalike] = -11.5
    pre_mean[shadow_lookalike] = -15.5
    pre_db_raw = pre_mean + rng.normal(0.0, 1.35, (ny, nx))

    # Post-event VV backscatter (dB): flooded & look-alikes darken significantly
    post_mean = pre_mean.copy()
    post_mean[flood_true] = -18.8
    post_mean[urban_lookalike] = -17.6
    post_mean[shadow_lookalike] = -20.2
    post_db_raw = post_mean + rng.normal(0.0, 1.35, (ny, nx))

    k = int(max(1, speckle_kernel))
    if k % 2 == 0:
        k += 1
    if k > 1:
        pre_db_filt = ndimage.median_filter(pre_db_raw, size=k)
        post_db_filt = ndimage.median_filter(post_db_raw, size=k)
    else:
        pre_db_filt = pre_db_raw.copy()
        post_db_filt = post_db_raw.copy()

    delta_db = post_db_filt - pre_db_filt
    otsu_post_db = _otsu_threshold(post_db_filt)
    otsu_delta_db = _otsu_threshold(delta_db)

    raw_flood_mask = (delta_db < float(delta_db_thresh)) | (post_db_filt < otsu_post_db)
    mask_no_perm = raw_flood_mask & (~permanent_water)
    mask_no_steep = mask_no_perm & (slope_deg <= float(slope_max_deg))
    filtered_flood_mask = mask_no_steep & (hand_m <= float(hand_max_m))
    look_alikes_removed = raw_flood_mask & (~filtered_flood_mask)

    px_km2 = (cell_size_m ** 2) / 1e6
    raw_px = int(raw_flood_mask.sum())
    filt_px = int(filtered_flood_mask.sum())
    perm_rm_px = int((raw_flood_mask & permanent_water).sum())
    slope_rm_px = int((mask_no_perm & ~mask_no_steep).sum())
    hand_rm_px = int((mask_no_steep & ~filtered_flood_mask).sum())

    post_hist, post_edges = np.histogram(post_db_filt, bins=40, range=(-26.0, -3.0))
    delta_hist, delta_edges = np.histogram(delta_db, bins=40, range=(-14.0, 6.0))

    # Accuracy vs. synthetic flood ground truth (outside permanent water)
    eval_valid = ~permanent_water
    tp = int((filtered_flood_mask & flood_true & eval_valid).sum())
    fp = int((filtered_flood_mask & ~flood_true & eval_valid).sum())
    fn = int((~filtered_flood_mask & flood_true & eval_valid).sum())
    iou_vs_truth = tp / max(tp + fp + fn, 1)

    kpis: dict[str, Any] = {
        "raw_km2": round(raw_px * px_km2, 3),
        "filtered_km2": round(filt_px * px_km2, 3),
        "perm_water_removed_km2": round(perm_rm_px * px_km2, 3),
        "slope_removed_km2": round(slope_rm_px * px_km2, 3),
        "hand_removed_km2": round(hand_rm_px * px_km2, 3),
        "false_positives_removed_pct": round(100.0 * (raw_px - filt_px) / max(raw_px, 1), 1),
        "otsu_thresh_db": round(otsu_post_db, 2),
        "delta_db_otsu_db": round(otsu_delta_db, 2),
        "delta_db_thresh_used": float(delta_db_thresh),
        "slope_max_deg": float(slope_max_deg),
        "hand_max_m": float(hand_max_m),
        "speckle_kernel": k,
        "cell_size_m": cell_size_m,
        "iou_vs_truth": round(float(iou_vs_truth), 3),
    }

    return {
        "pre_db_raw": pre_db_raw,
        "post_db_raw": post_db_raw,
        "pre_db_filt": pre_db_filt,
        "post_db_filt": post_db_filt,
        "delta_db": delta_db,
        "slope_deg": slope_deg,
        "hand_m": hand_m,
        "permanent_water": permanent_water,
        "flood_truth": flood_true,
        "raw_flood_mask": raw_flood_mask,
        "mask_no_perm_water": mask_no_perm,
        "mask_no_steep": mask_no_steep,
        "filtered_flood_mask": filtered_flood_mask,
        "look_alikes_removed": look_alikes_removed,
        "histograms": {
            "post_db_counts": post_hist,
            "post_db_edges": post_edges,
            "delta_db_counts": delta_hist,
            "delta_db_edges": delta_edges,
        },
        "kpis": kpis,
    }


def fuse_optical_sar_flood(
    sar_mask: np.ndarray,
    mndwi: np.ndarray | None = None,
    cloud_mask: np.ndarray | None = None,
    mndwi_thresh: float = 0.05,
) -> dict[str, Any]:
    """Fuse optical Sentinel-2 MNDWI with a cloud-penetrating SAR flood mask.

    Explicitly tracks per-pixel provenance:
    - ``0``: Dry
    - ``1``: SAR_only (under cloud or unconfirmed optically)
    - ``2``: Optical_only (clear-sky optical water not flagged by SAR)
    - ``3``: Both_confirmed (clear-sky optical & SAR agreement)

    Parameters
    ----------
    sar_mask : np.ndarray
        2D boolean or binary SAR flood extent grid.
    mndwi : np.ndarray, optional
        2D Sentinel-2 MNDWI raster. Synthesized deterministically if omitted.
    cloud_mask : np.ndarray, optional
        2D boolean cloud mask (``True`` = occluded). Synthesized if omitted.
    mndwi_thresh : float, default=0.05
        MNDWI water classification threshold.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``provenance``, ``provenance_labels``,
        ``fused_flood_mask``, ``mndwi``, ``cloud_mask``, ``optical_water``,
        and clear-pixel agreement ``metrics``.
    """
    sar_bool = np.asarray(sar_mask, dtype=bool)
    if sar_bool.ndim != 2:
        raise ValueError(f"Expected 2D sar_mask, got shape {sar_bool.shape}.")
    ny, nx = sar_bool.shape

    rng = np.random.default_rng(105)
    if cloud_mask is None:
        ys = np.linspace(0.0, 1.0, ny)
        xs = np.linspace(0.0, 1.0, nx)
        X, Y = np.meshgrid(xs, ys)
        cloud_field = (
            np.exp(-(((X - 0.56) / 0.25) ** 2 + ((Y - 0.62) / 0.22) ** 2))
            + 0.7 * np.exp(-(((X - 0.34) / 0.16) ** 2 + ((Y - 0.34) / 0.15) ** 2))
            + rng.normal(0.0, 0.08, (ny, nx))
        )
        cloud_bool = cloud_field > 0.62
    else:
        cloud_bool = np.asarray(cloud_mask, dtype=bool)
        if cloud_bool.shape != (ny, nx):
            raise ValueError(f"cloud_mask shape {cloud_bool.shape} must match sar_mask {(ny, nx)}.")

    if mndwi is None:
        mndwi_arr = np.where(sar_bool, 0.34, -0.26) + rng.normal(0.0, 0.12, (ny, nx))
        # Slight edge optical-only water signal to reflect shallow emergent wetlands
        edge_halo = ndimage.binary_dilation(sar_bool, iterations=1) & (~sar_bool)
        mndwi_arr[edge_halo] += 0.22
        mndwi_arr = np.clip(mndwi_arr, -1.0, 1.0)
    else:
        mndwi_arr = np.asarray(mndwi, dtype=np.float64)
        if mndwi_arr.shape != (ny, nx):
            raise ValueError(f"mndwi shape {mndwi_arr.shape} must match sar_mask {(ny, nx)}.")

    clear = ~cloud_bool
    opt_water = clear & (mndwi_arr >= float(mndwi_thresh))

    provenance = np.zeros((ny, nx), dtype=np.uint8)
    provenance[sar_bool & ~opt_water] = 1
    provenance[~sar_bool & opt_water] = 2
    provenance[sar_bool & opt_water] = 3
    fused_mask = provenance > 0

    # Agreement metrics strictly on cloud-free pixels
    s_clr = sar_bool[clear]
    o_clr = opt_water[clear]
    n_clr = int(clear.sum())
    if n_clr > 0:
        tp = int((s_clr & o_clr).sum())
        fp = int((s_clr & ~o_clr).sum())
        fn = int((~s_clr & o_clr).sum())
        tn = int((~s_clr & ~o_clr).sum())
        iou = tp / max(tp + fp + fn, 1)
        f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
        po = (tp + tn) / n_clr
        p_yes = ((tp + fp) / n_clr) * ((tp + fn) / n_clr)
        p_no = ((fn + tn) / n_clr) * ((fp + tn) / n_clr)
        pe = p_yes + p_no
        kappa = (po - pe) / max(1.0 - pe, 1e-12)
    else:
        iou = f1 = po = kappa = 0.0

    sar_total = int(sar_bool.sum())
    sar_under_cloud = int((sar_bool & cloud_bool).sum())
    cloud_gap_recovered_pct = 100.0 * sar_under_cloud / max(sar_total, 1)

    metrics: dict[str, Any] = {
        "mndwi_thresh": float(mndwi_thresh),
        "iou": round(float(iou), 3),
        "f1_dice": round(float(f1), 3),
        "cohen_kappa": round(float(kappa), 3),
        "overall_accuracy": round(float(po), 3),
        "clear_pixel_fraction": round(float(clear.mean()), 4),
        "cloud_fraction": round(float(cloud_bool.mean()), 4),
        "cloud_gap_coverage_recovered_pct": round(float(cloud_gap_recovered_pct), 1),
        "count_dry": int((provenance == 0).sum()),
        "count_sar_only": int((provenance == 1).sum()),
        "count_optical_only": int((provenance == 2).sum()),
        "count_both_confirmed": int((provenance == 3).sum()),
        "total_fused_flood_pixels": int(fused_mask.sum()),
    }

    return {
        "provenance": provenance,
        "provenance_labels": {
            0: "Dry",
            1: "SAR_only",
            2: "Optical_only",
            3: "Both_confirmed",
        },
        "fused_flood_mask": fused_mask,
        "mndwi": mndwi_arr,
        "cloud_mask": cloud_bool,
        "optical_water": opt_water,
        "metrics": metrics,
    }


def score_lift_station_exposure(
    stations_gdf: gpd.GeoDataFrame | None = None,
    flood_depth_grid: np.ndarray | None = None,
    hand_cutoff_m: float = 4.5,
) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    """Score pump and lift stations by HAND, TWI proxy, and sampled flood depth.

    Parameters
    ----------
    stations_gdf : gpd.GeoDataFrame, optional
        Station GeoDataFrame. Defaults to :func:`geowater.datasets.make_rrwwa_pump_stations`.
    flood_depth_grid : np.ndarray, optional
        2D flood depth raster (meters) mapped over the RRWWA bounding box.
        Synthesized consistently if omitted.
    hand_cutoff_m : float, default=4.5
        HAND threshold (meters) separating near-channel watch stations from safe zones.

    Returns
    -------
    tuple[gpd.GeoDataFrame, dict[str, Any]]
        Station GeoDataFrame enriched with ``flood_depth_m``, ``twi_proxy``,
        ``exposure_tier`` (``"Inundated / Critical"``, ``"Watch / Near-Channel"``,
        ``"Safe"``), ``access_road_risk``, ``exposure_score``, and
        ``exposure_rank``, plus summary KPI dictionary.
    """
    gdf = make_rrwwa_pump_stations() if stations_gdf is None else stations_gdf.copy()
    if gdf.crs is not None and str(gdf.crs).upper() != "EPSG:4326":
        geom_wgs = gdf.to_crs("EPSG:4326").geometry
    else:
        geom_wgs = gdf.geometry

    if flood_depth_grid is None:
        ny, nx = 100, 120
        xs = np.linspace(0.0, 1.0, nx)
        ys = np.linspace(0.0, 1.0, ny)
        X, Y = np.meshgrid(xs, ys)
        chan = 0.50 + 0.08 * np.sin(2.5 * np.pi * Y)
        depth_grid = np.clip(1.65 - 14.0 * np.abs(X - chan), 0.0, 1.8)
    else:
        depth_grid = np.asarray(flood_depth_grid, dtype=np.float64)
        ny, nx = depth_grid.shape

    lons = geom_wgs.x.to_numpy()
    lats = geom_wgs.y.to_numpy()
    lon_min, lon_max = -90.29, -90.11
    lat_min, lat_max = 38.56, 38.68

    cols = np.clip(((lons - lon_min) / (lon_max - lon_min) * (nx - 1)).astype(int), 0, nx - 1)
    rows = np.clip(((lats - lat_min) / (lat_max - lat_min) * (ny - 1)).astype(int), 0, ny - 1)
    sampled_depth = np.round(depth_grid[rows, cols], 2)

    hand_vals = gdf["hand_m"].astype(float).to_numpy()
    # TWI proxy = ln(upslope_contributing_factor / max(tan(slope_proxy), 0.015))
    # Lower HAND corresponds to larger upslope area and flatter valley-bottom slope
    upslope_proxy = np.clip(1800.0 * np.exp(-hand_vals / 7.5), 40.0, 2200.0)
    slope_tan_proxy = np.clip(0.018 + 0.008 * hand_vals, 0.015, 0.25)
    twi_proxy = np.round(np.log(upslope_proxy / slope_tan_proxy), 2)

    cutoff = float(hand_cutoff_m)
    inundated = (sampled_depth >= 0.30) | (hand_vals <= cutoff * 0.55)
    watch = (~inundated) & ((sampled_depth >= 0.05) | (hand_vals <= cutoff))

    exposure_tier = np.where(
        inundated,
        "Inundated / Critical",
        np.where(watch, "Watch / Near-Channel", "Safe"),
    )
    access_road_risk = (sampled_depth >= 0.15) | (twi_proxy >= 10.5) | (hand_vals <= cutoff * 0.85)

    # Composite exposure score 0..100 combining HAND proximity, flood depth, TWI, backup gap
    hand_risk = np.clip(1.0 - hand_vals / max(cutoff * 2.4, 1.0), 0.0, 1.0)
    depth_risk = np.clip(sampled_depth / 1.2, 0.0, 1.0)
    twi_risk = np.clip((twi_proxy - 6.0) / 6.0, 0.0, 1.0)
    backup_penalty = (~gdf["backup_power"].astype(bool)).astype(float)
    exposure_score = np.round(
        100.0 * (0.40 * hand_risk + 0.30 * depth_risk + 0.20 * twi_risk + 0.10 * backup_penalty),
        1,
    )

    gdf["flood_depth_m"] = sampled_depth
    gdf["twi_proxy"] = twi_proxy
    gdf["exposure_tier"] = exposure_tier
    gdf["access_road_risk"] = access_road_risk.astype(bool)
    gdf["exposure_score"] = exposure_score

    gdf = gdf.sort_values("exposure_score", ascending=False).reset_index(drop=True)
    gdf["exposure_rank"] = np.arange(1, len(gdf) + 1, dtype=int)

    at_risk_mask = gdf["exposure_tier"].isin(["Inundated / Critical", "Watch / Near-Channel"])
    at_risk_df = gdf.loc[at_risk_mask]

    kpis: dict[str, Any] = {
        "total_stations": int(len(gdf)),
        "inundated_critical_count": int((gdf["exposure_tier"] == "Inundated / Critical").sum()),
        "watch_near_channel_count": int((gdf["exposure_tier"] == "Watch / Near-Channel").sum()),
        "safe_count": int((gdf["exposure_tier"] == "Safe").sum()),
        "stations_at_risk": int(at_risk_mask.sum()),
        "customers_affected": int(at_risk_df["customers_served"].sum()),
        "mgd_at_risk": round(float(at_risk_df["capacity_mgd"].sum()), 1),
        "access_road_risk_count": int(gdf["access_road_risk"].sum()),
        "hand_cutoff_m": cutoff,
        "mean_twi_proxy": round(float(gdf["twi_proxy"].mean()), 2),
    }
    return gdf, kpis


__all__ = [
    "detect_sar_flood_extent",
    "fuse_optical_sar_flood",
    "score_lift_station_exposure",
]
