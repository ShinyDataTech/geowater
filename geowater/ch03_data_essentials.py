"""Chapter 3: Geospatial Data Essentials for Hydro-Infrastructure.

Covers CRS distortion auditing (geodesic vs. planar length & area), DuckDB SQL
aggregation of pipe-to-census-tract exposure, 3D storm rainfall cube analytics,
and overlapping image/mask chip tiling for GeoAI segmentation workflows.
"""

from __future__ import annotations

import math
from typing import Any

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod, Transformer

from geowater.datasets import (
    make_rrwwa_census_tracts,
    make_rrwwa_pipe_network,
    make_synthetic_storm_cube,
)


def _polygon_area_shoelace(xs: list[float], ys: list[float]) -> float:
    """Compute planar polygon area via the shoelace formula."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def audit_crs_distortion(
    latitudes: list[float] | np.ndarray | None = None,
    pipe_length_m: float = 1000.0,
) -> pd.DataFrame:
    """Quantify geodesic vs. planar length and area distortion across latitudes.

    Compares naive ``EPSG:4326`` degree scaling (111,320 m/deg), ``EPSG:3857``
    (Web Mercator), and ``EPSG:5070`` (NAD83 / Conus Albers Equal Area) against
    exact WGS84 ellipsoidal measurements via :class:`pyproj.Geod`.

    Parameters
    ----------
    latitudes : sequence of float, optional
        Test latitudes in degrees. Defaults to
        ``[0.0, 15.0, 30.0, 38.63, 45.0, 60.0, 70.0]``.
    pipe_length_m : float, default=1000.0
        Nominal east-west and north-south pipe test span (and square side length)
        in meters.

    Returns
    -------
    pd.DataFrame
        Distortion comparison table with true vs. planar length/area and percent
        errors for each ``(latitude_deg, crs)`` combination.
    """
    lats = (
        np.array([0.0, 15.0, 30.0, 38.63, 45.0, 60.0, 70.0], dtype=float)
        if latitudes is None
        else np.asarray(list(latitudes), dtype=float)
    )
    lon0 = -90.2
    geod = Geod(ellps="WGS84")
    trans_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    trans_5070 = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)

    crs_meta = [
        ("EPSG:4326", "WGS84 Geographic (Naive Degree Scaling)"),
        ("EPSG:3857", "Web Mercator"),
        ("EPSG:5070", "CONUS Albers Equal Area"),
    ]

    rows: list[dict[str, Any]] = []
    for lat in lats:
        lat_f = float(lat)
        # Construct true geodesic square corners starting from (lon0, lat_f)
        lon_e, lat_e, _ = geod.fwd(lon0, lat_f, 90.0, pipe_length_m)
        lon_n, lat_n, _ = geod.fwd(lon0, lat_f, 0.0, pipe_length_m)
        lon_ne, lat_ne, _ = geod.fwd(lon_e, lat_e, 0.0, pipe_length_m)

        lons_sq = [lon0, lon_e, lon_ne, lon_n]
        lats_sq = [lat_f, lat_e, lat_ne, lat_n]
        true_area_m2 = abs(geod.polygon_area_perimeter(lons_sq, lats_sq)[0])
        true_area_ha = true_area_m2 / 10_000.0
        true_ew_m = geod.inv(lon0, lat_f, lon_e, lat_e)[2]
        true_ns_m = geod.inv(lon0, lat_f, lon_n, lat_n)[2]

        for code, label in crs_meta:
            if code == "EPSG:4326":
                deg_to_m = 111_320.0
                ew_m = math.hypot((lon_e - lon0) * deg_to_m, (lat_e - lat_f) * deg_to_m)
                ns_m = math.hypot((lon_n - lon0) * deg_to_m, (lat_n - lat_f) * deg_to_m)
                xs = [(lo - lon0) * deg_to_m for lo in lons_sq]
                ys = [(la - lat_f) * deg_to_m for la in lats_sq]
                area_m2 = _polygon_area_shoelace(xs, ys)
            else:
                tr = trans_3857 if code == "EPSG:3857" else trans_5070
                xs, ys = tr.transform(lons_sq, lats_sq)
                ew_m = math.hypot(xs[1] - xs[0], ys[1] - ys[0])
                ns_m = math.hypot(xs[3] - xs[0], ys[3] - ys[0])
                area_m2 = _polygon_area_shoelace(list(xs), list(ys))

            area_ha = area_m2 / 10_000.0
            ew_err_pct = 100.0 * (ew_m - true_ew_m) / true_ew_m
            ns_err_pct = 100.0 * (ns_m - true_ns_m) / true_ns_m
            area_err_pct = 100.0 * (area_m2 - true_area_m2) / true_area_m2

            rows.append(
                {
                    "latitude_deg": round(lat_f, 2),
                    "crs": code,
                    "crs_name": label,
                    "true_length_m": round(true_ew_m, 2),
                    "planar_length_m": round(ew_m, 2),
                    "length_error_pct": round(ew_err_pct, 2),
                    "ew_length_error_pct": round(ew_err_pct, 2),
                    "ns_length_error_pct": round(ns_err_pct, 2),
                    "true_area_ha": round(true_area_ha, 3),
                    "planar_area_ha": round(area_ha, 3),
                    "area_error_pct": round(area_err_pct, 2),
                }
            )
    return pd.DataFrame(rows)


def pipe_tract_exposure_duckdb(
    pipes_gdf: gpd.GeoDataFrame | None = None,
    tracts_gdf: gpd.GeoDataFrame | None = None,
    target_crs: str = "EPSG:5070",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Intersect water/sewer mains with census tracts and aggregate exposure via DuckDB SQL.

    Reprojects both vector layers to an equal-area/metric CRS, performs exact
    segment intersection via :func:`geopandas.overlay`, computes segment lengths
    in meters, and executes a DuckDB SQL aggregation summarizing total length,
    pre-1970 vintage exposure, and EJ-priority attributes per census tract.

    Parameters
    ----------
    pipes_gdf : gpd.GeoDataFrame, optional
        Pipe network segments. Defaults to :func:`geowater.datasets.make_rrwwa_pipe_network`.
    tracts_gdf : gpd.GeoDataFrame, optional
        Census tract polygons. Defaults to :func:`geowater.datasets.make_rrwwa_census_tracts`.
    target_crs : str, default="EPSG:5070"
        Metric projected CRS used for exact length computation.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        Per-tract exposure summary DataFrame and an audit dictionary containing
        the executed SQL query and regional summary metrics.
    """
    pipes = make_rrwwa_pipe_network() if pipes_gdf is None else pipes_gdf.copy()
    tracts = make_rrwwa_census_tracts() if tracts_gdf is None else tracts_gdf.copy()

    pipes_proj = pipes.to_crs(target_crs)
    tracts_proj = tracts.to_crs(target_crs)

    inter = gpd.overlay(pipes_proj, tracts_proj, how="intersection", keep_geom_type=False)
    inter = inter.loc[inter.geometry.geom_type.isin(["LineString", "MultiLineString"])].copy()
    inter["seg_len_m"] = inter.geometry.length
    inter["is_pre1970"] = (inter["install_year"].astype(int) < 1970).astype(int)
    inter["seg_rehab_usd"] = inter["seg_len_m"] * inter["rehab_cost_usd_per_m"].astype(float)

    exposure_df = pd.DataFrame(inter.drop(columns=["geometry"]))

    sql = """
    SELECT
        tract_id,
        ANY_VALUE(basin_id) AS basin_id,
        ANY_VALUE(population) AS population,
        ROUND(ANY_VALUE(svi), 3) AS svi,
        ANY_VALUE(ej_priority) AS ej_priority,
        COUNT(*) AS n_pipe_segments,
        ROUND(SUM(seg_len_m), 1) AS total_length_m,
        ROUND(SUM(CASE WHEN is_pre1970 = 1 THEN seg_len_m ELSE 0.0 END), 1) AS pre1970_length_m,
        ROUND(
            100.0 * SUM(CASE WHEN is_pre1970 = 1 THEN seg_len_m ELSE 0.0 END)
            / NULLIF(SUM(seg_len_m), 0.0),
            2
        ) AS pct_pre1970,
        ROUND(AVG(age_years), 1) AS mean_age_yr,
        ROUND(AVG(cctv_pacp_score), 2) AS mean_pacp_score,
        ROUND(SUM(seg_rehab_usd), 0) AS rehab_exposure_usd
    FROM exposure_df
    GROUP BY tract_id
    ORDER BY ej_priority DESC, pre1970_length_m DESC
    """.strip()

    con = duckdb.connect(database=":memory:")
    try:
        con.register("exposure_df", exposure_df)
        summary_df = con.execute(sql).df()
    finally:
        con.close()

    total_len_m = float(summary_df["total_length_m"].sum())
    pre1970_len_m = float(summary_df["pre1970_length_m"].sum())
    ej_df = summary_df.loc[summary_df["ej_priority"].astype(bool)]

    audit: dict[str, Any] = {
        "target_crs": target_crs,
        "sql_executed": sql,
        "n_intersections": int(len(exposure_df)),
        "n_tracts_with_pipes": int(len(summary_df)),
        "total_pipe_length_km": round(total_len_m / 1000.0, 2),
        "pre1970_length_km": round(pre1970_len_m / 1000.0, 2),
        "pct_pre1970_overall": round(100.0 * pre1970_len_m / total_len_m, 2) if total_len_m > 0 else 0.0,
        "ej_tract_count": int(len(ej_df)),
        "ej_pre1970_length_km": round(float(ej_df["pre1970_length_m"].sum()) / 1000.0, 2),
        "duckdb_version": duckdb.__version__,
    }
    return summary_df, audit


def analyze_storm_cube(
    cube: np.ndarray | None = None,
    t_hrs: np.ndarray | None = None,
    threshold_mm_hr: float = 20.0,
) -> dict[str, Any]:
    """Analyze a 3D spatiotemporal storm rainfall data cube ``(time, y, x)``.

    Parameters
    ----------
    cube : np.ndarray, optional
        3D precipitation rate array in mm/hr with shape ``(nt, ny, nx)``.
        Defaults to :func:`geowater.datasets.make_synthetic_storm_cube`.
    t_hrs : np.ndarray, optional
        1D time axis in hours of length ``nt``.
    threshold_mm_hr : float, default=20.0
        Design convective intensity threshold in mm/hr.

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``t_hrs``, ``basin_mean_mm_hr``,
        ``basin_max_mm_hr``, ``peak_1hr_mm``, ``peak_1hr_cell_mm``,
        ``peak_6hr_mm``, ``peak_6hr_window_idx``, ``centroid_yx``,
        ``cumulative_depth_mm``, ``exceedance_mask``,
        ``exceedance_cell_fraction``, ``exceedance_spacetime_fraction``,
        and scalar ``summary`` KPIs.
    """
    if cube is None:
        arr, default_t, _ = make_synthetic_storm_cube()
        t_axis = default_t if t_hrs is None else np.asarray(t_hrs, dtype=float)
    else:
        arr = np.asarray(cube, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D storm cube (nt, ny, nx), got shape {arr.shape}.")
        t_axis = np.arange(arr.shape[0], dtype=float) if t_hrs is None else np.asarray(t_hrs, dtype=float)

    nt, ny, nx = arr.shape
    basin_mean = arr.mean(axis=(1, 2))
    basin_max = arr.max(axis=(1, 2))

    peak_1hr_idx = int(np.argmax(basin_mean))
    peak_1hr_mm = float(basin_mean[peak_1hr_idx])
    peak_1hr_cell_mm = float(basin_max.max())

    win = min(6, nt)
    rolling_6 = np.convolve(basin_mean, np.ones(win, dtype=np.float64), mode="valid")
    peak_6hr_start = int(np.argmax(rolling_6))
    peak_6hr_mm = float(rolling_6[peak_6hr_start])

    # Intensity-weighted storm centroid trajectory (y_c, x_c) in grid coordinates
    yy, xx = np.indices((ny, nx), dtype=np.float64)
    centroid_yx = np.full((nt, 2), np.nan, dtype=np.float64)
    for t in range(nt):
        frame = arr[t]
        w_sum = float(frame.sum())
        if w_sum > 1e-6:
            centroid_yx[t, 0] = float((frame * yy).sum() / w_sum)
            centroid_yx[t, 1] = float((frame * xx).sum() / w_sum)

    cumulative_depth_mm = arr.sum(axis=0)
    exceedance_mask = arr.max(axis=0) >= float(threshold_mm_hr)
    exceedance_cell_fraction = float(exceedance_mask.mean())
    exceedance_spacetime_fraction = float((arr >= float(threshold_mm_hr)).mean())

    summary = {
        "nt": int(nt),
        "ny": int(ny),
        "nx": int(nx),
        "threshold_mm_hr": float(threshold_mm_hr),
        "peak_1hr_mm": round(peak_1hr_mm, 2),
        "peak_1hr_hour": float(t_axis[peak_1hr_idx]),
        "peak_1hr_cell_mm": round(peak_1hr_cell_mm, 2),
        "peak_6hr_mm": round(peak_6hr_mm, 2),
        "peak_6hr_start_hour": float(t_axis[peak_6hr_start]),
        "basin_total_depth_mm": round(float(cumulative_depth_mm.mean()), 2),
        "max_cell_total_depth_mm": round(float(cumulative_depth_mm.max()), 2),
        "exceedance_cell_fraction": round(exceedance_cell_fraction, 4),
        "exceedance_spacetime_fraction": round(exceedance_spacetime_fraction, 4),
    }

    return {
        "t_hrs": t_axis,
        "basin_mean_mm_hr": basin_mean,
        "basin_max_mm_hr": basin_max,
        "peak_1hr_mm": peak_1hr_mm,
        "peak_1hr_cell_mm": peak_1hr_cell_mm,
        "peak_6hr_mm": peak_6hr_mm,
        "peak_6hr_window_idx": (peak_6hr_start, peak_6hr_start + win - 1),
        "centroid_yx": centroid_yx,
        "cumulative_depth_mm": cumulative_depth_mm,
        "exceedance_mask": exceedance_mask,
        "exceedance_cell_fraction": exceedance_cell_fraction,
        "exceedance_spacetime_fraction": exceedance_spacetime_fraction,
        "summary": summary,
    }


def generate_overlapping_chips(
    raster: np.ndarray,
    mask: np.ndarray | None = None,
    chip_size: int = 64,
    stride: int = 48,
) -> dict[str, Any]:
    """Slice a raster (and optional binary mask) into overlapping GeoAI training chips.

    Applies edge padding along the bottom and right margins only when required
    so boundary detention ponds, manholes, or mains are never truncated.

    Parameters
    ----------
    raster : np.ndarray
        Input 2D ``(H, W)`` or 3D ``(C, H, W)`` raster array.
    mask : np.ndarray, optional
        Optional 2D ``(H, W)`` label mask aligned with ``raster``.
    chip_size : int, default=64
        Square chip height and width in pixels.
    stride : int, default=48
        Sliding-window step size in pixels (``overlap = chip_size - stride``).

    Returns
    -------
    dict[str, Any]
        Dictionary with ``chips`` array, ``masks`` array (or ``None``),
        per-chip ``metadata`` DataFrame, and tiling ``summary`` dict.
    """
    if chip_size <= 0 or stride <= 0:
        raise ValueError("chip_size and stride must be positive integers.")
    if stride > chip_size:
        raise ValueError("stride cannot exceed chip_size when generating contiguous chips.")

    arr = np.asarray(raster)
    is_2d = arr.ndim == 2
    if is_2d:
        h, w = arr.shape
        img = arr[np.newaxis, :, :]
    elif arr.ndim == 3:
        _, h, w = arr.shape
        img = arr
    else:
        raise ValueError(f"Expected 2D or 3D raster array, got shape {arr.shape}.")

    msk: np.ndarray | None = None
    if mask is not None:
        msk = np.asarray(mask)
        if msk.shape != (h, w):
            raise ValueError(f"Mask shape {msk.shape} must match raster spatial shape {(h, w)}.")

    def _compute_pad(dim: int) -> int:
        if dim <= chip_size:
            return chip_size - dim
        rem = (dim - chip_size) % stride
        return 0 if rem == 0 else (stride - rem)

    pad_b = _compute_pad(h)
    pad_r = _compute_pad(w)

    img_pad = np.pad(img, ((0, 0), (0, pad_b), (0, pad_r)), mode="edge")
    msk_pad = np.pad(msk, ((0, pad_b), (0, pad_r)), mode="constant", constant_values=0) if msk is not None else None

    _, hp, wp = img_pad.shape
    chips_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    chip_id = 0
    for r0 in range(0, hp - chip_size + 1, stride):
        for c0 in range(0, wp - chip_size + 1, stride):
            r1 = r0 + chip_size
            c1 = c0 + chip_size
            chip = img_pad[:, r0:r1, c0:c1]
            chips_list.append(chip[0] if is_2d else chip)

            valid_h = max(0, min(r1, h) - r0)
            valid_w = max(0, min(c1, w) - c0)
            valid_frac = (valid_h * valid_w) / float(chip_size * chip_size)

            pos_ratio = None
            if msk_pad is not None:
                m_chip = msk_pad[r0:r1, c0:c1]
                masks_list.append(m_chip)
                valid_mask = m_chip[:valid_h, :valid_w] if valid_h > 0 and valid_w > 0 else m_chip
                pos_ratio = float((valid_mask > 0).mean())

            meta_rows.append(
                {
                    "chip_id": chip_id,
                    "row0": r0,
                    "col0": c0,
                    "row1": r1,
                    "col1": c1,
                    "is_padded": bool(r1 > h or c1 > w),
                    "valid_area_fraction": round(valid_frac, 4),
                    "positive_ratio": round(pos_ratio, 4) if pos_ratio is not None else np.nan,
                }
            )
            chip_id += 1

    chips_arr = np.stack(chips_list, axis=0)
    masks_arr = np.stack(masks_list, axis=0) if msk_pad is not None else None
    meta_df = pd.DataFrame(meta_rows)
    overlap_px = int(chip_size - stride)

    summary: dict[str, Any] = {
        "n_chips": int(len(chips_list)),
        "chip_size": int(chip_size),
        "stride": int(stride),
        "overlap_px": overlap_px,
        "overlap_pct": round(100.0 * overlap_px / chip_size, 1),
        "original_shape": (int(h), int(w)),
        "padded_shape": (int(hp), int(wp)),
        "pad_bottom": int(pad_b),
        "pad_right": int(pad_r),
        "n_padded_chips": int(meta_df["is_padded"].sum()),
        "mean_positive_ratio": (
            round(float(meta_df["positive_ratio"].mean()), 4) if masks_arr is not None else None
        ),
        "chips_with_positive": (
            int((meta_df["positive_ratio"] > 0).sum()) if masks_arr is not None else None
        ),
    }

    return {
        "chips": chips_arr,
        "masks": masks_arr,
        "metadata": meta_df,
        "summary": summary,
    }


__all__ = [
    "audit_crs_distortion",
    "pipe_tract_exposure_duckdb",
    "analyze_storm_cube",
    "generate_overlapping_chips",
]
